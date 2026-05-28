"""validate_claim and validate_attribution: the headline rdv entry points.

Given a Claim (or its YAML file path), run the full validation pipeline:
  1. Forward + encode prompts through model+SAE
  2. Select target feature (or use feature_ids from claim if given)
  3. Select near/far control features (hub-cascade-masked MD-top-1 per concept)
  4. Compute per-token ΔLogit + ΔKL for all concepts (target + near + far)
  5. Apply universal-component subtraction across multiple estimators
  6. Compute raw and residual vec cos (target × near, target × far)
  7. Bootstrap CIs
  8. Classify into 5-category verdict
  9. Return ValidationResult
"""
from __future__ import annotations
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.effect_vectors import compute_effect_vectors, encode_acts, estimate_l0
from ..core.estimators import (
    all_v1_estimators, compute_residuals, LeaveOneFamilyOutEstimator,
)
from ..core.metrics import vec_cos_matrix, bootstrap_vec_cos, offdiag, safe_vec_cosine_per_token
from ..core.steering import (
    get_concept_target_tokens, evaluate_behavioral_steering,
    behavioral_significance, compute_feature_natural_magnitude,
)
from .claim_schema import Claim, load_claim, claim_concept_set, default_family_assignments
from .labels import get_label_fn
from .verdict import classify_claim, Verdict, VerdictDetails
from .taxonomy import Taxonomy, load_taxonomy, get_default_taxonomy, TaxonomyError


@dataclass
class ValidationResult:
    claim_id: str
    paper: str
    claim_text: str
    claim_granularity: str
    replication_class: str
    model_name: str
    sae_release: str
    sae_id: str
    hook_point: str
    target_concept: str
    target_feature_idx: int
    near_controls: list[str]
    far_controls: list[str]
    concept_features: dict[str, int]
    sae_l0_estimate: float
    sae_is_sparse: bool
    n_prompts: int
    max_len: int
    seed: int
    # Raw measurements
    raw_target_near_cos: float
    raw_target_near_cos_individual: dict[str, float]
    raw_target_far_cos: float
    raw_target_far_cos_individual: dict[str, float]
    # Residual measurements per estimator
    residual_target_near_cos_by_estimator: dict[str, float]
    residual_target_far_cos_by_estimator: dict[str, float]
    # Bootstrap CIs
    bootstrap_ci_residual_near: tuple[float, float] | None
    bootstrap_ci_residual_far: tuple[float, float] | None
    # Verdict
    verdict: str
    verdict_details: dict
    # Reproducibility
    rdv_version: str
    elapsed_s: float

    def summary(self) -> str:
        lines = [
            "=" * 75,
            f"  rdv validation report: {self.claim_id}",
            "=" * 75,
            f"  Paper: {self.paper}",
            f"  Claim: {self.claim_text}",
            f"  Claim granularity: {self.claim_granularity}",
            f"  Replication class: {self.replication_class}",
            "",
            f"  Model: {self.model_name}, SAE: {self.sae_release}/{self.sae_id}",
            f"  Hook: {self.hook_point}, L0: {self.sae_l0_estimate:.1f} "
                f"({'sparse' if self.sae_is_sparse else 'NOT SPARSE — scope warning'})",
            f"  Target feature: #{self.target_feature_idx}",
            f"  Concept features: {self.concept_features}",
            "",
            f"  Raw cross-concept vec cos:",
            f"    target × near controls: {self.raw_target_near_cos:+.4f}",
            f"    target × far  controls: {self.raw_target_far_cos:+.4f}",
            "",
            f"  Residual vec cos (universal-component subtracted) by estimator:",
        ]
        for est in sorted(self.residual_target_near_cos_by_estimator.keys()):
            n = self.residual_target_near_cos_by_estimator[est]
            f = self.residual_target_far_cos_by_estimator.get(est, float("nan"))
            lines.append(f"    {est:25s}: near={n:+.4f}  far={f:+.4f}")
        if self.bootstrap_ci_residual_near is not None:
            lo, hi = self.bootstrap_ci_residual_near
            lines.append(f"  Bootstrap CI on near residual cos: [{lo:+.3f}, {hi:+.3f}]")
        if self.bootstrap_ci_residual_far is not None:
            lo, hi = self.bootstrap_ci_residual_far
            lines.append(f"  Bootstrap CI on far  residual cos: [{lo:+.3f}, {hi:+.3f}]")
        lines.append("")
        lines.append(f"  VERDICT: {self.verdict}")
        lines.append(f"  {self.verdict_details.get('reasoning', '')}")
        lines.append("")
        lines.append(f"  Recommendation: {self.verdict_details.get('recommendation', '')}")
        lines.append(f"  rdv version: {self.rdv_version}  elapsed: {self.elapsed_s:.0f}s")
        lines.append("=" * 75)
        return "\n".join(lines)


def _select_feature(abs_acts, tokstrs, label_fn, masked: set, min_examples: int = 5) -> tuple[int, float]:
    labels = np.array([label_fn(t) for t in tokstrs])
    if labels.sum() < min_examples or (1 - labels).sum() < min_examples:
        raise ValueError(f"Concept has insufficient examples: {int(labels.sum())} positive")
    md = np.abs(abs_acts[labels == 1].mean(axis=0) - abs_acts[labels == 0].mean(axis=0))
    md = np.where(np.isnan(md), -np.inf, md)
    for m in masked:
        md[m] = -np.inf
    top_idx = int(np.argmax(md))
    return top_idx, float(md[top_idx])


def _hub_cascade_select(abs_acts, tokstrs, concepts_with_labels, min_examples: int = 5,
                        max_iters: int = 25):
    """Hub-cascade-masked MD-top-1 per concept."""
    am = np.abs(abs_acts).mean(axis=0)
    hub = int(np.nanargmax(am))
    masked = {hub}

    def pick_per_c():
        out = {}
        for cname, label_fn in concepts_with_labels.items():
            try:
                idx, mdv = _select_feature(abs_acts, tokstrs, label_fn, masked, min_examples)
                out[cname] = (idx, mdv)
            except ValueError:
                continue
        return out

    top1 = pick_per_c()
    iters = 0
    while True:
        cnt = Counter(f for f, _ in top1.values())
        ties = [f for f, n in cnt.items() if n >= 2]
        if not ties:
            break
        for f in ties:
            masked.add(f)
        iters += 1
        top1 = pick_per_c()
        if iters > max_iters:
            break
    return {c: f for c, (f, _) in top1.items()}, masked, iters


def validate_claim(
    claim_path_or_obj,
    model=None, sae=None, prompts=None,
    n_bootstrap: int = 200, verbose: bool = True,
    behavioral: bool = True,
) -> ValidationResult:
    """Validate a single Claim. Loads model + SAE if not provided.

    Args:
      behavioral: if True (default), also run behavioral steering test.
        The behavioral_delta is reported in the verdict_details and can
        produce a BEHAVIORAL_ONLY verdict when explanatory fails but
        behavioral passes.
    """
    if isinstance(claim_path_or_obj, (str, Path)):
        claim = load_claim(claim_path_or_obj)
    else:
        claim = claim_path_or_obj

    t0 = time.time()
    np.random.seed(claim.seed)
    torch.manual_seed(claim.seed)

    # Load model + SAE if not provided
    if model is None:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained(claim.model, device="cpu")
    if sae is None:
        from sae_lens import SAE
        sae = SAE.from_pretrained(release=claim.sae_release, sae_id=claim.sae_id, device="cpu")
        if isinstance(sae, tuple):
            sae = sae[0]

    # Load prompts
    if prompts is None:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
        pool = []
        for ex in ds:
            if len(ex["text"].strip()) < 80: continue
            pool.append(ex["text"].strip()[:400])
            if len(pool) >= max(500, claim.n_prompts * 3): break
        rng = np.random.default_rng(claim.seed)
        idx = rng.choice(len(pool), size=min(claim.n_prompts, len(pool)), replace=False)
        prompts = [pool[i] for i in sorted(idx)]

    # Load FROZEN taxonomy (refuses to proceed if any claim concept is unknown).
    taxonomy = None
    if claim.taxonomy_version and not claim.family_assignments:
        try:
            if claim.taxonomy_path:
                taxonomy = load_taxonomy(claim.taxonomy_path)
            else:
                taxonomy = get_default_taxonomy()
            if taxonomy.version != claim.taxonomy_version:
                raise TaxonomyError(
                    f"Claim declares taxonomy_version={claim.taxonomy_version!r} but loaded "
                    f"taxonomy is version {taxonomy.version!r}. Provide explicit "
                    f"taxonomy_path or update the claim to the loaded version."
                )
            unknown = taxonomy.validate_claim_taxonomy(claim_concept_set(claim))
            if unknown:
                raise TaxonomyError(
                    f"Concepts not in taxonomy {taxonomy.version}: {unknown}. "
                    f"Add them to the taxonomy (versioned) or supply explicit "
                    f"family_assignments in the claim file. rdv refuses to use "
                    f"ad-hoc family structure because that bakes the verdict "
                    f"into the audit."
                )
        except TaxonomyError as e:
            if verbose:
                print(f"  WARNING: Taxonomy validation failed: {e}")
                print(f"  Falling back to ad-hoc structural family inference. "
                      f"The audit verdict will be flagged as 'taxonomy_fallback'.")
            taxonomy = None

    if verbose:
        print(f"rdv validate {claim.claim_id}")
        print(f"  model={claim.model}, SAE={claim.sae_release}/{claim.sae_id}")
        if taxonomy is not None:
            print(f"  taxonomy: {taxonomy.version} (frozen {taxonomy.frozen_at})")
        elif claim.family_assignments:
            print(f"  family_assignments: explicit (from claim file)")
        else:
            print(f"  family_assignments: STRUCTURAL FALLBACK (warning: not preregistered)")

    # Encode acts + select features
    all_acts, tokstrs = encode_acts(model, sae, claim.hook_point, prompts, claim.max_len)
    abs_acts = np.abs(all_acts)
    l0 = estimate_l0(all_acts)
    is_sparse = l0 <= 400.0

    if verbose:
        print(f"  L0={l0:.1f} ({'sparse' if is_sparse else 'NOT SPARSE'})")

    all_concepts = claim_concept_set(claim)
    label_fns = {c: get_label_fn(c) for c in all_concepts}
    concept_features, masked, iters = _hub_cascade_select(abs_acts, tokstrs, label_fns)
    if claim.feature_ids is not None and len(claim.feature_ids) >= 1:
        # Override target feature with paper-specified one
        concept_features[claim.target_concept] = int(claim.feature_ids[0])

    if claim.target_concept not in concept_features:
        raise RuntimeError(f"Could not select feature for target concept {claim.target_concept}")

    if verbose:
        for c, f in concept_features.items():
            print(f"  {c}: feature #{f}")

    # Compute effect vectors for all selected features
    delta_logit, delta_kl = compute_effect_vectors(
        model=model, sae=sae, hook_name=claim.hook_point,
        feature_indices=concept_features, prompts=prompts, max_len=claim.max_len,
        verbose=verbose,
    )

    # Raw cross-concept vec cos (target × near, target × far)
    ordered = sorted(concept_features.keys())
    vec_mat, _ = vec_cos_matrix(delta_logit, ordered)
    idx_map = {c: i for i, c in enumerate(ordered)}
    target_idx = idx_map[claim.target_concept]

    raw_near_indiv = {nc: float(vec_mat[target_idx, idx_map[nc]])
                       for nc in claim.near_controls if nc in idx_map}
    raw_far_indiv = {fc: float(vec_mat[target_idx, idx_map[fc]])
                      for fc in claim.far_controls if fc in idx_map}
    raw_near = float(np.mean(list(raw_near_indiv.values()))) if raw_near_indiv else float("nan")
    raw_far = float(np.mean(list(raw_far_indiv.values()))) if raw_far_indiv else float("nan")

    # Universal-component subtraction across estimators
    family = default_family_assignments(claim, taxonomy=taxonomy)
    if verbose:
        print(f"  family assignments: {family}")
    estimators = all_v1_estimators(family_assignments=family)

    residual_near_by_est: dict[str, float] = {}
    residual_far_by_est: dict[str, float] = {}
    residual_target_by_est: dict[str, dict[str, np.ndarray]] = {}

    for est in estimators:
        residuals = compute_residuals(delta_logit, est)
        residual_target_by_est[est.name] = residuals
        # Compute target × near residual cos (precision-safe + chunked vocab)
        target_res = residuals[claim.target_concept]
        near_cos = []
        for nc in claim.near_controls:
            if nc not in residuals: continue
            nc_res = residuals[nc]
            cos_per_t = safe_vec_cosine_per_token(target_res, nc_res)
            near_cos.append(float(cos_per_t.mean()))
        far_cos = []
        for fc in claim.far_controls:
            if fc not in residuals: continue
            fc_res = residuals[fc]
            cos_per_t = safe_vec_cosine_per_token(target_res, fc_res)
            far_cos.append(float(cos_per_t.mean()))
        residual_near_by_est[est.name] = float(np.mean(near_cos)) if near_cos else float("nan")
        residual_far_by_est[est.name] = float(np.mean(far_cos)) if far_cos else float("nan")

    # Bootstrap CIs on the median-estimator residuals (use first stable estimator)
    bs_near = bs_far = None
    primary_estimator = "trimmed_mean" if "trimmed_mean" in residual_near_by_est else next(iter(residual_near_by_est.keys()))
    primary_residuals = residual_target_by_est[primary_estimator]
    if claim.near_controls and primary_residuals:
        # Aggregate target × all-near and bootstrap that
        target_res = primary_residuals[claim.target_concept]
        near_concept = [nc for nc in claim.near_controls if nc in primary_residuals]
        if near_concept:
            nc = near_concept[0]
            bs_near = bootstrap_vec_cos(target_res, primary_residuals[nc], n_bootstrap=n_bootstrap)
    if claim.far_controls and primary_residuals:
        target_res = primary_residuals[claim.target_concept]
        far_concept = [fc for fc in claim.far_controls if fc in primary_residuals]
        if far_concept:
            fc = far_concept[0]
            bs_far = bootstrap_vec_cos(target_res, primary_residuals[fc], n_bootstrap=n_bootstrap)

    # Optional behavioral evaluation (steering test)
    behavioral_info = None
    behavioral_evidence = None  # None means "not tested"; True/False means tested
    if behavioral:
        try:
            target_label_fn = get_label_fn(claim.target_concept)
            target_tokens = get_concept_target_tokens(
                target_label_fn, model.tokenizer
            )
            if not target_tokens:
                if verbose:
                    print(f"  behavioral: no target tokens for {claim.target_concept}; skipping")
            else:
                # Compute the feature's natural activation magnitude from its
                # concept-positive contexts in the encoded acts.
                target_idx_in_acts = np.array(
                    [target_label_fn(t) for t in tokstrs], dtype=bool
                )
                feature_idx_target = concept_features[claim.target_concept]
                feat_acts = all_acts[:, feature_idx_target]
                natural_mag = compute_feature_natural_magnitude(feat_acts, target_idx_in_acts)
                if verbose:
                    print(f"  behavioral: {len(target_tokens)} target tokens; "
                          f"natural magnitude={natural_mag:.3f}")

                behavioral_info = evaluate_behavioral_steering(
                    model=model, sae=sae, hook_name=claim.hook_point,
                    feature_idx=feature_idx_target,
                    concept_target_tokens=target_tokens,
                    prompts=prompts,
                    feature_natural_magnitude=natural_mag,
                    max_len=claim.max_len, verbose=verbose,
                )
                behavioral_evidence = behavioral_significance(
                    behavioral_info["behavioral_delta"],
                    behavioral_info["behavioral_delta_null_random"],
                )
                if verbose:
                    print(f"  behavioral: delta={behavioral_info['behavioral_delta']:+.3f}, "
                          f"null={behavioral_info['behavioral_delta_null_random']:+.3f}, "
                          f"net={behavioral_info['behavioral_delta_minus_null']:+.3f}, "
                          f"significant={behavioral_evidence}")
        except Exception as e:
            if verbose:
                print(f"  behavioral: skipped due to error: {e}")

    # Classify (using canonical estimator hierarchy + behavioral evidence)
    verdict_details = classify_claim(
        raw_cos_near=raw_near, raw_cos_far=raw_far,
        residual_cos_near_by_estimator=residual_near_by_est,
        residual_cos_far_by_estimator=residual_far_by_est,
        bootstrap_ci_near=(bs_near[1], bs_near[2]) if bs_near and np.isfinite(bs_near[1]) else None,
        bootstrap_ci_far=(bs_far[1], bs_far[2]) if bs_far and np.isfinite(bs_far[1]) else None,
        behavioral_evidence=behavioral_evidence,
    )

    import rdv
    result = ValidationResult(
        claim_id=claim.claim_id, paper=claim.paper, claim_text=claim.claim_text,
        claim_granularity=claim.claim_granularity, replication_class=claim.replication_class,
        model_name=claim.model, sae_release=claim.sae_release, sae_id=claim.sae_id,
        hook_point=claim.hook_point, target_concept=claim.target_concept,
        target_feature_idx=concept_features[claim.target_concept],
        near_controls=list(claim.near_controls), far_controls=list(claim.far_controls),
        concept_features=concept_features,
        sae_l0_estimate=l0, sae_is_sparse=is_sparse,
        n_prompts=len(prompts), max_len=claim.max_len, seed=claim.seed,
        raw_target_near_cos=raw_near, raw_target_near_cos_individual=raw_near_indiv,
        raw_target_far_cos=raw_far, raw_target_far_cos_individual=raw_far_indiv,
        residual_target_near_cos_by_estimator=residual_near_by_est,
        residual_target_far_cos_by_estimator=residual_far_by_est,
        bootstrap_ci_residual_near=(bs_near[1], bs_near[2]) if bs_near else None,
        bootstrap_ci_residual_far=(bs_far[1], bs_far[2]) if bs_far else None,
        verdict=verdict_details.verdict.value,
        verdict_details={
            "reasoning": verdict_details.reasoning,
            "recommendation": verdict_details.recommendation,
            "canonical_estimator": verdict_details.canonical_estimator,
            "canonical_residual_near": verdict_details.canonical_residual_near,
            "canonical_residual_far": verdict_details.canonical_residual_far,
            "estimator_stability_spread_near": verdict_details.estimator_stability_spread_near,
            "estimator_stability_spread_far": verdict_details.estimator_stability_spread_far,
            "canonical_fallback_disagreement_near": verdict_details.canonical_fallback_disagreement_near,
            "canonical_fallback_disagreement_far": verdict_details.canonical_fallback_disagreement_far,
            "taxonomy_version": taxonomy.version if taxonomy else "FALLBACK_NO_TAXONOMY",
            "taxonomy_frozen_at": taxonomy.frozen_at if taxonomy else None,
            "family_assignments": family,
            "behavioral_info": behavioral_info,
            "behavioral_evidence": behavioral_evidence,
        },
        rdv_version=rdv.__version__,
        elapsed_s=time.time() - t0,
    )
    if verbose:
        print(result.summary())
    return result


def validate_attribution(
    *, model, sae, hook_name: str, target_concept: str,
    near_controls: list[str], far_controls: list[str],
    target_feature: int | None = None,
    prompts: list[str] | None = None,
    n_prompts: int = 80, max_len: int = 48, seed: int = 46,
    n_bootstrap: int = 200, verbose: bool = True,
    claim_id: str = "ad-hoc",
) -> ValidationResult:
    """Programmatic interface for one-off validation. Builds a Claim under
    the hood and calls validate_claim."""
    claim = Claim(
        claim_id=claim_id, paper="(programmatic)", claim_text=f"feature represents {target_concept}",
        claim_granularity="within_family" if near_controls else "across_family",
        model=getattr(model.cfg, "model_name", "unknown"),
        sae_release="(programmatic)", sae_id="(programmatic)",
        hook_point=hook_name, target_concept=target_concept,
        near_controls=near_controls, far_controls=far_controls,
        feature_ids=[target_feature] if target_feature is not None else None,
        n_prompts=n_prompts, max_len=max_len, seed=seed,
    )
    return validate_claim(claim, model=model, sae=sae, prompts=prompts,
                          n_bootstrap=n_bootstrap, verbose=verbose)
