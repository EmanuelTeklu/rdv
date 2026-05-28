"""Exp 3 — Intervention Composition Harness.

Tests whether simultaneous SAE-feature interventions compose linearly (additive),
saturate, or amplify.  For each *composition spec* we run:

  1. Baseline forward pass (no hooks).
  2. Intervention A alone.
  3. Intervention B alone (if present).
  4. Composed intervention A+B simultaneously.

Then we compute an additivity ratio:

    ratio = observed_delta(A+B) / [delta(A) + delta(B)]

  ratio == 1  → perfectly additive
  ratio <  1  → saturation / cancellation
  ratio >  1  → amplification / interaction

"delta" is measured on the *target* concept's token logit mass (log-sum-exp
over target-token set), mirroring the behavioral_delta metric in steering.py.
Off-target spillover, entropy shift, top-k drift, and full-vocab KL are also
recorded so the report captures all four bounded-drift gate metrics used by rdv.

Usage (after activating the experiment venv and running from the experiment root):

    python examples/exp3_composition_harness.py \\
        --concept digit \\
        --prompts-seed 46 \\
        --n-prompts 20 \\
        --out reports/exp3_composition/composition_results.csv

The compositions to test are defined in build_default_compositions() below.
Override by supplying --compositions-json pointing at a JSON file with the
same schema as the list returned by that function.

Requirements mirror batch_audit.py: transformer_lens, sae_lens, datasets, scipy.
Model: gemma-2-2b bf16, canonical Gemma-Scope SAEs (layer_8 and layer_12).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.special import log_softmax


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InterventionSpec:
    """A single SAE-feature intervention to apply at one hook point.

    Fields
    ------
    name: str
        Human label, e.g. "digit_L8" or "suppress_alphabetic_L8".
    hook_name: str
        TransformerLens hook name, e.g. "blocks.8.hook_resid_post".
    feature_idx: int
        SAE feature index.
    dose: float
        Activation level to clamp the feature to (positive = amplify,
        negative used with sign=-1 to suppress below natural activation).
    sign: int
        +1 = steer toward concept (clamp_min), -1 = suppress (clamp_max = 0).
    sae_layer: int
        Numeric layer (used to select the correct SAE object).
    """
    name: str
    hook_name: str
    feature_idx: int
    dose: float
    sign: int       # +1 amplify, -1 suppress
    sae_layer: int


@dataclass(frozen=True)
class CompositionSpec:
    """A named pair (or singleton) of InterventionSpecs to compose.

    interventions: list of 1 or 2 InterventionSpec entries.
    label: human description used in CSV output.
    composition_type: one of same_layer_same_dir | same_dir_two_layers |
                      diff_dir_same_layer | diff_dir_diff_layers |
                      dose_linearity_control
    """
    label: str
    composition_type: str
    interventions: tuple[InterventionSpec, ...]


@dataclass
class RunResult:
    """Per-prompt, per-composition measurement."""
    composition_label: str
    composition_type: str
    prompt_idx: int
    # Last-position target-token logprob (log-sum-exp over target set)
    baseline_lp: float
    delta_A: float          # intervention A alone
    delta_B: float          # intervention B alone (nan if singleton)
    delta_AB: float         # composed A+B
    sum_AB: float           # delta_A + delta_B (predicted additive)
    additivity_ratio: float # delta_AB / sum_AB (nan if sum_AB ~ 0)
    # Drift-gate metrics (composed run vs baseline)
    off_target_delta: float    # mean |logit change| on off-target tokens
    entropy_abs: float         # |H(composed) - H(baseline)| at last position
    top_k_drift: float         # Jaccard distance of top-50 token sets
    kl_full_vocab: float       # KL(baseline || composed) at last position


# ---------------------------------------------------------------------------
# Bounded-drift gate metrics
# ---------------------------------------------------------------------------

_TOP_K = 50
_OFF_TARGET_FRAC = 0.05  # sample 5% of vocab as "off-target" proxy


def _compute_drift_metrics(
    base_logits_last: np.ndarray,
    comp_logits_last: np.ndarray,
    target_token_ids: list[int],
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Return (off_target_delta, entropy_abs, top_k_drift, kl_full_vocab).

    All inputs are fp32 numpy [vocab_size] at the last token position.
    Mirrors the four gate metrics in rdv's bounded-drift framework.
    """
    vocab_size = base_logits_last.shape[0]

    # --- off_target_delta: mean |logit shift| on a random off-target sample ---
    target_set = set(target_token_ids)
    non_target_ids = np.array([i for i in range(vocab_size) if i not in target_set])
    n_sample = max(1, int(vocab_size * _OFF_TARGET_FRAC))
    sample_ids = rng.choice(non_target_ids, size=min(n_sample, len(non_target_ids)), replace=False)
    off_target_delta = float(np.abs(comp_logits_last[sample_ids] - base_logits_last[sample_ids]).mean())

    # --- entropy_abs: |H(composed) - H(baseline)| ---
    def _entropy(logits: np.ndarray) -> float:
        lsm = log_softmax(logits, axis=-1)
        p = np.exp(lsm)
        return float(-(p * lsm).sum())

    entropy_abs = abs(_entropy(comp_logits_last) - _entropy(base_logits_last))

    # --- top_k_drift: Jaccard distance of top-K token sets ---
    base_topk = set(np.argsort(base_logits_last)[-_TOP_K:].tolist())
    comp_topk = set(np.argsort(comp_logits_last)[-_TOP_K:].tolist())
    union = len(base_topk | comp_topk)
    inter = len(base_topk & comp_topk)
    top_k_drift = 1.0 - (inter / union) if union > 0 else 0.0

    # --- kl_full_vocab: KL(base || comp) ---
    base_lsm = log_softmax(base_logits_last, axis=-1)
    comp_lsm = log_softmax(comp_logits_last, axis=-1)
    p_base = np.exp(base_lsm)
    kl_full_vocab = float((p_base * (base_lsm - comp_lsm)).sum())

    return off_target_delta, entropy_abs, top_k_drift, kl_full_vocab


# ---------------------------------------------------------------------------
# Hook construction
# ---------------------------------------------------------------------------

def _make_steer_hook(sae: Any, spec: InterventionSpec) -> Any:
    """Build a TransformerLens fwd_hook function for one InterventionSpec.

    Mirrors _replace_feature_activation_hook in steering.py but handles both
    amplify (sign=+1, clamp_min) and suppress (sign=-1, clamp_max=0) modes.
    Stays in the SAE's decoding manifold to match the existing pattern.
    """
    feature_idx = spec.feature_idx
    dose = spec.dose
    sign = spec.sign

    def hook_fn(act: torch.Tensor, hook: Any) -> torch.Tensor:
        feats = sae.encode(act)
        if sign == 1:
            # Amplify: ensure activation >= dose at every position
            feats = feats.clone()
            feats[..., feature_idx] = torch.clamp(feats[..., feature_idx], min=dose)
        else:
            # Suppress: zero out the feature (ablation)
            feats = feats.clone()
            feats[..., feature_idx] = torch.clamp(feats[..., feature_idx], max=0.0)
        return sae.decode(feats)

    return hook_fn


def _build_composed_hooks(
    sae_by_layer: dict[int, Any],
    specs: tuple[InterventionSpec, ...],
) -> list[tuple[str, Any]]:
    """Build the list of (hook_name, hook_fn) pairs for a composition.

    Multiple specs at the same hook point are composed by chaining: the second
    spec operates on the output of the first within the same hook invocation.
    This is achieved by grouping specs by hook_name and constructing a single
    closure that applies them in order.

    Note: TransformerLens applies hooks in the order they appear in fwd_hooks
    for the same point; here we collapse to one fn per hook point to be explicit.
    """
    # Group specs by hook_name (preserving order)
    from collections import defaultdict
    grouped: dict[str, list[InterventionSpec]] = defaultdict(list)
    for spec in specs:
        grouped[spec.hook_name].append(spec)

    hooks = []
    for hook_name, group_specs in grouped.items():
        # Build one closure per hook point
        sae_for_group = [sae_by_layer[s.sae_layer] for s in group_specs]

        def make_fn(specs_inner, saes_inner):
            def fn(act, hook):
                # Apply each spec in sequence; each re-encodes from the
                # modified activation so interactions are explicit.
                current = act
                for spec_i, sae_i in zip(specs_inner, saes_inner):
                    feats = sae_i.encode(current)
                    feats = feats.clone()
                    if spec_i.sign == 1:
                        feats[..., spec_i.feature_idx] = torch.clamp(
                            feats[..., spec_i.feature_idx], min=spec_i.dose
                        )
                    else:
                        feats[..., spec_i.feature_idx] = torch.clamp(
                            feats[..., spec_i.feature_idx], max=0.0
                        )
                    current = sae_i.decode(feats)
                return current
            return fn

        hooks.append((hook_name, make_fn(group_specs, sae_for_group)))

    return hooks


# ---------------------------------------------------------------------------
# Target-token logprob helper
# ---------------------------------------------------------------------------

def _target_lp(logits_last: np.ndarray, target_ids: list[int]) -> float:
    """Log-sum-exp of target-token logprobs (= log P(any target token))."""
    lsm = log_softmax(logits_last, axis=-1)
    return float(np.logaddexp.reduce(lsm[target_ids]))


# ---------------------------------------------------------------------------
# Core measurement loop
# ---------------------------------------------------------------------------

def run_composition_experiment(
    model: Any,
    sae_by_layer: dict[int, Any],
    compositions: list[CompositionSpec],
    prompts: list[str],
    target_token_ids: list[int],
    max_len: int = 48,
    verbose: bool = True,
) -> list[RunResult]:
    """Run the full experiment and return per-prompt RunResult records.

    For each composition we run baseline + up to 3 extra forward passes
    (A alone, B alone, A+B together).  This is ~4N passes per composition
    where N = len(prompts); budget accordingly.
    """
    rng = np.random.default_rng(46)
    results: list[RunResult] = []

    for comp_idx, comp in enumerate(compositions):
        if verbose:
            print(f"\n[{comp_idx+1}/{len(compositions)}] {comp.label}")

        specs = comp.interventions
        spec_A = specs[0]
        spec_B = specs[1] if len(specs) > 1 else None

        for pidx, prompt in enumerate(prompts):
            toks = model.to_tokens(prompt, prepend_bos=True)
            if toks.shape[1] > max_len:
                toks = toks[:, :max_len]

            with torch.no_grad():
                # --- Baseline ---
                base_logits = model(toks).squeeze(0).float().cpu().numpy()
                base_lp = _target_lp(base_logits[-1], target_token_ids)

                # --- Intervention A alone ---
                hooks_A = _build_composed_hooks(sae_by_layer, (spec_A,))
                logits_A = model.run_with_hooks(
                    toks, fwd_hooks=hooks_A
                ).squeeze(0).float().cpu().numpy()
                delta_A = _target_lp(logits_A[-1], target_token_ids) - base_lp

                # --- Intervention B alone (if present) ---
                if spec_B is not None:
                    hooks_B = _build_composed_hooks(sae_by_layer, (spec_B,))
                    logits_B = model.run_with_hooks(
                        toks, fwd_hooks=hooks_B
                    ).squeeze(0).float().cpu().numpy()
                    delta_B = _target_lp(logits_B[-1], target_token_ids) - base_lp
                else:
                    delta_B = float("nan")

                # --- Composed A+B ---
                hooks_AB = _build_composed_hooks(sae_by_layer, specs)
                logits_AB = model.run_with_hooks(
                    toks, fwd_hooks=hooks_AB
                ).squeeze(0).float().cpu().numpy()
                delta_AB = _target_lp(logits_AB[-1], target_token_ids) - base_lp

            # Additivity ratio
            if spec_B is not None:
                sum_AB = delta_A + delta_B
            else:
                # Singleton: compare dose-2x vs dose-1x (control)
                sum_AB = delta_A * 2.0
            eps = 1e-6
            if abs(sum_AB) < eps:
                additivity_ratio = float("nan")
            else:
                additivity_ratio = delta_AB / sum_AB

            # Drift metrics (composed vs baseline)
            off_target_delta, entropy_abs, top_k_drift, kl_full_vocab = (
                _compute_drift_metrics(
                    base_logits[-1],
                    logits_AB[-1],
                    target_token_ids,
                    rng,
                )
            )

            results.append(RunResult(
                composition_label=comp.label,
                composition_type=comp.composition_type,
                prompt_idx=pidx,
                baseline_lp=base_lp,
                delta_A=delta_A,
                delta_B=delta_B,
                delta_AB=delta_AB,
                sum_AB=sum_AB,
                additivity_ratio=additivity_ratio,
                off_target_delta=off_target_delta,
                entropy_abs=entropy_abs,
                top_k_drift=top_k_drift,
                kl_full_vocab=kl_full_vocab,
            ))

            if verbose and pidx % 5 == 0:
                print(f"  prompt {pidx}: ratio={additivity_ratio:.3f}  "
                      f"dA={delta_A:+.3f}  dB={delta_B:+.3f}  dAB={delta_AB:+.3f}")

    return results


# ---------------------------------------------------------------------------
# Default composition suite
# ---------------------------------------------------------------------------

def build_default_compositions(
    digit_L8_fidx: int,
    digit_L12_fidx: int,
    capitalized_L12_fidx: int,
    alphabetic_L8_fidx: int,
    natural_magnitude: float = 1.0,
) -> list[CompositionSpec]:
    """Build the five composition specs described in exp3_design_doc.md.

    Feature indices must be looked up from the relevant SAEs before calling.
    natural_magnitude: default dose for all specs; caller should substitute
    the concept's mean activation on concept-positive contexts.

    Returned order matters for the report: control first, then cross-layer,
    cross-concept, cross-both, then the suppression+steer pair.
    """
    dose = natural_magnitude

    digit_L8 = InterventionSpec(
        name="digit_L8",
        hook_name="blocks.8.hook_resid_post",
        feature_idx=digit_L8_fidx,
        dose=dose,
        sign=1,
        sae_layer=8,
    )
    digit_L8_2x = InterventionSpec(
        name="digit_L8_2x",
        hook_name="blocks.8.hook_resid_post",
        feature_idx=digit_L8_fidx,
        dose=dose * 2.0,
        sign=1,
        sae_layer=8,
    )
    digit_L12 = InterventionSpec(
        name="digit_L12",
        hook_name="blocks.12.hook_resid_post",
        feature_idx=digit_L12_fidx,
        dose=dose,
        sign=1,
        sae_layer=12,
    )
    cap_L12 = InterventionSpec(
        name="capitalized_L12",
        hook_name="blocks.12.hook_resid_post",
        feature_idx=capitalized_L12_fidx,
        dose=dose,
        sign=1,
        sae_layer=12,
    )
    suppress_alpha_L8 = InterventionSpec(
        name="suppress_alphabetic_L8",
        hook_name="blocks.8.hook_resid_post",
        feature_idx=alphabetic_L8_fidx,
        dose=0.0,       # suppression: clamp_max=0
        sign=-1,
        sae_layer=8,
    )

    return [
        # (1) Dose linearity control: same feature at 1x vs 2x (singleton run)
        # We pass only digit_L8_2x as the "composed" spec.  delta_B=nan,
        # sum_AB is inferred as 2 * delta_A(1x), so ratio tests superposition.
        CompositionSpec(
            label="control_dose_linearity_L8",
            composition_type="dose_linearity_control",
            interventions=(digit_L8_2x,),
        ),
        # (2) Same-direction, two layers (L8 + L12)
        CompositionSpec(
            label="same_dir_two_layers_L8+L12",
            composition_type="same_dir_two_layers",
            interventions=(digit_L8, digit_L12),
        ),
        # (3) Different-direction, same layer (digit + capitalized at L12)
        CompositionSpec(
            label="diff_dir_same_layer_L12",
            composition_type="diff_dir_same_layer",
            interventions=(digit_L12, cap_L12),
        ),
        # (4) Different-direction, different layers
        #     (digit at L12, suppress alphabetic at L8)
        CompositionSpec(
            label="diff_dir_diff_layers_steer+suppress",
            composition_type="diff_dir_diff_layers",
            interventions=(digit_L12, suppress_alpha_L8),
        ),
        # (5) Steer A + suppress B, same target concept
        #     (digit_L8 + suppress_alphabetic_L8 — tests whether suppression
        #     amplifies or merely adds independently)
        CompositionSpec(
            label="steer_suppress_same_layer_L8",
            composition_type="diff_dir_same_layer",
            interventions=(digit_L8, suppress_alpha_L8),
        ),
    ]


# ---------------------------------------------------------------------------
# Feature-index lookup helpers
# ---------------------------------------------------------------------------

def find_top_feature_for_concept(
    model: Any,
    sae: Any,
    hook_name: str,
    concept_prompts: list[str],
    max_len: int = 48,
) -> int:
    """Return the SAE feature index most activated by concept_prompts.

    Simple max-mean strategy: encode all positions through the SAE, average
    per feature, return argmax.  Mirrors the spirit of encode_acts() in
    effect_vectors.py without importing it (to keep this file self-contained).
    """
    act_sums = None
    n_positions = 0
    for p in concept_prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > max_len:
            toks = toks[:, :max_len]
        with torch.no_grad():
            _, cache = model.run_with_cache(toks, names_filter=hook_name)
            acts = sae.encode(cache[hook_name]).squeeze(0).float().cpu().numpy()
        if act_sums is None:
            act_sums = acts.sum(axis=0)
        else:
            act_sums += acts.sum(axis=0)
        n_positions += acts.shape[0]
    mean_acts = act_sums / max(n_positions, 1)
    return int(np.argmax(mean_acts))


def compute_natural_magnitude(
    model: Any,
    sae: Any,
    hook_name: str,
    feature_idx: int,
    concept_prompts: list[str],
    max_len: int = 48,
) -> float:
    """Mean activation of feature_idx on concept_prompts (natural magnitude)."""
    vals = []
    for p in concept_prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > max_len:
            toks = toks[:, :max_len]
        with torch.no_grad():
            _, cache = model.run_with_cache(toks, names_filter=hook_name)
            acts = sae.encode(cache[hook_name]).squeeze(0)
        vals.append(acts[:, feature_idx].float().cpu().numpy())
    all_vals = np.concatenate(vals)
    active = all_vals[all_vals > 0]
    return float(active.mean()) if len(active) > 0 else 1.0


# ---------------------------------------------------------------------------
# Target-token ID enumeration (mirrors steering.py)
# ---------------------------------------------------------------------------

def _get_target_token_ids(tokenizer: Any, label_fn, vocab_size: int) -> list[int]:
    """Enumerate token IDs where label_fn(decode(id)) is truthy."""
    ids = []
    for tid in range(vocab_size):
        try:
            tok_str = tokenizer.decode([tid])
            if label_fn(tok_str):
                ids.append(tid)
        except Exception:
            continue
    return ids


def _digit_label_fn(s: str) -> bool:
    return any(c.isdigit() for c in s)


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------

def write_csv(results: list[RunResult], out_path: Path) -> None:
    """Write all RunResult records to a CSV file."""
    if not results:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(results[0]).keys())
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def write_report(results: list[RunResult], out_dir: Path) -> None:
    """Write a brief markdown report summarising per-composition statistics."""
    from collections import defaultdict
    import math

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "report.md"

    by_comp: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        by_comp[r.composition_label].append(r)

    lines = [
        "# Exp 3 Composition Results",
        "",
        "Metric: `additivity_ratio = delta(A+B) / (delta_A + delta_B)`.  "
        "1 = additive, <1 = saturation, >1 = amplification.",
        "",
        "| composition | type | mean_ratio | std_ratio | mean_dAB | "
        "off_target_delta | entropy_abs | top_k_drift | kl_full |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for label, recs in by_comp.items():
        ratios = [r.additivity_ratio for r in recs if math.isfinite(r.additivity_ratio)]
        dABs = [r.delta_AB for r in recs]
        offts = [r.off_target_delta for r in recs]
        ents = [r.entropy_abs for r in recs]
        topks = [r.top_k_drift for r in recs]
        kls = [r.kl_full_vocab for r in recs]
        ctype = recs[0].composition_type if recs else ""

        def fmt(vals, fmt_str=".3f"):
            if not vals:
                return "n/a"
            v = np.mean(vals)
            return f"{v:{fmt_str}}"

        lines.append(
            f"| {label} | {ctype} | {fmt(ratios)} | "
            f"{np.std(ratios):.3f if ratios else 'n/a'} | "
            f"{fmt(dABs)} | {fmt(offts)} | {fmt(ents)} | "
            f"{fmt(topks)} | {fmt(kls)} |"
        )

    lines += [
        "",
        "## Interpretation thresholds",
        "",
        "| metric | additive zone | flag zone |",
        "|---|---|---|",
        "| additivity_ratio | 0.8 – 1.2 | < 0.5 or > 1.5 |",
        "| off_target_delta | < 0.5 | > 2.0 |",
        "| top_k_drift | < 0.3 | > 0.6 |",
        "| kl_full_vocab | < 0.1 | > 0.5 |",
    ]

    summary_path.write_text("\n".join(lines))
    print(f"Report written to {summary_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(prog="exp3-composition-harness")
    parser.add_argument(
        "--concept", default="digit",
        help="Primary target concept name (default: digit).",
    )
    parser.add_argument(
        "--n-prompts", type=int, default=20,
        help="Number of wikitext prompts (default: 20).",
    )
    parser.add_argument(
        "--prompts-seed", type=int, default=46,
        help="RNG seed for prompt sampling.",
    )
    parser.add_argument(
        "--max-len", type=int, default=32,
        help="Max token length per prompt.",
    )
    parser.add_argument(
        "--out", default="reports/exp3_composition/composition_results.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--compositions-json", default=None,
        help="Optional JSON file overriding the default composition suite.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_dir = out_path.parent
    verbose = not args.quiet

    # ------------------------------------------------------------------
    # 1. Load model + SAEs  (mirrors batch_audit.py loading pattern)
    # ------------------------------------------------------------------
    if verbose:
        print("Loading gemma-2-2b (bf16, no_processing)...")

    from transformer_lens import HookedTransformer
    from sae_lens import SAE

    model = HookedTransformer.from_pretrained_no_processing(
        "gemma-2-2b", device="cpu", dtype=torch.bfloat16,
    )
    model.eval()

    sae_release = "gemma-scope-2b-pt-res-canonical"

    if verbose:
        print("Loading SAE layer 8...")
    sae_8_raw = SAE.from_pretrained(
        release=sae_release,
        sae_id="layer_8/width_16k/canonical",
        device="cpu",
    )
    sae_8: Any = sae_8_raw[0] if isinstance(sae_8_raw, tuple) else sae_8_raw
    sae_8 = sae_8.to(torch.bfloat16)

    if verbose:
        print("Loading SAE layer 12...")
    sae_12_raw = SAE.from_pretrained(
        release=sae_release,
        sae_id="layer_12/width_16k/canonical",
        device="cpu",
    )
    sae_12: Any = sae_12_raw[0] if isinstance(sae_12_raw, tuple) else sae_12_raw
    sae_12 = sae_12.to(torch.bfloat16)

    sae_by_layer = {8: sae_8, 12: sae_12}
    hook_8 = "blocks.8.hook_resid_post"
    hook_12 = "blocks.12.hook_resid_post"

    # ------------------------------------------------------------------
    # 2. Sample prompts from wikitext
    # ------------------------------------------------------------------
    if verbose:
        print("Sampling prompts from wikitext-2...")
    from datasets import load_dataset  # type: ignore
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
    pool: list[str] = []
    for ex in ds:
        text = ex["text"].strip()
        if len(text) < 80:
            continue
        pool.append(text[:300])
        if len(pool) >= args.n_prompts * 5:
            break
    rng_sample = np.random.default_rng(args.prompts_seed)
    idx = rng_sample.choice(len(pool), size=min(args.n_prompts, len(pool)), replace=False)
    prompts = [pool[i] for i in sorted(idx)]
    if verbose:
        print(f"Sampled {len(prompts)} prompts.")

    # ------------------------------------------------------------------
    # 3. Concept-specific prompt battery for feature-index lookup
    # ------------------------------------------------------------------
    # Hard-coded concept prompts for the primary concept (digit).
    # For a full sweep, supply via --compositions-json.
    concept_prompts_L8 = [
        "The train arrived at platform 3 at 10:47.",
        "She scored 98 out of 100 on the exam.",
        "The temperature dropped to -5 degrees.",
        "Room 204 was reserved for the conference.",
        "His PIN was 7291 and he forgot it immediately.",
    ]
    concept_prompts_L12 = concept_prompts_L8   # same set for consistency

    # Alphabetic / capitalized concept prompts (for near-concept features)
    alphabetic_concept_prompts = [
        "The quick brown fox jumps over the lazy dog.",
        "She carefully read the letter from her mother.",
        "All participants must register before attending.",
    ]
    capitalized_concept_prompts = [
        "London is the capital of England.",
        "Shakespeare wrote Hamlet and Macbeth.",
        "The Amazon flows through Brazil.",
    ]

    # ------------------------------------------------------------------
    # 4. Find feature indices via mean-activation lookup
    # ------------------------------------------------------------------
    if verbose:
        print("Finding top digit feature at L8 and L12...")
    digit_L8_fidx = find_top_feature_for_concept(
        model, sae_8, hook_8, concept_prompts_L8, max_len=args.max_len
    )
    digit_L12_fidx = find_top_feature_for_concept(
        model, sae_12, hook_12, concept_prompts_L12, max_len=args.max_len
    )
    if verbose:
        print(f"  digit L8  -> feature #{digit_L8_fidx}")
        print(f"  digit L12 -> feature #{digit_L12_fidx}")

    if verbose:
        print("Finding capitalized feature at L12...")
    cap_L12_fidx = find_top_feature_for_concept(
        model, sae_12, hook_12, capitalized_concept_prompts, max_len=args.max_len
    )
    if verbose:
        print(f"  capitalized L12 -> feature #{cap_L12_fidx}")

    if verbose:
        print("Finding alphabetic feature at L8...")
    alpha_L8_fidx = find_top_feature_for_concept(
        model, sae_8, hook_8, alphabetic_concept_prompts, max_len=args.max_len
    )
    if verbose:
        print(f"  alphabetic L8 -> feature #{alpha_L8_fidx}")

    # ------------------------------------------------------------------
    # 5. Compute natural magnitude for the primary concept
    # ------------------------------------------------------------------
    natural_magnitude = compute_natural_magnitude(
        model, sae_8, hook_8, digit_L8_fidx, concept_prompts_L8, max_len=args.max_len
    )
    if verbose:
        print(f"Natural magnitude (digit, L8): {natural_magnitude:.4f}")

    # ------------------------------------------------------------------
    # 6. Target-token IDs for "digit" concept
    # ------------------------------------------------------------------
    tokenizer = model.tokenizer
    vocab_size = tokenizer.vocab_size or 256_000
    target_token_ids = _get_target_token_ids(tokenizer, _digit_label_fn, vocab_size)
    if verbose:
        print(f"Target token count (digit): {len(target_token_ids)}")
    if not target_token_ids:
        raise ValueError(
            "No target tokens found for concept. "
            "Check that the tokenizer is loaded correctly."
        )

    # ------------------------------------------------------------------
    # 7. Build composition suite
    # ------------------------------------------------------------------
    if args.compositions_json is not None:
        # Load custom specs from JSON.  Schema: list of dicts matching
        # CompositionSpec field names, with interventions as list of dicts
        # matching InterventionSpec field names.
        raw = json.loads(Path(args.compositions_json).read_text())
        compositions: list[CompositionSpec] = []
        for d in raw:
            specs_raw = d.pop("interventions")
            specs_parsed = tuple(InterventionSpec(**s) for s in specs_raw)
            compositions.append(CompositionSpec(**d, interventions=specs_parsed))
        if verbose:
            print(f"Loaded {len(compositions)} custom compositions from {args.compositions_json}.")
    else:
        compositions = build_default_compositions(
            digit_L8_fidx=digit_L8_fidx,
            digit_L12_fidx=digit_L12_fidx,
            capitalized_L12_fidx=cap_L12_fidx,
            alphabetic_L8_fidx=alpha_L8_fidx,
            natural_magnitude=natural_magnitude,
        )
        if verbose:
            print(f"Using {len(compositions)} default compositions.")

    # ------------------------------------------------------------------
    # 8. Run experiment
    # ------------------------------------------------------------------
    t0 = time.time()
    results = run_composition_experiment(
        model=model,
        sae_by_layer=sae_by_layer,
        compositions=compositions,
        prompts=prompts,
        target_token_ids=target_token_ids,
        max_len=args.max_len,
        verbose=verbose,
    )
    elapsed = time.time() - t0
    if verbose:
        print(f"\nExperiment complete in {elapsed:.1f}s. {len(results)} records.")

    # ------------------------------------------------------------------
    # 9. Write outputs
    # ------------------------------------------------------------------
    write_csv(results, out_path)
    write_report(results, out_dir)

    if verbose:
        print(f"\nCSV -> {out_path}")
        print(f"Report -> {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
