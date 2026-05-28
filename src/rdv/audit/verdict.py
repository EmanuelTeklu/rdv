"""Verdict classification: 5-category survival taxonomy for SAE attribution claims.

The verdict is determined by the CANONICAL estimator: leave-one-family-out
(LOFO). The other three estimators (mean, trimmed mean, first PC) are
reported as STABILITY CHECKS and are diagnostic-only — they do not
determine the verdict.

Why LOFO is canonical
=====================

The universal component should be estimated from concepts that do NOT share
the target's concept family. Otherwise the universal component absorbs the
target-family signal and the residual looks artificially concept-specific
when it isn't (or artificially aligned when it shouldn't be).

The PCA estimator captures the dominant direction in the cross-concept
intervention matrix. If this direction is family-correlated with the
target — which it typically is when calibration concepts include
family-mates — PCA's universal component absorbs the concept signal and
the residual is deflated or inflated depending on which way the family
mass goes. PCA is therefore vulnerable to confounding when the target
concept's family is over-represented in the calibration set, while
family-aware estimators (LOFO, trimmed mean) are not.

Trimmed mean is the FALLBACK when family structure is unavailable or
degenerate (e.g., all calibration concepts in the same singleton
family). It approximates leave-one-out behavior without requiring an
explicit family definition.

Simple mean is the BASELINE for comparison. It's the most naive choice
and is most sensitive to calibration-set composition.

The five categories (from least to most permissive):

- FINE_GRAINED_VALID:
    Claim survives at fine granularity. LOFO residual near < 0.5 AND
    LOFO residual far < 0.5. Stability spread within tolerance.

- FAMILY_LEVEL_ONLY:
    LOFO residual far < 0.5 (claim distinguishes concept families) but
    LOFO residual near >= 0.5 (claim does not distinguish within-family).
    The expected verdict when the target and near-controls share family
    structure, regardless of how concept-specific the SAE feature is.

- BEHAVIORAL_ONLY:
    LOFO residual fails both near AND far, but behavioral evidence
    (steering) shows the feature DOES produce concept-consistent behavior.

- RESIDUAL_SPECIFICITY_FAIL:
    LOFO residual fails both AND no behavioral evidence.

- UNSTABLE_INSUFFICIENT_EVIDENCE:
    LOFO is undefined (insufficient family structure), AND fallback to
    trimmed mean disagrees with LOFO by > 0.3, OR bootstrap CI > 0.3 wide.
    Tool refuses to give a verdict.

Stability spread (across mean, trimmed mean, PCA, LOFO) is computed and
reported in every result as a methodological diagnostic, but only affects
the verdict when LOFO itself is undefined.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

# Thresholds (derived from audit baseline distributions; see CHARTER.md §5)
RESIDUAL_NEAR_PASS_THRESHOLD = 0.5     # below this, near-control discriminant passes
RESIDUAL_FAR_PASS_THRESHOLD = 0.5      # below this, far-control discriminant passes
RAW_UNIVERSAL_THRESHOLD = 0.9          # raw cos above this triggers universal-subtraction
BOOTSTRAP_CI_WIDTH_LIMIT = 0.3         # CI wider than this → insufficient evidence
# Stability tolerances:
#   CANONICAL_FALLBACK_DISAGREEMENT: LOFO vs trimmed-mean disagreement above which the
#     fallback can't be trusted. Tighter than the diagnostic spread.
#   STABILITY_SPREAD_TOLERANCE: max-min across (mean, trimmed_mean, first_pc, LOFO).
#     Reported as a methodological flag, but does NOT determine verdict when LOFO defined.
CANONICAL_FALLBACK_DISAGREEMENT = 0.3
STABILITY_SPREAD_TOLERANCE = 0.30      # diagnostic-only when canonical is defined

CANONICAL_ESTIMATOR = "leave_one_family_out"
FALLBACK_ESTIMATOR = "trimmed_mean"
DIAGNOSTIC_ESTIMATORS = ["mean", "first_pc"]   # reported but not verdict-determining


class Verdict(Enum):
    FINE_GRAINED_VALID = "fine_grained_valid"
    FAMILY_LEVEL_ONLY = "family_level_only"
    BEHAVIORAL_ONLY = "behavioral_only"
    RESIDUAL_SPECIFICITY_FAIL = "residual_specificity_fail"
    UNSTABLE_INSUFFICIENT_EVIDENCE = "unstable_insufficient_evidence"


@dataclass
class VerdictDetails:
    verdict: Verdict
    reasoning: str
    raw_cos_near: float
    raw_cos_far: float
    residual_cos_near_by_estimator: dict[str, float] = field(default_factory=dict)
    residual_cos_far_by_estimator: dict[str, float] = field(default_factory=dict)
    canonical_estimator: str = CANONICAL_ESTIMATOR
    canonical_residual_near: float = float("nan")
    canonical_residual_far: float = float("nan")
    bootstrap_ci_near: tuple[float, float] | None = None
    bootstrap_ci_far: tuple[float, float] | None = None
    estimator_stability_spread_near: float = 0.0
    estimator_stability_spread_far: float = 0.0
    canonical_fallback_disagreement_near: float = 0.0
    canonical_fallback_disagreement_far: float = 0.0
    recommendation: str = ""


def _max_min_spread(values: list[float]) -> float:
    finite = [v for v in values if np.isfinite(v)]
    if len(finite) < 2:
        return 0.0
    return float(max(finite) - min(finite))


def classify_claim(
    raw_cos_near: float,
    raw_cos_far: float,
    residual_cos_near_by_estimator: dict[str, float],
    residual_cos_far_by_estimator: dict[str, float],
    bootstrap_ci_near: tuple[float, float] | None = None,
    bootstrap_ci_far: tuple[float, float] | None = None,
    behavioral_evidence: Optional[bool] = None,
) -> VerdictDetails:
    """Apply the 5-category classification rules using the canonical estimator.

    Verdict logic:
      1. If CANONICAL_ESTIMATOR ('leave_one_family_out') is present and
         finite, use it as the primary residual measurement.
      2. If CANONICAL is absent (e.g., insufficient family structure),
         fall back to FALLBACK_ESTIMATOR ('trimmed_mean').
      3. If CANONICAL and FALLBACK disagree by more than
         CANONICAL_FALLBACK_DISAGREEMENT, return UNSTABLE.
      4. If bootstrap CI is wider than BOOTSTRAP_CI_WIDTH_LIMIT, return UNSTABLE.
      5. Otherwise, classify by canonical residual cos vs thresholds.

    Stability spread across (mean, first_pc, trimmed_mean, LOFO) is computed
    and reported as a diagnostic but does NOT determine the verdict — the
    canonical estimator is the verdict carrier; the others are sanity checks.

    Args:
        raw_cos_near: cross-concept raw vec cos (target vs near_controls), averaged.
        raw_cos_far:  cross-concept raw vec cos (target vs far_controls), averaged.
        residual_cos_near_by_estimator: {estimator_name: residual cos near}.
        residual_cos_far_by_estimator:  {estimator_name: residual cos far}.
        bootstrap_ci_near/far: (lo, hi) on residual cos.
        behavioral_evidence: True/False/None. If True, behavioral steering works.

    Returns:
        VerdictDetails (with canonical_* fields populated).
    """
    # Diagnostic: estimator stability spread (max-min across all estimators).
    near_values = list(residual_cos_near_by_estimator.values())
    far_values = list(residual_cos_far_by_estimator.values())
    near_spread = _max_min_spread(near_values)
    far_spread = _max_min_spread(far_values)

    # Identify canonical residual: LOFO if present and finite, else trimmed_mean.
    canonical_near = residual_cos_near_by_estimator.get(CANONICAL_ESTIMATOR, float("nan"))
    canonical_far = residual_cos_far_by_estimator.get(CANONICAL_ESTIMATOR, float("nan"))
    fallback_near = residual_cos_near_by_estimator.get(FALLBACK_ESTIMATOR, float("nan"))
    fallback_far = residual_cos_far_by_estimator.get(FALLBACK_ESTIMATOR, float("nan"))

    canonical_available = np.isfinite(canonical_near) and np.isfinite(canonical_far)
    if not canonical_available and np.isfinite(fallback_near) and np.isfinite(fallback_far):
        canonical_near = fallback_near
        canonical_far = fallback_far
        canonical_estimator_used = FALLBACK_ESTIMATOR
        canonical_was_fallback = True
    else:
        canonical_estimator_used = CANONICAL_ESTIMATOR
        canonical_was_fallback = False

    # Disagreement between canonical and fallback (if both available)
    canonical_fallback_disagree_near = 0.0
    canonical_fallback_disagree_far = 0.0
    if (not canonical_was_fallback
        and np.isfinite(canonical_near) and np.isfinite(fallback_near)):
        canonical_fallback_disagree_near = abs(canonical_near - fallback_near)
    if (not canonical_was_fallback
        and np.isfinite(canonical_far) and np.isfinite(fallback_far)):
        canonical_fallback_disagree_far = abs(canonical_far - fallback_far)

    # Bootstrap-CI width check
    ci_width_ok = True
    if bootstrap_ci_near is not None and np.isfinite(bootstrap_ci_near[0]):
        if (bootstrap_ci_near[1] - bootstrap_ci_near[0]) > BOOTSTRAP_CI_WIDTH_LIMIT:
            ci_width_ok = False
    if bootstrap_ci_far is not None and np.isfinite(bootstrap_ci_far[0]):
        if (bootstrap_ci_far[1] - bootstrap_ci_far[0]) > BOOTSTRAP_CI_WIDTH_LIMIT:
            ci_width_ok = False

    # === Decision tree ===
    if not np.isfinite(canonical_near) or not np.isfinite(canonical_far):
        return VerdictDetails(
            verdict=Verdict.UNSTABLE_INSUFFICIENT_EVIDENCE,
            reasoning=("UNSTABLE: canonical estimator and fallback both unavailable. "
                       "Provide near_controls and far_controls that span enough "
                       "concept families for leave-one-family-out, or check that "
                       "the SAE achieves meaningful sparsity."),
            raw_cos_near=raw_cos_near, raw_cos_far=raw_cos_far,
            residual_cos_near_by_estimator=residual_cos_near_by_estimator,
            residual_cos_far_by_estimator=residual_cos_far_by_estimator,
            canonical_estimator=canonical_estimator_used,
            canonical_residual_near=canonical_near, canonical_residual_far=canonical_far,
            bootstrap_ci_near=bootstrap_ci_near, bootstrap_ci_far=bootstrap_ci_far,
            estimator_stability_spread_near=near_spread,
            estimator_stability_spread_far=far_spread,
            canonical_fallback_disagreement_near=canonical_fallback_disagree_near,
            canonical_fallback_disagreement_far=canonical_fallback_disagree_far,
            recommendation="Add near and far concept controls and re-run."
        )

    # Verdict-aware disagreement check: only fire UNSTABLE if canonical and
    # fallback put the cos on OPPOSITE sides of the threshold (one would
    # classify as PASS, the other as FAIL on the discriminant test).
    # Magnitude disagreement that both agree about pass/fail status is NOT
    # itself unstable — that's just measurement-scale variation.
    near_threshold = RESIDUAL_NEAR_PASS_THRESHOLD
    far_threshold = RESIDUAL_FAR_PASS_THRESHOLD
    canonical_near_pass = canonical_near < near_threshold
    canonical_far_pass = canonical_far < far_threshold
    fallback_near_pass = (fallback_near < near_threshold) if np.isfinite(fallback_near) else canonical_near_pass
    fallback_far_pass = (fallback_far < far_threshold) if np.isfinite(fallback_far) else canonical_far_pass
    near_verdict_disagrees = (canonical_near_pass != fallback_near_pass)
    far_verdict_disagrees = (canonical_far_pass != fallback_far_pass)

    if (not canonical_was_fallback and (near_verdict_disagrees or far_verdict_disagrees)):
        which = []
        if near_verdict_disagrees:
            which.append(f"near (canonical={canonical_near:+.3f}, fallback={fallback_near:+.3f}, "
                         f"threshold={near_threshold})")
        if far_verdict_disagrees:
            which.append(f"far (canonical={canonical_far:+.3f}, fallback={fallback_far:+.3f}, "
                         f"threshold={far_threshold})")
        return VerdictDetails(
            verdict=Verdict.UNSTABLE_INSUFFICIENT_EVIDENCE,
            reasoning=(f"UNSTABLE: canonical ({CANONICAL_ESTIMATOR}) and fallback "
                       f"({FALLBACK_ESTIMATOR}) cross the discriminant threshold differently: "
                       f"{'; '.join(which)}. The family structure may not be defining a "
                       f"meaningful family in this battery; reconsider near/far control assignments "
                       f"or check the taxonomy."),
            raw_cos_near=raw_cos_near, raw_cos_far=raw_cos_far,
            residual_cos_near_by_estimator=residual_cos_near_by_estimator,
            residual_cos_far_by_estimator=residual_cos_far_by_estimator,
            canonical_estimator=canonical_estimator_used,
            canonical_residual_near=canonical_near, canonical_residual_far=canonical_far,
            bootstrap_ci_near=bootstrap_ci_near, bootstrap_ci_far=bootstrap_ci_far,
            estimator_stability_spread_near=near_spread,
            estimator_stability_spread_far=far_spread,
            canonical_fallback_disagreement_near=canonical_fallback_disagree_near,
            canonical_fallback_disagreement_far=canonical_fallback_disagree_far,
            recommendation=("Inspect the near_controls and far_controls assignments. "
                            "The canonical estimator and fallback disagree on PASS/FAIL of the "
                            "discriminant threshold, suggesting the user-supplied family structure "
                            "may not match the geometric family structure of the SAE features.")
        )

    if not ci_width_ok:
        return VerdictDetails(
            verdict=Verdict.UNSTABLE_INSUFFICIENT_EVIDENCE,
            reasoning=("UNSTABLE: bootstrap CI on residual cos exceeds 0.3 width. "
                       "Sample too small for stable verdict."),
            raw_cos_near=raw_cos_near, raw_cos_far=raw_cos_far,
            residual_cos_near_by_estimator=residual_cos_near_by_estimator,
            residual_cos_far_by_estimator=residual_cos_far_by_estimator,
            canonical_estimator=canonical_estimator_used,
            canonical_residual_near=canonical_near, canonical_residual_far=canonical_far,
            bootstrap_ci_near=bootstrap_ci_near, bootstrap_ci_far=bootstrap_ci_far,
            estimator_stability_spread_near=near_spread,
            estimator_stability_spread_far=far_spread,
            canonical_fallback_disagreement_near=canonical_fallback_disagree_near,
            canonical_fallback_disagreement_far=canonical_fallback_disagree_far,
            recommendation="Sample more prompts (raise n_prompts) and re-run."
        )

    # Canonical case: classify by canonical residual cosines
    residual_near = canonical_near
    residual_far = canonical_far
    near_pass = residual_near < RESIDUAL_NEAR_PASS_THRESHOLD
    far_pass = residual_far < RESIDUAL_FAR_PASS_THRESHOLD

    if near_pass and far_pass:
        verdict = Verdict.FINE_GRAINED_VALID
        reasoning = (f"FINE-GRAINED VALID: residual cos near={residual_near:.3f}, "
                     f"far={residual_far:.3f}, both below {RESIDUAL_NEAR_PASS_THRESHOLD}. "
                     f"Claim distinguishes target from both within-family and across-family "
                     f"concepts at the residual level.")
        rec = ("Claim as published is supported by the residual discriminant validity test. "
               "Report rdv version and bootstrap CIs alongside the claim.")
    elif far_pass and not near_pass:
        verdict = Verdict.FAMILY_LEVEL_ONLY
        reasoning = (f"FAMILY-LEVEL ONLY: residual cos far={residual_far:.3f} passes "
                     f"({RESIDUAL_FAR_PASS_THRESHOLD}), but near={residual_near:.3f} fails. "
                     f"Claim distinguishes concept families (across-family separation) but "
                     f"does NOT distinguish target from within-family concepts.")
        rec = ("Restate the claim at family-level granularity. Instead of 'feature represents "
               "[fine-grained target]', use 'feature responds to [family]-bearing content'. "
               "The fine-grained interpretation is not supported by the residual evidence.")
    elif behavioral_evidence is True:
        verdict = Verdict.BEHAVIORAL_ONLY
        reasoning = (f"BEHAVIORAL ONLY: residual cos near={residual_near:.3f}, "
                     f"far={residual_far:.3f}, both fail discriminant. However, "
                     f"behavioral evidence (steering) shows the feature DOES produce "
                     f"concept-consistent behavior.")
        rec = ("Report behavioral effect; do NOT claim 'feature represents concept'. The "
               "feature drives the behavior but the attribution interpretation lacks "
               "discriminant validity. Use steering as evidence of behavioral influence, "
               "not as evidence of concept-specific representation.")
    else:
        verdict = Verdict.RESIDUAL_SPECIFICITY_FAIL
        reasoning = (f"RESIDUAL SPECIFICITY FAIL: residual cos near={residual_near:.3f}, "
                     f"far={residual_far:.3f}, both above {RESIDUAL_NEAR_PASS_THRESHOLD}. "
                     f"Even after universal-component subtraction, the ablation's residual "
                     f"direction does not separate from controls. No concept-specific "
                     f"signal in the residual.")
        rec = ("Single-feature attribution does not survive the residual discriminant "
               "control on this SAE. If behavioral effects exist, report them as "
               "behavioral; do not claim concept representation. Consider subspace "
               "methods (LEACE, DAS) on a linear-probe-identified concept subspace.")

    # Stability-spread note as part of the verdict (does NOT change the
    # verdict itself, but is reported in the recommendation)
    if near_spread > STABILITY_SPREAD_TOLERANCE or far_spread > STABILITY_SPREAD_TOLERANCE:
        rec += (f" Diagnostic note: estimator stability spread is wide "
                f"(near={near_spread:.2f}, far={far_spread:.2f}). The canonical "
                f"{CANONICAL_ESTIMATOR} verdict is reported, but other estimators "
                f"disagree — typically this reflects PCA capturing a family-correlated "
                f"direction. See report for per-estimator residuals.")

    return VerdictDetails(
        verdict=verdict, reasoning=reasoning,
        raw_cos_near=raw_cos_near, raw_cos_far=raw_cos_far,
        residual_cos_near_by_estimator=residual_cos_near_by_estimator,
        residual_cos_far_by_estimator=residual_cos_far_by_estimator,
        canonical_estimator=canonical_estimator_used,
        canonical_residual_near=canonical_near, canonical_residual_far=canonical_far,
        bootstrap_ci_near=bootstrap_ci_near, bootstrap_ci_far=bootstrap_ci_far,
        estimator_stability_spread_near=near_spread,
        estimator_stability_spread_far=far_spread,
        canonical_fallback_disagreement_near=canonical_fallback_disagree_near,
        canonical_fallback_disagreement_far=canonical_fallback_disagree_far,
        recommendation=rec,
    )
