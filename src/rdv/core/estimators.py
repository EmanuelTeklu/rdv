"""Universal-component estimators.

Different choices of how to estimate the cross-concept-shared "universal"
direction. The verdict must be stable across estimators; otherwise rdv
reports the claim as "unstable verdict, not classifiable under current
controls" rather than forcing a result.

This is the construct-validity principle: the methodological choice
(which estimator to use) should not determine the empirical conclusion.
"""
from __future__ import annotations
from typing import Sequence

import numpy as np


class UniversalComponentEstimator:
    """Base class. Subclasses implement estimate(stacked_effects) -> universal_component."""
    name: str = "base"
    description: str = ""

    def estimate(
        self, stacked_effects: np.ndarray, calibration_concepts: list[str] | None = None
    ) -> np.ndarray:
        """Compute the per-token universal-component direction.

        stacked_effects: [n_concepts, n_tokens, d_vocab] — concept-aligned effect vectors.
        calibration_concepts: optional subset of concept names used to estimate.

        Returns:
            universal_component: [n_tokens, d_vocab] — per-token shared direction.
        """
        raise NotImplementedError


class MeanEstimator(UniversalComponentEstimator):
    """Per-token mean across calibration concepts.

    This is the simplest estimator and the most sensitive to calibration-set
    composition. If one concept's effect vector is large, it dominates.
    """
    name = "mean"
    description = "Per-token cross-concept mean of effect vectors"

    def estimate(self, stacked_effects, calibration_concepts=None):
        return stacked_effects.mean(axis=0)


class TrimmedMeanEstimator(UniversalComponentEstimator):
    """Per-token trimmed mean (drops top and bottom decile per vocab-dim).

    More robust to outlier concepts that have extreme effects.
    """
    name = "trimmed_mean"
    description = "Per-token trimmed mean (drop 10% extremes per vocab dim)"

    def __init__(self, trim_fraction: float = 0.10):
        self.trim_fraction = trim_fraction

    def estimate(self, stacked_effects, calibration_concepts=None):
        n_c = stacked_effects.shape[0]
        n_trim = max(0, int(np.floor(n_c * self.trim_fraction)))
        if n_trim == 0 or n_c <= 2 * n_trim + 1:
            return stacked_effects.mean(axis=0)
        # Sort along concept axis; trim the extremes; take mean of the middle.
        sorted_eff = np.sort(stacked_effects, axis=0)
        trimmed = sorted_eff[n_trim : n_c - n_trim]
        return trimmed.mean(axis=0)


class FirstPCEstimator(UniversalComponentEstimator):
    """Project onto the first principal component of all (token × concept)
    effect vectors. The "universal direction" is the single dominant vocab-
    space direction that all ablations share.

    Uses randomized truncated SVD (k=1) via scipy.sparse.linalg.svds, which
    is memory-efficient on large vocab dimensions. A full SVD on the
    (n_concepts * n_tokens × d_vocab) matrix is prohibitive for typical
    transformer vocabularies (d_vocab ≈ 50k); the rank-1 truncated SVD
    avoids the O(min(n,p)) memory blowup.
    """
    name = "first_pc"
    description = "First principal component (rank-1 truncated SVD) over (token × concept) effect vectors"

    def __init__(self, max_samples: int = 2000, seed: int = 46):
        # If the input has more (concept × token) rows than max_samples,
        # subsample to keep memory bounded. The PC is then applied to ALL
        # tokens (the subsample is only used for estimation).
        self.max_samples = max_samples
        self.seed = seed

    def estimate(self, stacked_effects, calibration_concepts=None):
        n_c, n_t, d_v = stacked_effects.shape
        # Stack all (concept × token) vectors
        all_vectors = stacked_effects.reshape(n_c * n_t, d_v)
        mean_vec = all_vectors.mean(axis=0)

        # Subsample if too large
        if all_vectors.shape[0] > self.max_samples:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(all_vectors.shape[0], size=self.max_samples, replace=False)
            sample = all_vectors[idx] - mean_vec
        else:
            sample = all_vectors - mean_vec

        # Memory-efficient rank-1 SVD: use power iteration over A.T @ A,
        # but we use sample @ sample.T which is (n_samples × n_samples) instead
        # of (d_vocab × d_vocab). n_samples = max_samples = 2000 → 32 MB matrix,
        # much smaller than 50257².
        gram = sample @ sample.T   # (n_samples, n_samples)
        # Top eigenvalue/eigenvector of gram via eigsh (k=1)
        try:
            from scipy.sparse.linalg import eigsh
            eigvals, eigvecs = eigsh(gram.astype(np.float64), k=1, which="LM")
            # First left singular vector of sample = eigvecs[:, 0]
            u = eigvecs[:, 0]
            # Recover the right singular vector (first PC) as sample.T @ u / sigma
            sigma = float(np.sqrt(max(eigvals[0], 1e-12)))
            first_pc = (sample.T @ u) / sigma
        except Exception:
            # Fallback: power iteration (rare; only if eigsh fails)
            d = sample.shape[1]
            rng = np.random.default_rng(self.seed)
            v = rng.standard_normal(d)
            v /= np.linalg.norm(v) + 1e-12
            for _ in range(50):
                v = sample.T @ (sample @ v)
                v /= np.linalg.norm(v) + 1e-12
            first_pc = v
        # Normalize
        first_pc = first_pc / (np.linalg.norm(first_pc) + 1e-12)

        # Build per-token universal component using the recovered PC on the
        # FULL data (not just the subsample): at token t, project each concept's
        # effect onto first_pc, average across concepts, then express as PC + mean.
        per_t_concept_proj = (stacked_effects @ first_pc)   # [n_c, n_t]
        mean_proj_per_t = per_t_concept_proj.mean(axis=0)   # [n_t]
        universal_per_t = mean_proj_per_t[:, None] * first_pc[None, :] + mean_vec[None, :]
        return universal_per_t


class LeaveOneFamilyOutEstimator(UniversalComponentEstimator):
    """For each target concept, estimate the universal component from
    concepts in OTHER families. This prevents the universal estimator
    from absorbing target-family signal.

    Requires a `family_assignments` dict mapping concept_name → family_name.
    Falls back to MeanEstimator when no family info is available.

    This is the construct-validity-discipline-required estimator: it
    mimics the convergent-discriminant matrix from Campbell-Fiske, where
    different methods measuring the same construct vs same method
    measuring different constructs are explicitly cross-validated.
    """
    name = "leave_one_family_out"
    description = ("Per-concept universal-component computed from concepts in OTHER "
                   "families. Prevents universal-component from absorbing target-family signal.")

    def __init__(self, family_assignments: dict[str, str], base_estimator: UniversalComponentEstimator | None = None):
        self.family_assignments = family_assignments
        self.base = base_estimator or TrimmedMeanEstimator()

    def estimate_per_target(
        self,
        stacked_effects: np.ndarray,
        concepts: list[str],
        target_concept: str,
    ) -> np.ndarray:
        """Estimate universal component using only concepts NOT in target's family."""
        target_family = self.family_assignments.get(target_concept)
        if target_family is None:
            # Unknown family: fall back to leave-one-concept-out
            other_idx = [i for i, c in enumerate(concepts) if c != target_concept]
        else:
            other_idx = [i for i, c in enumerate(concepts)
                         if self.family_assignments.get(c) != target_family]
        if len(other_idx) < 2:
            # Insufficient out-of-family concepts; fall back to all-but-target.
            other_idx = [i for i, c in enumerate(concepts) if c != target_concept]
        subset = stacked_effects[other_idx]
        return self.base.estimate(subset)

    def estimate(self, stacked_effects, calibration_concepts=None):
        # Not used directly; per-target estimate is the right primitive.
        return self.base.estimate(stacked_effects)


def all_v1_estimators(family_assignments: dict[str, str] | None = None) -> list[UniversalComponentEstimator]:
    """The four estimators rdv v1 ships with. The verdict must be stable
    across all four for a claim to receive a non-"unstable" verdict."""
    estimators: list[UniversalComponentEstimator] = [
        MeanEstimator(),
        TrimmedMeanEstimator(trim_fraction=0.10),
        FirstPCEstimator(),
    ]
    if family_assignments:
        estimators.append(LeaveOneFamilyOutEstimator(family_assignments=family_assignments))
    return estimators


def compute_residuals(
    delta_logit_per_concept: dict[str, np.ndarray],
    estimator: UniversalComponentEstimator,
    target_concept: str | None = None,
) -> dict[str, np.ndarray]:
    """Subtract the universal component from each concept's effect vectors,
    yielding the concept-specific residual.

    For per-target estimators (LeaveOneFamilyOut), recomputes per target.
    """
    concepts = sorted(delta_logit_per_concept.keys())
    n_min = min(len(delta_logit_per_concept[c]) for c in concepts)
    # Cast to fp32 at stack time. Inputs may be fp16/bf16 for storage savings,
    # but the universal-component arithmetic (subtraction, mean, PCA) needs
    # fp32 to avoid catastrophic cancellation and reduction overflow on
    # large-vocab models (e.g. gemma-2-2b with d_vocab=256k).
    stacked = np.stack([delta_logit_per_concept[c][:n_min] for c in concepts]).astype(np.float32, copy=False)

    residuals: dict[str, np.ndarray] = {}
    if isinstance(estimator, LeaveOneFamilyOutEstimator):
        # Per-concept universal estimation
        for c in concepts:
            universal = estimator.estimate_per_target(stacked, concepts, c)
            idx = concepts.index(c)
            residuals[c] = stacked[idx] - universal
    else:
        universal = estimator.estimate(stacked, calibration_concepts=concepts)
        for c in concepts:
            idx = concepts.index(c)
            residuals[c] = stacked[idx] - universal
    return residuals
