"""rdv.core — effect-vector extraction, universal-component estimators, residual metrics."""
from .effect_vectors import compute_effect_vectors
from .estimators import (
    UniversalComponentEstimator, MeanEstimator, TrimmedMeanEstimator,
    FirstPCEstimator, LeaveOneFamilyOutEstimator,
)
from .metrics import vec_cos_matrix, kl_correlation_matrix, bootstrap_ci, offdiag

__all__ = ["compute_effect_vectors", "UniversalComponentEstimator", "MeanEstimator",
           "TrimmedMeanEstimator", "FirstPCEstimator", "LeaveOneFamilyOutEstimator",
           "vec_cos_matrix", "kl_correlation_matrix", "bootstrap_ci", "offdiag"]
