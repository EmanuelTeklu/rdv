"""rdv — Reproducible Discriminant-Validity harness for SAE attribution claims.

Construct validity for mechanistic interpretability, by direct analogue to
Cronbach-Meehl (1955) and Campbell-Fiske (1959).

The headline entry point is `validate_attribution`, which takes a published
attribution claim and returns a 5-category verdict (fine-grained valid /
family-level only / behavioral-only / residual specificity fail / unstable),
along with bootstrap confidence intervals, multi-estimator stability checks,
and a reproducibility bundle.

Quick start:

    from rdv import validate_claim
    result = validate_claim("examples/claims/marks_sfc_subject_verb.yaml")
    print(result.verdict)

Or from the CLI:

    rdv validate examples/claims/marks_sfc_subject_verb.yaml \\
        --out reports/marks_sv/

See `README.md` for the falsification checklist this tool publishes against
its own claims, and `CHARTER.md` for the audit charter.
"""
from .core.effect_vectors import compute_effect_vectors
from .core.estimators import (
    UniversalComponentEstimator,
    MeanEstimator, TrimmedMeanEstimator, FirstPCEstimator,
    LeaveOneFamilyOutEstimator,
)
from .core.metrics import vec_cos_matrix, kl_correlation_matrix, bootstrap_ci
from .audit.claim_schema import Claim, load_claim
from .audit.verdict import Verdict, classify_claim
from .audit.validate import validate_claim, validate_attribution, ValidationResult

__all__ = [
    "validate_claim", "validate_attribution", "ValidationResult",
    "Claim", "load_claim", "Verdict", "classify_claim",
    "UniversalComponentEstimator", "MeanEstimator", "TrimmedMeanEstimator",
    "FirstPCEstimator", "LeaveOneFamilyOutEstimator",
    "compute_effect_vectors", "vec_cos_matrix", "kl_correlation_matrix",
    "bootstrap_ci",
]
__version__ = "0.1.0"
