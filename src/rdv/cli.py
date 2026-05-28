"""rdv command-line interface.

Usage:
    rdv validate <claim.yaml> --out <report_dir> [--seed N] [--n-prompts N]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="rdv",
        description=(
            "Reproducible Discriminant-Validity harness for SAE attribution claims. "
            "Given a published attribution claim in YAML, runs the cross-concept "
            "residual control with multi-estimator stability checks, bootstrap CIs, "
            "and 5-category verdict classification."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a claim from YAML.")
    p_val.add_argument("claim_path", help="Path to claim YAML file.")
    p_val.add_argument("--out", required=True, help="Output directory for report bundle.")
    p_val.add_argument("--seed", type=int, default=None,
                       help="Override claim's seed.")
    p_val.add_argument("--n-prompts", type=int, default=None,
                       help="Override claim's n_prompts.")
    p_val.add_argument("--device", default="cpu",
                       help="torch device (default cpu).")
    p_val.add_argument("--quiet", action="store_true")

    args = parser.parse_args()

    if args.cmd == "validate":
        from .audit.claim_schema import load_claim
        from .audit.validate import validate_claim
        from .report.render import write_report

        claim_path = Path(args.claim_path)
        if not claim_path.exists():
            print(f"Error: claim file not found: {claim_path}", file=sys.stderr)
            return 2
        claim = load_claim(claim_path)
        if args.seed is not None:
            claim.seed = args.seed
        if args.n_prompts is not None:
            claim.n_prompts = args.n_prompts

        result = validate_claim(claim, verbose=not args.quiet)
        write_report(result, args.out, claim_path=claim_path, verbose=not args.quiet)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
