"""Analyze the calibration batch_audit output and report pass/fail vs the
configured fine_grained_valid threshold (default ≥6/N cross-family claims).

Usage:
    python examples/analyze_calibration.py reports/calibration_v1/

Outputs:
  - prints summary table to stdout
  - writes reports/calibration_v1/calibration_summary.md with diagnostic
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


VERDICT_FINE = "fine_grained_valid"
VERDICT_FAMILY = "family_level_only"
VERDICT_BEHAV = "behavioral_only"
VERDICT_RESID_FAIL = "residual_specificity_fail"
VERDICT_UNSTABLE = "unstable_insufficient_evidence"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("calibration_dir", help="Directory containing audit_table.json + per-claim dirs.")
    p.add_argument("--success-threshold", type=int, default=6,
                   help="Minimum #PASS for fine_grained_valid to consider RDV calibrated. Default 6.")
    args = p.parse_args()

    cdir = Path(args.calibration_dir)
    table_path = cdir / "audit_table.json"
    if not table_path.exists():
        print(f"FAIL: audit_table.json not found at {table_path}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(table_path.read_text())

    cross_family = []
    within_family = []
    for r in data:
        cid = r.get("claim_id", "")
        if cid.endswith("_within_v1") or "within" in cid:
            within_family.append(r)
        else:
            cross_family.append(r)

    print("=" * 80)
    print("RDV CALIBRATION POSITIVES — PHASE 1 RESULTS")
    print("=" * 80)
    print()
    print(f"  Success threshold: ≥{args.success_threshold}/{len(cross_family)} cross-family claims must PASS fine_grained_valid")
    print()

    def fmt_v(x):
        if x is None: return "  n/a"
        try: return f"{float(x):+.3f}"
        except Exception: return "  n/a"

    def render_table(rows, label):
        print(f"  {label} ({len(rows)} claims):")
        print(f"  {'claim_id':<42s} {'verdict':<32s} {'can_near':>8s} {'can_far':>8s} {'raw_near':>9s}")
        for r in rows:
            print(f"  {r['claim_id']:<42s} {r['verdict']:<32s} {fmt_v(r.get('canonical_residual_near')):>8s} "
                  f"{fmt_v(r.get('canonical_residual_far')):>8s} {fmt_v(r.get('raw_target_near_cos')):>9s}")
        print()

    render_table(cross_family, "CROSS-FAMILY (expected PASS fine_grained_valid)")
    render_table(within_family, "WITHIN-FAMILY (diagnostic-hard)")

    # Count PASS verdicts
    n_cross_pass = sum(1 for r in cross_family if r.get("verdict") == VERDICT_FINE)
    n_cross_family_only = sum(1 for r in cross_family if r.get("verdict") == VERDICT_FAMILY)
    n_cross_unstable = sum(1 for r in cross_family if r.get("verdict") == VERDICT_UNSTABLE)
    n_within_pass = sum(1 for r in within_family if r.get("verdict") == VERDICT_FINE)

    print("=" * 80)
    print(f"  CROSS-FAMILY PASS count:        {n_cross_pass} / {len(cross_family)}")
    print(f"    family_level_only:          {n_cross_family_only}")
    print(f"    unstable:                   {n_cross_unstable}")
    print(f"  WITHIN-FAMILY PASS count:       {n_within_pass} / {len(within_family)}")
    print(f"  Success threshold:              ≥{args.success_threshold}")
    print()

    if n_cross_pass >= args.success_threshold:
        print(f"  ✓ RDV CALIBRATION PASSED: {n_cross_pass} ≥ {args.success_threshold}")
        print(f"    The 0.5 residual threshold permits fine_grained_valid when target and")
        print(f"    near-controls are genuinely disjoint at the token level. The 0/13 literature")
        print(f"    audit headline is NOT an artifact of an over-strict threshold.")
        calibration_passed = True
    else:
        print(f"  ✗ RDV CALIBRATION FAILED: {n_cross_pass} < {args.success_threshold}")
        print(f"    Even for token-level-disjoint near-controls, RDV refuses to fine_grained_valid.")
        print(f"    The 0/13 literature audit headline may be a threshold artifact. Possible fixes:")
        print(f"      - Loosen RESIDUAL_NEAR_PASS_THRESHOLD from 0.5 to e.g. 0.65")
        print(f"      - Change to target-logit-based residual metric (Phase 3)")
        print(f"      - Investigate whether SAE features simply do not separate at this layer/L0")
        calibration_passed = False
    print("=" * 80)

    # Write summary md
    summary_lines = [
        "# RDV Calibration Positives — Results",
        "",
        f"**Threshold**: ≥{args.success_threshold}/{len(cross_family)} cross-family claims must PASS `fine_grained_valid`.",
        "",
        f"**Cross-family PASS**: {n_cross_pass} / {len(cross_family)}  ",
        f"**Within-family PASS**: {n_within_pass} / {len(within_family)}  ",
        f"**Calibration**: {'**PASSED** ✓' if calibration_passed else '**FAILED** ✗'}",
        "",
        "## Cross-family (expected PASS — target and near-controls token-level disjoint)",
        "",
        "| claim_id | target | near_controls | verdict | can_near | can_far | raw_near |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in cross_family:
        nc = ", ".join(r.get("near_controls", [])) if r.get("near_controls") else "(see yaml)"
        summary_lines.append(
            f"| `{r['claim_id']}` | `{r.get('target_concept', '?')}` | {nc} | "
            f"`{r.get('verdict', '?')}` | {fmt_v(r.get('canonical_residual_near'))} | "
            f"{fmt_v(r.get('canonical_residual_far'))} | {fmt_v(r.get('raw_target_near_cos'))} |"
        )
    summary_lines += [
        "",
        "## Within-family (diagnostic-hard — LOFO removes family universal)",
        "",
        "| claim_id | target | near_controls | verdict | can_near | can_far | raw_near |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in within_family:
        nc = ", ".join(r.get("near_controls", [])) if r.get("near_controls") else "(see yaml)"
        summary_lines.append(
            f"| `{r['claim_id']}` | `{r.get('target_concept', '?')}` | {nc} | "
            f"`{r.get('verdict', '?')}` | {fmt_v(r.get('canonical_residual_near'))} | "
            f"{fmt_v(r.get('canonical_residual_far'))} | {fmt_v(r.get('raw_target_near_cos'))} |"
        )
    summary_lines += [
        "",
        "## Interpretation",
        "",
    ]
    if calibration_passed:
        summary_lines += [
            f"RDV PASSED calibration: with token-level-disjoint near-controls, "
            f"{n_cross_pass}/{len(cross_family)} of the easy positive controls receive "
            f"`fine_grained_valid` verdict. The 0.5 residual-cosine threshold is "
            f"empirically calibrated — it permits PASS when discrimination should be "
            f"undeniable. The 0/13 literature audit result therefore reflects a real "
            f"property of the audited claims, not a tool artifact.",
            "",
            "Within-family results are diagnostic-only: LOFO is designed to test "
            "*cross-family* discrimination. Within-family separation (e.g., `exact_the` "
            "vs `exact_of` after the lex_func family universal is removed) is intentionally "
            "harder and probes a different question.",
        ]
    else:
        summary_lines += [
            f"RDV FAILED calibration: only {n_cross_pass}/{len(cross_family)} cross-family "
            f"positive controls pass `fine_grained_valid` despite token-level-disjoint "
            f"near-controls. This suggests the 0.5 residual-cosine threshold may be too "
            f"strict — the 0/13 literature audit result could be an artifact of the validator, "
            f"not a real property of the audited claims.",
            "",
            "Recommended next steps:",
            "1. Inspect residual cosine distributions — is there mass between 0.5 and the actual results?",
            "2. Consider a target-logit residual metric (Phase 3) — vector cosine may not be the right test.",
            "3. Try alternative near-control sets (Phase 4) — is failure consistent across control choices?",
            "4. Tighten or relax the canonical estimator (LOFO) — does trimmed_mean give a different verdict?",
        ]

    (cdir / "calibration_summary.md").write_text("\n".join(summary_lines))
    print(f"\nWrote {cdir}/calibration_summary.md")

    return 0 if calibration_passed else 2


if __name__ == "__main__":
    sys.exit(main())
