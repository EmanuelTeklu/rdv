"""Render audit results to markdown + JSON + reproduce.sh."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np


def _hash_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _git_commit_hash(repo_dir: str | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir, stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out
    except Exception:
        return "unknown"


def write_report(result, out_dir: str | Path, claim_path: str | Path | None = None,
                 verbose: bool = True):
    """Write report.md, result.json, reproduce.sh to out_dir.

    result: ValidationResult from validate_claim
    out_dir: where to write
    claim_path: optional, for reproduce.sh
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON output
    result_dict = asdict(result)
    # ndarray → list for any nested arrays
    def fix(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [fix(x) for x in o]
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.integer): return int(o)
        return o
    result_dict = fix(result_dict)
    json_path = out_dir / "result.json"
    json_path.write_text(json.dumps(result_dict, indent=2, default=str))

    # Markdown report
    md_lines = [
        f"# rdv validation report: {result.claim_id}",
        "",
        f"**Paper**: {result.paper}",
        f"**Claim**: {result.claim_text}",
        f"**Claim granularity**: {result.claim_granularity}",
        f"**Replication class**: {result.replication_class}",
        "",
        f"## Verdict: `{result.verdict}`",
        "",
        f"{result.verdict_details.get('reasoning', '')}",
        "",
        f"**Recommendation**: {result.verdict_details.get('recommendation', '')}",
        "",
        "## Configuration",
        "",
        f"- Model: `{result.model_name}`",
        f"- SAE: `{result.sae_release}` / `{result.sae_id}`",
        f"- Hook point: `{result.hook_point}`",
        f"- Target feature: #{result.target_feature_idx}",
        f"- L0 estimate: {result.sae_l0_estimate:.1f} ({'sparse' if result.sae_is_sparse else 'NOT SPARSE — out of scope'})",
        f"- Sample: {result.n_prompts} prompts × ≤{result.max_len} tokens, seed={result.seed}",
        f"- Target concept: `{result.target_concept}`",
        f"- Near controls: {result.near_controls}",
        f"- Far  controls: {result.far_controls}",
        f"- Selected features: {result.concept_features}",
        "",
        "## Raw cross-concept measurements",
        "",
        f"| Comparison | Mean vec cos |",
        f"|---|---|",
        f"| target × near controls (raw) | {result.raw_target_near_cos:+.4f} |",
        f"| target × far  controls (raw) | {result.raw_target_far_cos:+.4f} |",
        "",
        "Individual raw cosines:",
        "",
        "Near:",
    ]
    for nc, v in result.raw_target_near_cos_individual.items():
        md_lines.append(f"- `{nc}`: {v:+.4f}")
    md_lines.append("")
    md_lines.append("Far:")
    for fc, v in result.raw_target_far_cos_individual.items():
        md_lines.append(f"- `{fc}`: {v:+.4f}")
    md_lines.append("")
    md_lines += [
        "## Universal-component-subtracted residual measurements",
        "",
        "Multiple estimators are reported. The verdict is stable only if all "
        "estimators agree (max-min spread ≤ 0.15). If they disagree, the "
        "tool returns `UNSTABLE_INSUFFICIENT_EVIDENCE` rather than forcing a result.",
        "",
        f"| Estimator | target × near | target × far |",
        f"|---|---|---|",
    ]
    for est in sorted(result.residual_target_near_cos_by_estimator.keys()):
        n = result.residual_target_near_cos_by_estimator[est]
        f = result.residual_target_far_cos_by_estimator.get(est, float("nan"))
        md_lines.append(f"| `{est}` | {n:+.4f} | {f:+.4f} |")
    md_lines.append("")
    if result.bootstrap_ci_residual_near:
        lo, hi = result.bootstrap_ci_residual_near
        md_lines.append(f"**Bootstrap CI on residual near cos** (200 resamples): [{lo:+.3f}, {hi:+.3f}]")
    if result.bootstrap_ci_residual_far:
        lo, hi = result.bootstrap_ci_residual_far
        md_lines.append(f"**Bootstrap CI on residual far  cos** (200 resamples): [{lo:+.3f}, {hi:+.3f}]")
    md_lines.append("")
    md_lines += [
        "## Reproducibility",
        "",
        f"- rdv version: `{result.rdv_version}`",
        f"- git commit: `{_git_commit_hash()}`",
        f"- elapsed: {result.elapsed_s:.0f}s",
        "",
        f"See `reproduce.sh` in this directory for the exact command to reproduce.",
        "",
    ]
    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(md_lines))

    # reproduce.sh
    if claim_path is not None:
        repro_lines = [
            "#!/usr/bin/env bash",
            "# Reproduce this audit result. Requires the rdv tool installed.",
            f"# Original report: {result.claim_id}",
            f"# rdv version: {result.rdv_version}",
            f"# git commit:   {_git_commit_hash()}",
            f"# Generated:    {result.elapsed_s:.0f}s elapsed",
            "set -e",
            f"rdv validate {claim_path} --out {out_dir} --seed {result.seed} --n-prompts {result.n_prompts}",
        ]
        repro_path = out_dir / "reproduce.sh"
        repro_path.write_text("\n".join(repro_lines) + "\n")
        os.chmod(repro_path, 0o755)

    if verbose:
        print(f"\nReport written to {out_dir}/")
        print(f"  - report.md       human-readable summary")
        print(f"  - result.json     machine-readable result")
        if claim_path is not None:
            print(f"  - reproduce.sh    one-line reproduction script")
    return out_dir
