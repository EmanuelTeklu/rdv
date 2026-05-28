"""Batch audit: run rdv on multiple claim YAMLs, sharing model+SAE within each
(model, sae_release, sae_id) group to avoid reload overhead.

Usage:
    python examples/batch_audit.py --out reports/audit_v1/ \\
        examples/claims/*.yaml

Produces:
  - reports/audit_v1/<claim_id>/report.md, result.json, reproduce.sh  for each
  - reports/audit_v1/audit_table.md                                  aggregated
  - reports/audit_v1/audit_table.json                                machine-readable
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(prog="rdv-batch-audit")
    parser.add_argument("claim_paths", nargs="+", help="Claim YAML files.")
    parser.add_argument("--out", required=True, help="Output directory for audit bundle.")
    parser.add_argument("--n-prompts", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-behavioral", action="store_true",
                        help="Skip behavioral steering test (faster, explanatory only).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                        help="Compute device. cpu=safe+slow, mps=Apple Silicon GPU (5-15x faster, "
                             "some op fallbacks possible), cuda=NVIDIA.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from rdv.audit.claim_schema import load_claim
    from rdv.audit.validate import validate_claim
    from rdv.report.render import write_report

    # Load all claims, group by (model, sae_release, sae_id)
    claims = []
    for p in args.claim_paths:
        c = load_claim(p)
        if args.n_prompts is not None: c.n_prompts = args.n_prompts
        if args.seed is not None: c.seed = args.seed
        claims.append((Path(p), c))

    groups: dict[tuple[str, str, str], list[tuple[Path, Any]]] = defaultdict(list)
    for path, claim in claims:
        key = (claim.model, claim.sae_release, claim.sae_id)
        groups[key].append((path, claim))

    print(f"Loaded {len(claims)} claims in {len(groups)} model+SAE groups.")
    for key, members in groups.items():
        print(f"  {key}: {[c.claim_id for _, c in members]}")

    all_results = []
    for (model_name, sae_release, sae_id), members in groups.items():
        if not args.quiet:
            print(f"\n{'='*70}")
            print(f"  Loading model={model_name}, SAE={sae_release}/{sae_id}")
            print(f"{'='*70}")

        # Load model + SAE once for this group.
        # For Gemma-family models, use bfloat16 + low_cpu_mem_usage to fit in
        # consumer-grade CPU memory; the residual cosines we measure are
        # stable to 3 decimal places, which bf16 supports comfortably.
        from transformer_lens import HookedTransformer
        from sae_lens import SAE
        import torch as _torch
        device = args.device
        if "gemma" in model_name.lower():
            if not args.quiet:
                print(f"  (gemma family detected — loading bf16 + no_processing on device={device})")
            # from_pretrained_no_processing skips the weight-transformation
            # steps (center_writing_weights, fold_ln, etc.) that double memory
            # transiently. Required for bf16 loading per TL warning.
            model = HookedTransformer.from_pretrained_no_processing(
                model_name, device=device, dtype=_torch.bfloat16,
            )
        else:
            model = HookedTransformer.from_pretrained(model_name, device=device)
        sae = SAE.from_pretrained(release=sae_release, sae_id=sae_id, device=device)
        if isinstance(sae, tuple): sae = sae[0]
        if "gemma" in model_name.lower():
            sae = sae.to(_torch.bfloat16)
        # Ensure SAE is on the same device as the model for inference hooks
        if device != "cpu":
            sae = sae.to(device)

        # Sample prompts ONCE for this group too (per-claim seed will re-sample
        # if different across claims in group; for batch we use the first claim's seed)
        from datasets import load_dataset
        first_claim = members[0][1]
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
        pool = []
        for ex in ds:
            if len(ex["text"].strip()) < 80: continue
            pool.append(ex["text"].strip()[:400])
            if len(pool) >= max(500, first_claim.n_prompts * 3): break
        rng = np.random.default_rng(first_claim.seed)
        idx = rng.choice(len(pool), size=min(first_claim.n_prompts, len(pool)), replace=False)
        prompts = [pool[i] for i in sorted(idx)]

        # Run each claim in the group
        for claim_path, claim in members:
            t0 = time.time()
            if not args.quiet:
                print(f"\n  >>> {claim.claim_id} <<<")
            try:
                result = validate_claim(claim, model=model, sae=sae, prompts=prompts,
                                         verbose=not args.quiet,
                                         behavioral=not args.no_behavioral)
                claim_out = out_dir / claim.claim_id
                write_report(result, claim_out, claim_path=claim_path, verbose=not args.quiet)
                b_info = result.verdict_details.get("behavioral_info") or {}
                all_results.append({
                    "claim_id": result.claim_id,
                    "paper": result.paper,
                    "claim_text": result.claim_text,
                    "claim_granularity": result.claim_granularity,
                    "replication_class": result.replication_class,
                    "model": result.model_name,
                    "sae": f"{result.sae_release}/{result.sae_id}",
                    "target_concept": result.target_concept,
                    "near_controls": list(result.near_controls),
                    "far_controls": list(result.far_controls),
                    "verdict": result.verdict,
                    "canonical_residual_near": result.verdict_details.get("canonical_residual_near"),
                    "canonical_residual_far": result.verdict_details.get("canonical_residual_far"),
                    "raw_target_near_cos": result.raw_target_near_cos,
                    "raw_target_far_cos": result.raw_target_far_cos,
                    "estimator_stability_spread_near": result.verdict_details.get("estimator_stability_spread_near"),
                    "estimator_stability_spread_far": result.verdict_details.get("estimator_stability_spread_far"),
                    "behavioral_delta": b_info.get("behavioral_delta"),
                    "behavioral_delta_null": b_info.get("behavioral_delta_null_random"),
                    "behavioral_delta_minus_null": b_info.get("behavioral_delta_minus_null"),
                    "behavioral_evidence": result.verdict_details.get("behavioral_evidence"),
                    "elapsed_s": result.elapsed_s,
                    "report_dir": str(claim_out),
                })
                if not args.quiet:
                    print(f"  >>> verdict: {result.verdict}  (elapsed {time.time()-t0:.0f}s)")
            except Exception as e:
                if not args.quiet:
                    print(f"  >>> FAILED: {type(e).__name__}: {e}")
                all_results.append({
                    "claim_id": claim.claim_id, "paper": claim.paper,
                    "claim_text": claim.claim_text, "verdict": "ERROR",
                    "error": f"{type(e).__name__}: {e}",
                })

    # Aggregate audit table
    print("\n" + "=" * 70)
    print("AUDIT TABLE")
    print("=" * 70)
    print(f"  {'claim_id':<40s}  {'verdict':<35s}  {'near':>7s}  {'far':>7s}")
    for r in all_results:
        n = r.get("canonical_residual_near")
        f = r.get("canonical_residual_far")
        n_s = f"{n:+.3f}" if n is not None else "  n/a"
        f_s = f"{f:+.3f}" if f is not None else "  n/a"
        print(f"  {r['claim_id']:<40s}  {r['verdict']:<35s}  {n_s:>7s}  {f_s:>7s}")

    # Write JSON + markdown
    (out_dir / "audit_table.json").write_text(json.dumps(all_results, indent=2, default=str))
    md_lines = [
        "# rdv literature audit",
        "",
        f"Audit run: {len(all_results)} claims, {len(groups)} model+SAE groups.",
        "Verdict semantics in `src/rdv/audit/verdict.py`.",
        "",
        "Columns: LOFO near/far = canonical leave-one-family-out residual cosines.",
        "Behavioral Δ = log-prob change on concept-target tokens under feature steering",
        "(positive = feature steers toward concept). Behavioral Δ - null = feature delta minus",
        "random-direction null baseline at matched magnitude; >0.5 = behaviorally significant.",
        "",
        "| claim_id | paper | model | verdict | LOFO near | LOFO far | Behav Δ | Behav Δ−null | Behav sig |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in all_results:
        n = r.get("canonical_residual_near")
        f = r.get("canonical_residual_far")
        bd = r.get("behavioral_delta")
        bd_null = r.get("behavioral_delta_minus_null")
        b_sig = r.get("behavioral_evidence")
        n_s = f"{n:+.3f}" if n is not None else "n/a"
        f_s = f"{f:+.3f}" if f is not None else "n/a"
        bd_s = f"{bd:+.2f}" if bd is not None else "n/a"
        bd_null_s = f"{bd_null:+.2f}" if bd_null is not None else "n/a"
        b_sig_s = ("YES" if b_sig else "no") if b_sig is not None else "n/a"
        md_lines.append(
            f"| `{r['claim_id']}` | {r.get('paper', '').split('(')[0].strip()} | "
            f"{r.get('model', '')} | `{r['verdict']}` | "
            f"{n_s} | {f_s} | {bd_s} | {bd_null_s} | {b_sig_s} |"
        )
    (out_dir / "audit_table.md").write_text("\n".join(md_lines))
    print(f"\nWrote {out_dir}/audit_table.md  and  audit_table.json")


if __name__ == "__main__":
    main()
