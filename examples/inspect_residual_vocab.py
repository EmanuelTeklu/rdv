"""Diagnostic: dump the top-k positive and negative tokens by mean magnitude
in the LOFO residual vector for a claim's target concept.

If the claim's residual is concept-specific (the negative cosine vs near/far
reflects real concept structure), the top tokens should be semantically
related to the target concept:
    - capitalized target → top positive tokens should be capitalized
    - digit target → top positive tokens should be digit-bearing
    - exact_the target → top positive tokens should be "the" or "The"

If the top tokens are random subword garbage with no concept-pattern, the
negative cosine is noise rather than concept structure — the verdict
fine_grained_valid may be a measurement artifact.

Usage:
    python examples/inspect_residual_vocab.py <claim.yaml> --top-k 30
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("claim_path", help="Claim YAML to inspect.")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--out", default=None, help="Optional: write summary to file.")
    args = p.parse_args()

    from rdv.audit.claim_schema import load_claim, claim_concept_set, default_family_assignments
    from rdv.audit.labels import get_label_fn
    from rdv.audit.taxonomy import get_default_taxonomy
    from rdv.core.effect_vectors import compute_effect_vectors, encode_acts, estimate_l0
    from rdv.core.estimators import LeaveOneFamilyOutEstimator, compute_residuals
    from rdv.audit.validate import _hub_cascade_select

    claim = load_claim(args.claim_path)
    print(f"Inspecting residual for {claim.claim_id}")
    print(f"  target_concept = {claim.target_concept}")

    # Load model + SAE
    from transformer_lens import HookedTransformer
    from sae_lens import SAE
    is_gemma = "gemma" in claim.model.lower()
    print(f"  loading model {claim.model} ({'bf16+no_processing' if is_gemma else 'fp32'})...")
    if is_gemma:
        model = HookedTransformer.from_pretrained_no_processing(
            claim.model, device="cpu", dtype=torch.bfloat16,
        )
    else:
        model = HookedTransformer.from_pretrained(claim.model, device="cpu")
    sae = SAE.from_pretrained(release=claim.sae_release, sae_id=claim.sae_id, device="cpu")
    if isinstance(sae, tuple): sae = sae[0]
    if is_gemma:
        sae = sae.to(torch.bfloat16)

    # Sample prompts (same as batch_audit)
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
    print(f"  sampled {len(prompts)} prompts")

    # Encode + select features (mirrors validate.py)
    all_acts, tokstrs = encode_acts(model, sae, claim.hook_point, prompts, claim.max_len)
    abs_acts = np.abs(all_acts)
    print(f"  L0 = {estimate_l0(all_acts):.1f}")

    all_concepts = claim_concept_set(claim)
    label_fns = {c: get_label_fn(c) for c in all_concepts}
    concept_features, _, _ = _hub_cascade_select(abs_acts, tokstrs, label_fns)
    if claim.feature_ids is not None and len(claim.feature_ids) >= 1:
        concept_features[claim.target_concept] = int(claim.feature_ids[0])
    if claim.target_concept not in concept_features:
        print(f"  ERROR: could not select target feature", file=sys.stderr)
        sys.exit(1)
    for c, f in concept_features.items():
        print(f"  {c}: feature #{f}")

    # Compute effect vectors
    delta_logit, _ = compute_effect_vectors(
        model=model, sae=sae, hook_name=claim.hook_point,
        feature_indices=concept_features, prompts=prompts, max_len=claim.max_len,
    )

    # Apply LOFO universal subtraction
    taxonomy = get_default_taxonomy()
    family = default_family_assignments(claim, taxonomy=taxonomy)
    print(f"  family assignments: {family}")
    lofo = LeaveOneFamilyOutEstimator(family_assignments=family)
    residuals = compute_residuals(delta_logit, lofo)
    target_residual = residuals[claim.target_concept]  # [n_tokens, d_vocab]
    print(f"  target residual shape: {target_residual.shape}")

    # Mean magnitude per vocab position (signed, average over tokens)
    mean_signed = target_residual.mean(axis=0)              # [d_vocab]
    mean_abs    = np.abs(target_residual).mean(axis=0)       # [d_vocab] (magnitude-only)

    # Top-k positive and negative by signed mean
    top_pos_idx = np.argsort(-mean_signed)[: args.top_k]
    top_neg_idx = np.argsort(mean_signed)[: args.top_k]
    top_mag_idx = np.argsort(-mean_abs)[: args.top_k]

    target_label_fn = get_label_fn(claim.target_concept)

    def fmt_row(token_id):
        s = model.tokenizer.decode([int(token_id)])
        mark = "✓" if target_label_fn(s) else " "
        s_disp = s.replace("\n", "⏎").replace("\t", "⇥")
        return f"  [{mark}] {int(token_id):>6d}  signed_mean={mean_signed[token_id]:+.4f}  abs_mean={mean_abs[token_id]:+.4f}  '{s_disp}'"

    lines = []
    lines.append(f"=== Residual vocab inspection: {claim.claim_id} ===")
    lines.append(f"target_concept: {claim.target_concept}  (target_label_fn = ✓/blank marker)")
    lines.append("")
    lines.append(f"Top {args.top_k} POSITIVE (residual promotes these tokens):")
    n_pos_matching = 0
    for tid in top_pos_idx:
        s = model.tokenizer.decode([int(tid)])
        if target_label_fn(s): n_pos_matching += 1
        lines.append(fmt_row(tid))
    lines.append(f"  POSITIVE concept-match rate: {n_pos_matching}/{args.top_k}")
    lines.append("")
    lines.append(f"Top {args.top_k} NEGATIVE (residual suppresses these tokens):")
    n_neg_matching = 0
    for tid in top_neg_idx:
        s = model.tokenizer.decode([int(tid)])
        if target_label_fn(s): n_neg_matching += 1
        lines.append(fmt_row(tid))
    lines.append(f"  NEGATIVE concept-match rate: {n_neg_matching}/{args.top_k}")
    lines.append("")
    lines.append(f"Top {args.top_k} BY |MAGNITUDE| (most-affected tokens overall):")
    n_mag_matching = 0
    for tid in top_mag_idx:
        s = model.tokenizer.decode([int(tid)])
        if target_label_fn(s): n_mag_matching += 1
        lines.append(fmt_row(tid))
    lines.append(f"  MAGNITUDE concept-match rate: {n_mag_matching}/{args.top_k}")

    # Random-vocab baseline: what rate would chance give?
    rng_b = np.random.default_rng(0)
    rand_ids = rng_b.choice(model.tokenizer.vocab_size, size=args.top_k, replace=False)
    n_rand_matching = sum(1 for tid in rand_ids if target_label_fn(model.tokenizer.decode([int(tid)])))
    lines.append("")
    lines.append(f"Chance baseline (random {args.top_k} tokens from {model.tokenizer.vocab_size} vocab): "
                 f"{n_rand_matching}/{args.top_k} concept-match rate")
    lines.append("")
    if n_pos_matching > n_rand_matching + 5:
        lines.append("✓ Residual top-positive tokens significantly concentrate on the target concept.")
        lines.append("  → fine_grained_valid verdict is supported by concept-specific vocab structure.")
    elif n_pos_matching > n_rand_matching:
        lines.append("? Residual top-positive tokens weakly concentrate on the target concept.")
        lines.append("  → result is suggestive but not conclusive.")
    else:
        lines.append("✗ Residual top-positive tokens do NOT concentrate on the target concept.")
        lines.append("  → fine_grained_valid verdict may be a measurement artifact (negative cosine without concept structure).")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report)
        print(f"\nWrote report to {args.out}")


if __name__ == "__main__":
    main()
