"""Effect-vector extraction: per-concept ΔLogit and ΔKL from single-feature
SAE ablations."""
from __future__ import annotations
from collections import Counter
from typing import Sequence, Any

import numpy as np
import torch


def per_token_kl(base_logits: np.ndarray, abl_logits: np.ndarray) -> np.ndarray:
    """KL(P_base || P_abl) per token. Input shapes: [seq, vocab]."""
    from scipy.special import log_softmax
    base_lsm = log_softmax(base_logits, axis=-1)
    abl_lsm = log_softmax(abl_logits, axis=-1)
    p_b = np.exp(base_lsm)
    return (p_b * (base_lsm - abl_lsm)).sum(axis=-1)


def _ablate_feature_hook(sae, fidx):
    def ablate_hook(act, hook):
        feats = sae.encode(act)
        feats[..., fidx] = 0
        return sae.decode(feats)
    return ablate_hook


def compute_effect_vectors(
    model: Any,
    sae: Any,
    hook_name: str,
    feature_indices: dict[str, int],
    prompts: Sequence[str],
    max_len: int = 48,
    verbose: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """For each (concept, feature_index) pair, compute per-token ΔLogit
    and ΔKL from ablating that feature.

    Args:
        model: transformer_lens HookedTransformer with .to_tokens, .run_with_cache, .run_with_hooks
        sae: sae_lens SAE with .encode, .decode
        hook_name: e.g. "blocks.8.hook_resid_pre"
        feature_indices: {concept_name: int_feature_index}
        prompts: list of input prompt strings
        max_len: max tokens per prompt

    Returns:
        delta_logit_per_concept: {concept: [n_tokens_total, d_vocab]}
        delta_kl_per_concept:    {concept: [n_tokens_total]}
    """
    # Baseline forward (one pass)
    baseline_logits_per_p = []
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > max_len:
            toks = toks[:, :max_len]
        with torch.no_grad():
            logits = model(toks)
        baseline_logits_per_p.append(logits.squeeze(0).float().cpu().numpy())

    delta_logit_per_concept: dict[str, np.ndarray] = {}
    delta_kl_per_concept: dict[str, np.ndarray] = {}

    for concept, fidx in feature_indices.items():
        dl_list, kl_list = [], []
        hook_fn = _ablate_feature_hook(sae, fidx)
        for p, base_logits in zip(prompts, baseline_logits_per_p):
            toks = model.to_tokens(p, prepend_bos=True)
            if toks.shape[1] > max_len:
                toks = toks[:, :max_len]
            with torch.no_grad():
                abl_logits = model.run_with_hooks(
                    toks, fwd_hooks=[(hook_name, hook_fn)]
                ).squeeze(0).float().cpu().numpy()
            dl_list.append(base_logits - abl_logits)
            kl_list.append(per_token_kl(base_logits, abl_logits))
        delta_logit_per_concept[concept] = np.concatenate(dl_list, axis=0)
        delta_kl_per_concept[concept] = np.concatenate(kl_list)
        if verbose:
            print(f"  ablated {concept} (feature #{fidx})")

    return delta_logit_per_concept, delta_kl_per_concept


def encode_acts(model: Any, sae: Any, hook_name: str, prompts: Sequence[str],
                max_len: int = 48) -> tuple[np.ndarray, list[str]]:
    """Encode prompts through model + SAE; return (acts, tokstrs).

    Used by feature-selection routines.

    Returns:
        all_acts: [n_positions_total, d_sae]
        tokstrs: list of token strings (length n_positions_total)
    """
    tokens_per_p, tokstrs_per_p, acts_per_p = [], [], []
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > max_len:
            toks = toks[:, :max_len]
        with torch.no_grad():
            _, cache = model.run_with_cache(toks, names_filter=hook_name)
            acts = sae.encode(cache[hook_name]).squeeze(0)
        toks_np = toks.squeeze(0).cpu().numpy()
        tokens_per_p.append(toks_np)
        tokstrs_per_p.append([model.tokenizer.decode([int(t)]) for t in toks_np])
        acts_per_p.append(acts.float().cpu().numpy())
    all_acts = np.concatenate(acts_per_p, axis=0)
    tokstrs = [t for tp in tokstrs_per_p for t in tp]
    return all_acts, tokstrs


def estimate_l0(all_acts: np.ndarray) -> float:
    """Mean L0 (active features per position)."""
    return float((all_acts > 0).sum(axis=1).mean())
