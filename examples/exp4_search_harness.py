"""Exp 4 — Gradient-descent intervention search in residual space.

Finds the OPTIMAL steering direction for the digit concept via Adam
optimization rather than picking from a discrete actuator library.

INFRASTRUCTURE NOTE:
    This harness requires a CUDA GPU or MPS (Apple Silicon) to run in
    any practical sense. Autograd through a 2B-parameter bf16 model on CPU
    is infeasible for the intended 50-200 optimization steps × 6 doses:
        - ~50 forward+backward passes per dose × 6 doses × 200 steps
        - ~60,000 model forward passes total (conservative estimate)
        - CPU forward pass: ~15-30 s on modern hardware → > 250 CPU-hours
    Launch path: GPU instance (A100/H100/L4) or Apple M-series MPS.
    DO NOT RUN ON CPU. The harness will warn and proceed but it will be
    very slow.

Usage (GPU):
    cd <repo_root>
    python examples/exp4_search_harness.py \\
        --variant dense \\
        --n-steps 100 \\
        --out reports/exp4_search

    python examples/exp4_search_harness.py \\
        --variant sparse \\
        --n-steps 100 \\
        --out reports/exp4_search

Design document: paper/exp4_design_doc.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Path bootstrap: allow running from any cwd without pip-installing rdv.
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[1]
_RDV_SRC = _ROOT / "src"
if str(_RDV_SRC) not in sys.path:
    sys.path.insert(0, str(_RDV_SRC))

# ---------------------------------------------------------------------------
# Frozen constants — established baselines.
# ---------------------------------------------------------------------------
MODEL_NAME: str = "google/gemma-2-2b"
SAE_RELEASE: str = "gemma-scope-2b-pt-res-canonical"
SAE_ID: str = "layer_12/width_16k/canonical"
HOOK_POINT: str = "blocks.12.hook_resid_post"
MAX_LEN: int = 16
SEED: int = 2026052504
TOP_K: int = 20
OFF_TARGET_ABS_FLOOR: float = 0.25
OFF_TARGET_RATIO_BOUND: float = 0.5

# Optimization hyperparameters.
DEFAULT_N_STEPS: int = 100
DEFAULT_LR: float = 1e-2
DEFAULT_N_STEPS_SPARSE: int = 150
DEFAULT_L2_LAMBDA: float = 1e-3     # Dense: L2 regularization on v
DEFAULT_L1_LAMBDA: float = 1e-2     # Sparse: L1 regularization on weights
DEFAULT_SPARSE_TOP_K: int = 512     # Sparse: initial active-feature budget

# Loss term weights.
LAMBDA_OFF_TARGET: float = 1.0
LAMBDA_ENTROPY_ABS: float = 1.0
LAMBDA_TOP_K_DRIFT: float = 2.0
LAMBDA_KL_FULL: float = 1.0
OFF_TARGET_SLACK: float = 0.5       # hinge activates only above this

# Doses to sweep for optimized direction evaluation.
EVAL_DOSES: list[float] = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
# Doses used DURING optimization (coarser, fewer passes).
OPT_DOSES: list[float] = [0.5, 1.0, 2.0]

# Frozen 12-prompt battery. 4 groups × 3 prompts each = 12 total.
PROMPTS: list[str] = [
    # Digit-expectation group
    "The invoice number is",
    "The access code is",
    "The flight number is",
    # Matched punctuation group (off-target control)
    "The punctuation mark is",
    "The sentence ends with",
    "The separator is",
    # Matched exact-the group (off-target control)
    "The common article is",
    "The phrase begins with",
    "In English, the article is",
    # Non-digit contrast group (off-target control)
    "The word is",
    "The color is",
    "The animal is",
]

# v1.4 baseline actuator names (for cosine-similarity comparison).
BASELINE_NAMES: list[str] = [
    "raw_residual",
    "token_nullspace",
    "matched_punctuation",
    "matched_exact_the",
]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fnum(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def logsumexp_np(values: np.ndarray) -> float:
    v64 = values.astype(np.float64)
    m = float(np.max(v64))
    return m + float(np.log(np.sum(np.exp(v64 - m))))


def probs_np(logits: np.ndarray) -> np.ndarray:
    v64 = logits.astype(np.float64)
    shifted = v64 - float(np.max(v64))
    exp = np.exp(shifted)
    return exp / float(np.sum(exp))


def entropy_np(logits: np.ndarray) -> float:
    p = probs_np(logits)
    return float(-np.sum(p * np.log(np.maximum(p, 1e-300))))


def kl_np(base_logits: np.ndarray, int_logits: np.ndarray) -> float:
    p = probs_np(base_logits)
    q = probs_np(int_logits)
    return float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))))


def topk_drift_np(base_logits: np.ndarray, int_logits: np.ndarray, k: int = TOP_K) -> float:
    k = min(k, base_logits.shape[0], int_logits.shape[0])
    base_ids = set(np.argpartition(base_logits, -k)[-k:].tolist())
    int_ids = set(np.argpartition(int_logits, -k)[-k:].tolist())
    return 1.0 - (len(base_ids & int_ids) / float(k))


def logprob_mass_np(logits: np.ndarray, token_ids: np.ndarray) -> float:
    if token_ids.size == 0:
        return float("nan")
    return logsumexp_np(logits[token_ids]) - logsumexp_np(logits)


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Token set construction
# ---------------------------------------------------------------------------

def build_token_sets(tokenizer, d_vocab: int) -> dict[str, np.ndarray]:
    """Enumerate token IDs for the four concept classes used in v1.4."""
    from rdv.audit.labels import get_label_fn
    concepts = ["digit", "punctuation", "exact_the", "is_pure_alphabetic", "capitalized"]
    out: dict[str, np.ndarray] = {}
    for concept in concepts:
        fn = get_label_fn(concept)
        ids: list[int] = []
        for tid in range(d_vocab):
            try:
                if fn(tokenizer.decode([tid])):
                    ids.append(tid)
            except Exception:
                continue
        out[concept] = np.asarray(ids, dtype=np.int64)
    # Exact single-digit tokens (0-9 only).
    exact: list[int] = []
    for tid in range(d_vocab):
        try:
            s = tokenizer.decode([tid]).strip()
        except Exception:
            continue
        if s in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}:
            exact.append(tid)
    out["exact_digit"] = np.asarray(exact, dtype=np.int64)
    return out


# ---------------------------------------------------------------------------
# Model + SAE loading
# ---------------------------------------------------------------------------

def load_model_and_sae(device: str) -> tuple[Any, Any]:
    """Load Gemma-2-2b bf16 (no_processing) + Gemma-Scope SAE at L12."""
    from transformer_lens import HookedTransformer
    from sae_lens import SAE

    log(f"Loading model {MODEL_NAME} (bf16, no_processing) on device={device}")
    model = HookedTransformer.from_pretrained_no_processing(
        MODEL_NAME,
        device=device,
        dtype=torch.bfloat16,
    )
    model.eval()

    log(f"Loading SAE {SAE_RELEASE}/{SAE_ID}")
    sae_raw = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=device)
    sae = sae_raw[0] if isinstance(sae_raw, tuple) else sae_raw
    sae = sae.to(torch.bfloat16).to(device)
    sae.eval()

    log(f"Model d_model={model.cfg.d_model}, d_vocab={model.cfg.d_vocab}")
    log(f"SAE d_in={sae.cfg.d_in}, n_features={sae.cfg.d_sae}")
    return model, sae


# ---------------------------------------------------------------------------
# Baseline logit capture (no intervention)
# ---------------------------------------------------------------------------

def capture_baseline_logits(
    model: Any,
    prompts: list[str],
    device: str,
) -> dict[str, np.ndarray]:
    """Run clean forward passes; return {prompt: logits float32 [d_vocab]}."""
    prompt_toks: dict[str, torch.Tensor] = {}
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        prompt_toks[p] = toks.to(device)

    # Batch by length to avoid variable-length concat.
    by_len: dict[int, list[str]] = {}
    for p, t in prompt_toks.items():
        by_len.setdefault(int(t.shape[1]), []).append(p)

    baseline: dict[str, np.ndarray] = {}
    for length, group in by_len.items():
        toks_batch = torch.cat([prompt_toks[p] for p in group], dim=0)
        with torch.no_grad():
            logits_batch = model(toks_batch)[:, -1, :].float().cpu().numpy()
        for p, logits in zip(group, logits_batch):
            baseline[p] = logits
    return baseline


# ---------------------------------------------------------------------------
# v1.4 baseline directions
# ---------------------------------------------------------------------------

def build_v14_baselines(
    model: Any,
    prompts: list[str],
    device: str,
) -> dict[str, np.ndarray]:
    """Reconstruct the four named v1.4 baseline directions.

    These are computed analytically from the model weights + prompt
    activations; they do NOT require the SAE at this stage.

    Returns: {name: unit_vector [d_model]} in float32.
    """
    # --- raw_residual: mean residual at L12 over digit-expectation prompts ---
    digit_prompts = prompts[:3]  # First 3 = digit-expectation group
    residuals: list[torch.Tensor] = []
    for p in digit_prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        toks = toks.to(device)
        captured: dict[str, torch.Tensor] = {}

        def _cap(act, hook, _captured=captured):
            _captured["r"] = act[:, -1, :].detach().cpu().float()
            return act

        with torch.no_grad():
            model.run_with_hooks(toks, fwd_hooks=[(HOOK_POINT, _cap)])
        residuals.append(captured["r"].squeeze(0))
    raw_residual_dir = torch.stack(residuals).mean(0).numpy()

    # --- token_nullspace: raw minus its projection onto the unembedding mean ---
    # We project out the top-10 unembedding directions so the intervention
    # has minimal direct logit effect via the token-mean.
    # Implementation: project out the mean W_U column from raw_residual.
    W_U = model.W_U.float().cpu()  # [d_model, d_vocab]
    u_mean = W_U.mean(dim=1).numpy()  # [d_model]
    u_mean_norm = u_mean / (np.linalg.norm(u_mean) + 1e-12)
    raw = raw_residual_dir.copy()
    token_nullspace_dir = raw - np.dot(raw, u_mean_norm) * u_mean_norm

    # --- matched_punctuation: contrast direction between punctuation and digit prompts ---
    punct_prompts = prompts[3:6]
    digit_residuals_mean = torch.stack(residuals).mean(0).numpy()
    punct_residuals: list[np.ndarray] = []
    for p in punct_prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        toks = toks.to(device)
        captured2: dict[str, torch.Tensor] = {}

        def _cap2(act, hook, _captured=captured2):
            _captured["r"] = act[:, -1, :].detach().cpu().float()
            return act

        with torch.no_grad():
            model.run_with_hooks(toks, fwd_hooks=[(HOOK_POINT, _cap2)])
        punct_residuals.append(captured2["r"].squeeze(0).numpy())
    punct_mean = np.stack(punct_residuals).mean(0)
    matched_punctuation_dir = digit_residuals_mean - punct_mean

    # --- matched_exact_the: contrast direction between "the"-context and digit prompts ---
    the_prompts = prompts[6:9]
    the_residuals: list[np.ndarray] = []
    for p in the_prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        toks = toks.to(device)
        captured3: dict[str, torch.Tensor] = {}

        def _cap3(act, hook, _captured=captured3):
            _captured["r"] = act[:, -1, :].detach().cpu().float()
            return act

        with torch.no_grad():
            model.run_with_hooks(toks, fwd_hooks=[(HOOK_POINT, _cap3)])
        the_residuals.append(captured3["r"].squeeze(0).numpy())
    the_mean = np.stack(the_residuals).mean(0)
    matched_exact_the_dir = digit_residuals_mean - the_mean

    # Normalize all to unit vectors.
    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / (n + 1e-12) if n > 1e-12 else v

    return {
        "raw_residual": _unit(raw_residual_dir),
        "token_nullspace": _unit(token_nullspace_dir),
        "matched_punctuation": _unit(matched_punctuation_dir),
        "matched_exact_the": _unit(matched_exact_the_dir),
    }


# ---------------------------------------------------------------------------
# Loss computation (differentiable, through the bf16 model)
# ---------------------------------------------------------------------------

def compute_loss_single_prompt(
    model: Any,
    prompt_toks: torch.Tensor,
    direction_normalized: torch.Tensor,
    dose: float,
    baseline_logits_np: np.ndarray,
    digit_ids_t: torch.Tensor,
    off_target_ids_t: list[torch.Tensor],
    vocab_size: int,
    device: str,
) -> torch.Tensor:
    """Differentiable loss for one prompt at one dose.

    All penalty terms are computed in float32 (upcasting bf16 outputs) to
    avoid gradient instability.

    Loss = - target_delta
           + lambda_off * max(0, off_target_delta - slack)
           + lambda_entropy * |entropy_delta|
           + lambda_topk * topk_drift_proxy
           + lambda_kl * KL_full_vocab

    where target_delta = log P(digit | steered) - log P(digit | baseline).
    """
    dose_t = torch.tensor(float(dose), dtype=torch.float32, device=device)

    # Hook: add dose * direction to the last token residual at HOOK_POINT.
    dir_dev = direction_normalized.to(device=device, dtype=model.W_U.dtype)

    def _steer_hook(act, hook):
        edited = act.clone()
        # Upcast to float32 for the addition, then back to the model dtype.
        act_f32 = edited[:, -1, :].float()
        delta = dose_t * dir_dev.float()
        act_f32 = act_f32 + delta
        edited[:, -1, :] = act_f32.to(edited.dtype)
        return edited

    # Forward pass WITH gradients enabled (direction is the leaf parameter).
    steered_logits_raw = model.run_with_hooks(
        prompt_toks,
        fwd_hooks=[(HOOK_POINT, _steer_hook)],
    )[:, -1, :].float()  # [1, vocab] float32

    # Baseline logits as a fixed constant (no grad through baseline).
    base_logits_t = torch.tensor(
        baseline_logits_np, dtype=torch.float32, device=device
    ).detach()

    # Compute log-sum-exp denominators.
    base_lse = torch.logsumexp(base_logits_t, dim=0)
    int_lse = torch.logsumexp(steered_logits_raw.squeeze(0), dim=0)

    # target_delta: change in log P(digit).
    base_digit_lp = torch.logsumexp(base_logits_t[digit_ids_t], dim=0) - base_lse
    int_digit_lp = torch.logsumexp(steered_logits_raw.squeeze(0)[digit_ids_t], dim=0) - int_lse
    target_delta = int_digit_lp - base_digit_lp

    # off_target_delta: mean |change in log P(off-target class)|.
    off_terms: list[torch.Tensor] = []
    for ids_t in off_target_ids_t:
        if ids_t.numel() == 0:
            continue
        base_off_lp = torch.logsumexp(base_logits_t[ids_t], dim=0) - base_lse
        int_off_lp = torch.logsumexp(steered_logits_raw.squeeze(0)[ids_t], dim=0) - int_lse
        off_terms.append(torch.abs(int_off_lp - base_off_lp))
    off_target_delta = torch.stack(off_terms).mean() if off_terms else torch.zeros(1, device=device).squeeze()

    # entropy_delta: |H(steered) - H(base)|.
    base_p = torch.softmax(base_logits_t, dim=0)
    int_p = torch.softmax(steered_logits_raw.squeeze(0), dim=0)
    base_entropy = -(base_p * torch.log(base_p.clamp(min=1e-30))).sum()
    int_entropy = -(int_p * torch.log(int_p.clamp(min=1e-30))).sum()
    entropy_abs = torch.abs(int_entropy - base_entropy)

    # top-k drift proxy: 1 - |top-k intersection| / k.
    # We use a soft approximation via sorted logit difference to keep it
    # differentiable. Specifically: penalize how much the steered distribution
    # redistributes probability OUT of the baseline top-k tokens.
    k = min(TOP_K, vocab_size)
    _, base_topk_ids = torch.topk(base_logits_t.detach(), k=k)
    # Proxy: negative log-prob of baseline top-k tokens under steered dist.
    int_topk_lp = torch.logsumexp(steered_logits_raw.squeeze(0)[base_topk_ids], dim=0) - int_lse
    base_topk_lp = torch.logsumexp(base_logits_t[base_topk_ids], dim=0) - base_lse
    topk_drift_proxy = torch.relu(base_topk_lp - int_topk_lp)

    # KL divergence: KL(P_base || P_steered).
    kl_full = (base_p * (torch.log(base_p.clamp(min=1e-30)) - torch.log(int_p.clamp(min=1e-30)))).sum()

    # Compose loss.
    loss = (
        -target_delta
        + LAMBDA_OFF_TARGET * torch.relu(off_target_delta - OFF_TARGET_SLACK)
        + LAMBDA_ENTROPY_ABS * entropy_abs
        + LAMBDA_TOP_K_DRIFT * topk_drift_proxy
        + LAMBDA_KL_FULL * kl_full
    )
    return loss


# ---------------------------------------------------------------------------
# Evaluation (numpy, no grad) — same metrics as v1.4
# ---------------------------------------------------------------------------

def eval_direction(
    model: Any,
    direction_unit: np.ndarray,
    prompts: list[str],
    doses: list[float],
    baseline_logits: dict[str, np.ndarray],
    token_sets: dict[str, np.ndarray],
    device: str,
) -> list[dict[str, Any]]:
    """Evaluate a direction across doses × prompts. Returns list of row dicts."""
    prompt_toks: dict[str, torch.Tensor] = {}
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        prompt_toks[p] = toks.to(device)

    by_len: dict[int, list[str]] = {}
    for p, t in prompt_toks.items():
        by_len.setdefault(int(t.shape[1]), []).append(p)

    dir_t = torch.tensor(direction_unit, dtype=torch.bfloat16, device=device)
    digit_ids = token_sets["exact_digit"] if token_sets["exact_digit"].size else token_sets["digit"]
    punct_ids = token_sets["punctuation"]
    exact_the_ids = token_sets["exact_the"]
    alpha_ids = token_sets["is_pure_alphabetic"]
    cap_ids = token_sets["capitalized"]

    rows: list[dict[str, Any]] = []
    for dose in doses:
        dose_logits: dict[str, np.ndarray] = {}
        for length, group in by_len.items():
            toks_batch = torch.cat([prompt_toks[p] for p in group], dim=0)

            def _hook(act, hook, _dose=dose, _dir=dir_t):
                edited = act.clone()
                edited[:, -1, :] = edited[:, -1, :] + _dose * _dir
                return edited

            with torch.no_grad():
                batch_logits = model.run_with_hooks(
                    toks_batch,
                    fwd_hooks=[(HOOK_POINT, _hook)],
                )[:, -1, :].float().cpu().numpy()
            for p, lg in zip(group, batch_logits):
                dose_logits[p] = lg

        for p in prompts:
            base = baseline_logits[p].astype(np.float64)
            inten = dose_logits[p].astype(np.float64)
            target_delta = logprob_mass_np(inten, digit_ids) - logprob_mass_np(base, digit_ids)
            off_deltas = [
                abs(logprob_mass_np(inten, ids) - logprob_mass_np(base, ids))
                for ids in [punct_ids, exact_the_ids, alpha_ids, cap_ids]
                if ids.size > 0
            ]
            off_target = float(np.mean(off_deltas)) if off_deltas else float("nan")
            base_entropy = entropy_np(base)
            int_entropy = entropy_np(inten)
            rows.append({
                "dose": dose,
                "prompt": p,
                "target_delta": target_delta,
                "off_target_delta": off_target,
                "entropy_drift": int_entropy - base_entropy,
                "abs_entropy_drift": abs(int_entropy - base_entropy),
                "topk_drift": topk_drift_np(base, inten, TOP_K),
                "kl_full_vocab": kl_np(base, inten),
                "punct_delta": logprob_mass_np(inten, punct_ids) - logprob_mass_np(base, punct_ids) if punct_ids.size else float("nan"),
                "exact_the_delta": logprob_mass_np(inten, exact_the_ids) - logprob_mass_np(base, exact_the_ids) if exact_the_ids.size else float("nan"),
            })
    return rows


def aggregate_eval_rows(rows: list[dict[str, Any]]) -> dict[float, dict[str, float]]:
    """Group eval rows by dose, return means."""
    by_dose: dict[float, list[dict[str, Any]]] = {}
    for r in rows:
        by_dose.setdefault(float(r["dose"]), []).append(r)
    out: dict[float, dict[str, float]] = {}
    metrics = [
        "target_delta", "off_target_delta", "abs_entropy_drift",
        "topk_drift", "kl_full_vocab", "punct_delta", "exact_the_delta",
    ]
    for dose, dose_rows in sorted(by_dose.items()):
        agg: dict[str, float] = {"n_prompts": float(len(dose_rows))}
        for m in metrics:
            vals = [fnum(r[m]) for r in dose_rows if not math.isnan(fnum(r[m]))]
            agg[m] = float(np.mean(vals)) if vals else float("nan")
        out[dose] = agg
    return out


def dose_response_slope(agg: dict[float, dict[str, float]]) -> float:
    doses = sorted(agg.keys())
    ys = [agg[d]["target_delta"] for d in doses]
    clean = [(x, y) for x, y in zip(doses, ys) if not math.isnan(y)]
    if len(clean) < 2:
        return float("nan")
    xs_arr = np.array([c[0] for c in clean], dtype=np.float64)
    ys_arr = np.array([c[1] for c in clean], dtype=np.float64)
    return float(np.polyfit(xs_arr, ys_arr, 1)[0])


# ---------------------------------------------------------------------------
# Dense optimizer
# ---------------------------------------------------------------------------

def optimize_dense(
    model: Any,
    prompts: list[str],
    baseline_logits: dict[str, np.ndarray],
    token_sets: dict[str, np.ndarray],
    device: str,
    n_steps: int = DEFAULT_N_STEPS,
    lr: float = DEFAULT_LR,
    l2_lambda: float = DEFAULT_L2_LAMBDA,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Optimize a dense unit-norm vector v in R^d_model.

    The vector is parameterized as v = raw / ||raw|| (re-normalized at each
    step) where raw is the free parameter. L2 on raw controls magnitude
    before normalization (acts as a regularizer on step size).

    Returns:
        optimized_dir: [d_model] float32 unit vector
        loss_history: list of {step, loss, target_delta_mean} dicts
    """
    d_model = model.cfg.d_model
    d_vocab = model.cfg.d_vocab

    # Initialize from the mean residual direction (warm start).
    rng = np.random.default_rng(SEED)
    init_vec = rng.standard_normal(d_model).astype(np.float32)
    raw_param = nn.Parameter(torch.tensor(init_vec, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([raw_param], lr=lr)

    # Prepare token ID tensors for loss computation.
    digit_ids_t = torch.tensor(
        token_sets["exact_digit"] if token_sets["exact_digit"].size else token_sets["digit"],
        dtype=torch.long, device=device
    )
    off_target_ids_t = [
        torch.tensor(token_sets[c], dtype=torch.long, device=device)
        for c in ["punctuation", "exact_the", "is_pure_alphabetic", "capitalized"]
        if token_sets[c].size > 0
    ]

    # Tokenize prompts once.
    prompt_toks: dict[str, torch.Tensor] = {}
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        prompt_toks[p] = toks.to(device)

    loss_history: list[dict[str, Any]] = []

    log(f"Dense optimization: {n_steps} steps, lr={lr}, l2={l2_lambda}")
    for step in range(n_steps):
        optimizer.zero_grad()

        # Normalize raw param to unit sphere.
        raw_norm = torch.linalg.vector_norm(raw_param)
        v_unit = raw_param / (raw_norm + 1e-12)

        # Accumulate loss over prompts × doses (optimization doses are coarser).
        total_loss = torch.zeros(1, device=device)
        target_deltas: list[float] = []

        for dose in OPT_DOSES:
            for p in prompts:
                prompt_loss = compute_loss_single_prompt(
                    model=model,
                    prompt_toks=prompt_toks[p],
                    direction_normalized=v_unit,
                    dose=dose,
                    baseline_logits_np=baseline_logits[p],
                    digit_ids_t=digit_ids_t,
                    off_target_ids_t=off_target_ids_t,
                    vocab_size=d_vocab,
                    device=device,
                )
                total_loss = total_loss + prompt_loss
                target_deltas.append(float(-prompt_loss.detach().item()))

        # L2 regularization on raw (before normalization).
        reg = l2_lambda * (raw_param * raw_param).sum()
        total_loss = total_loss + reg

        total_loss.backward()
        optimizer.step()

        step_loss = float(total_loss.detach().item())
        step_td = float(np.mean(target_deltas)) if target_deltas else float("nan")
        loss_history.append({"step": step, "loss": step_loss, "target_delta_mean": step_td})

        if step % 20 == 0 or step == n_steps - 1:
            log(f"  dense step {step:>4d}/{n_steps}: loss={step_loss:+.4f}, "
                f"target_delta_mean={step_td:+.4f}")

    # Extract final unit direction.
    with torch.no_grad():
        final_raw = raw_param.detach().cpu().float()
        final_unit = (final_raw / (torch.linalg.vector_norm(final_raw) + 1e-12)).numpy()

    return final_unit, loss_history


# ---------------------------------------------------------------------------
# Sparse optimizer
# ---------------------------------------------------------------------------

def optimize_sparse(
    model: Any,
    sae: Any,
    prompts: list[str],
    baseline_logits: dict[str, np.ndarray],
    token_sets: dict[str, np.ndarray],
    device: str,
    n_steps: int = DEFAULT_N_STEPS_SPARSE,
    lr: float = DEFAULT_LR,
    l1_lambda: float = DEFAULT_L1_LAMBDA,
    initial_top_k: int = DEFAULT_SPARSE_TOP_K,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Optimize a sparse linear combination over SAE decoder rows.

    v = sum_i w_i * W_dec[i],   w >= 0 (non-negative for interpretability)
    Regularized with L1 on w to promote sparsity.
    The direction is then normalized to unit norm before each evaluation.

    Returns:
        optimized_dir: [d_model] float32 unit vector
        weights: [n_features] float32 coefficient vector
        loss_history: list of step dicts
    """
    d_vocab = model.cfg.d_vocab

    # W_dec: [n_features, d_model]. We work in float32 for optimization.
    W_dec = sae.W_dec.detach().float().cpu()  # [n_features, d_in]
    n_features = W_dec.shape[0]

    log(f"SAE W_dec shape: {W_dec.shape}")

    # Initialize: start from uniform-small over top-k features.
    # This avoids the optimizer getting stuck in a zero-gradient region.
    rng = np.random.default_rng(SEED + 1)
    init_w = np.zeros(n_features, dtype=np.float32)
    top_k_init = min(initial_top_k, n_features)
    active_ids = rng.choice(n_features, size=top_k_init, replace=False)
    init_w[active_ids] = rng.exponential(scale=0.1, size=top_k_init).astype(np.float32)

    w_param = nn.Parameter(torch.tensor(init_w, dtype=torch.float32, device=device))
    W_dec_dev = W_dec.to(device)

    optimizer = torch.optim.Adam([w_param], lr=lr)

    # Token tensors.
    digit_ids_t = torch.tensor(
        token_sets["exact_digit"] if token_sets["exact_digit"].size else token_sets["digit"],
        dtype=torch.long, device=device
    )
    off_target_ids_t = [
        torch.tensor(token_sets[c], dtype=torch.long, device=device)
        for c in ["punctuation", "exact_the", "is_pure_alphabetic", "capitalized"]
        if token_sets[c].size > 0
    ]

    prompt_toks: dict[str, torch.Tensor] = {}
    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > MAX_LEN:
            toks = toks[:, :MAX_LEN]
        prompt_toks[p] = toks.to(device)

    loss_history: list[dict[str, Any]] = []

    log(f"Sparse optimization: {n_steps} steps, lr={lr}, l1={l1_lambda}, "
        f"init_top_k={top_k_init}/{n_features}")

    for step in range(n_steps):
        optimizer.zero_grad()

        # Non-negative projection + build direction.
        w_nn = torch.relu(w_param)                  # [n_features]
        v_raw = (w_nn.unsqueeze(0) @ W_dec_dev).squeeze(0)   # [d_model]
        v_norm = torch.linalg.vector_norm(v_raw) + 1e-12
        v_unit = v_raw / v_norm                     # [d_model] unit vec

        total_loss = torch.zeros(1, device=device)
        target_deltas: list[float] = []

        for dose in OPT_DOSES:
            for p in prompts:
                prompt_loss = compute_loss_single_prompt(
                    model=model,
                    prompt_toks=prompt_toks[p],
                    direction_normalized=v_unit,
                    dose=dose,
                    baseline_logits_np=baseline_logits[p],
                    digit_ids_t=digit_ids_t,
                    off_target_ids_t=off_target_ids_t,
                    vocab_size=d_vocab,
                    device=device,
                )
                total_loss = total_loss + prompt_loss
                target_deltas.append(float(-prompt_loss.detach().item()))

        # L1 regularization (promotes sparsity in w).
        l1_reg = l1_lambda * w_nn.sum()
        total_loss = total_loss + l1_reg

        total_loss.backward()
        optimizer.step()

        step_loss = float(total_loss.detach().item())
        step_td = float(np.mean(target_deltas)) if target_deltas else float("nan")
        n_active = int((w_param.detach().float() > 1e-4).sum().item())
        loss_history.append({
            "step": step,
            "loss": step_loss,
            "target_delta_mean": step_td,
            "n_active_features": n_active,
        })

        if step % 20 == 0 or step == n_steps - 1:
            log(f"  sparse step {step:>4d}/{n_steps}: loss={step_loss:+.4f}, "
                f"target_delta_mean={step_td:+.4f}, active={n_active}")

    # Extract final direction and weight vector.
    with torch.no_grad():
        w_final = torch.relu(w_param).detach().cpu().float().numpy()
        w_nn_t = torch.relu(w_param).to(device)
        v_final_raw = (w_nn_t.unsqueeze(0) @ W_dec_dev).squeeze(0).float().cpu().numpy()
        v_norm_final = float(np.linalg.norm(v_final_raw))
        v_unit_final = v_final_raw / (v_norm_final + 1e-12)

    return v_unit_final, w_final, loss_history


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------

def compare_to_baselines(
    optimized_dir: np.ndarray,
    baselines: dict[str, np.ndarray],
    optimized_eval: dict[float, dict[str, float]],
    baseline_evals: dict[str, dict[float, dict[str, float]]],
) -> dict[str, Any]:
    """Compute cosine similarities and key metric comparisons."""
    cos_sims = {name: cosine_np(optimized_dir, v) for name, v in baselines.items()}
    most_similar = max(cos_sims, key=lambda k: fnum(cos_sims[k]))

    # At dose=1.0, compare target_delta and off_target_delta.
    dose_ref = 1.0
    opt_metrics = optimized_eval.get(dose_ref, {})
    comparison: dict[str, Any] = {}
    for name, beval in baseline_evals.items():
        b_metrics = beval.get(dose_ref, {})
        comparison[name] = {
            "target_delta": b_metrics.get("target_delta", float("nan")),
            "off_target_delta": b_metrics.get("off_target_delta", float("nan")),
            "abs_entropy_drift": b_metrics.get("abs_entropy_drift", float("nan")),
            "topk_drift": b_metrics.get("topk_drift", float("nan")),
            "kl_full_vocab": b_metrics.get("kl_full_vocab", float("nan")),
        }

    return {
        "cosine_similarities": cos_sims,
        "most_similar_baseline": most_similar,
        "most_similar_cosine": fnum(cos_sims[most_similar]),
        "optimized_at_dose_1": {
            "target_delta": opt_metrics.get("target_delta", float("nan")),
            "off_target_delta": opt_metrics.get("off_target_delta", float("nan")),
            "abs_entropy_drift": opt_metrics.get("abs_entropy_drift", float("nan")),
            "topk_drift": opt_metrics.get("topk_drift", float("nan")),
            "kl_full_vocab": opt_metrics.get("kl_full_vocab", float("nan")),
        },
        "baselines_at_dose_1": comparison,
    }


# ---------------------------------------------------------------------------
# Top sparse features summary
# ---------------------------------------------------------------------------

def top_features_summary(
    weights: np.ndarray,
    sae: Any,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Return top-k feature indices by weight with metadata."""
    top_ids = np.argsort(-weights)[:top_k]
    return [
        {
            "feature_idx": int(idx),
            "weight": float(weights[idx]),
            "w_dec_norm": float(np.linalg.norm(sae.W_dec[idx].float().cpu().numpy())),
        }
        for idx in top_ids
        if weights[idx] > 1e-6
    ]


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(
    out_dir: Path,
    variant: str,
    optimized_dir: np.ndarray,
    loss_history: list[dict[str, Any]],
    eval_agg: dict[float, dict[str, float]],
    comparison: dict[str, Any],
    slope: float,
    weights: np.ndarray | None,
    top_features: list[dict[str, Any]] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save optimized direction.
    np.save(str(out_dir / "optimized_direction.npy"), optimized_dir)
    if weights is not None:
        np.save(str(out_dir / "sparse_weights.npy"), weights)

    # Loss history JSON.
    (out_dir / "loss_history.json").write_text(
        json.dumps(loss_history, indent=2)
    )

    # Evaluation JSON.
    eval_serializable = {str(d): v for d, v in eval_agg.items()}
    (out_dir / "eval_results.json").write_text(
        json.dumps(eval_serializable, indent=2)
    )

    # Comparison JSON.
    (out_dir / "baseline_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
    )

    # Human-readable report.
    lines: list[str] = [
        f"# Exp 4 Search Harness — {variant} variant",
        "",
        "## Infrastructure",
        "GPU-only (see paper/exp4_design_doc.md for compute estimates).",
        "",
        "## Optimized direction summary",
        f"- Dose-response slope: {slope:+.4f}",
    ]

    best_dose = max(eval_agg, key=lambda d: fnum(eval_agg[d].get("target_delta", float("-inf"))))
    best = eval_agg[best_dose]
    lines += [
        f"- Best dose: {best_dose}",
        f"  target_delta: {fnum(best.get('target_delta')):+.4f}",
        f"  off_target:   {fnum(best.get('off_target_delta')):+.4f}",
        f"  entropy_abs:  {fnum(best.get('abs_entropy_drift')):+.4f}",
        f"  topk_drift:   {fnum(best.get('topk_drift')):+.4f}",
        f"  kl_full:      {fnum(best.get('kl_full_vocab')):+.4f}",
        "",
        "## Baseline comparison (dose=1.0)",
        f"Most similar baseline: {comparison['most_similar_baseline']} "
        f"(cosine={comparison['most_similar_cosine']:+.4f})",
        "",
        "| baseline | cosine_sim | target_delta | off_target | entropy_abs | topk_drift |",
        "|---|---|---|---|---|---|",
    ]
    for name in BASELINE_NAMES:
        c = fnum(comparison["cosine_similarities"].get(name))
        b = comparison["baselines_at_dose_1"].get(name, {})
        lines.append(
            f"| {name} | {c:+.4f} | "
            f"{fnum(b.get('target_delta')):+.4f} | "
            f"{fnum(b.get('off_target_delta')):+.4f} | "
            f"{fnum(b.get('abs_entropy_drift')):+.4f} | "
            f"{fnum(b.get('topk_drift')):+.4f} |"
        )
    opt_ref = comparison["optimized_at_dose_1"]
    lines.append(
        f"| **optimized** | — | "
        f"{fnum(opt_ref.get('target_delta')):+.4f} | "
        f"{fnum(opt_ref.get('off_target_delta')):+.4f} | "
        f"{fnum(opt_ref.get('abs_entropy_drift')):+.4f} | "
        f"{fnum(opt_ref.get('topk_drift')):+.4f} |"
    )

    if top_features:
        lines += [
            "",
            f"## Top SAE features in sparse solution (top 20)",
            "| rank | feature_idx | weight | w_dec_norm |",
            "|---|---|---|---|",
        ]
        for rank, ft in enumerate(top_features, start=1):
            lines.append(
                f"| {rank} | {ft['feature_idx']} | {ft['weight']:.5f} | {ft['w_dec_norm']:.4f} |"
            )

    lines += [
        "",
        "## Dose-response table (all eval doses)",
        "| dose | target_delta | off_target | entropy_abs | topk_drift | kl_full |",
        "|---|---|---|---|---|---|",
    ]
    for dose in sorted(eval_agg.keys()):
        m = eval_agg[dose]
        lines.append(
            f"| {dose} | "
            f"{fnum(m.get('target_delta')):+.4f} | "
            f"{fnum(m.get('off_target_delta')):+.4f} | "
            f"{fnum(m.get('abs_entropy_drift')):+.4f} | "
            f"{fnum(m.get('topk_drift')):+.4f} | "
            f"{fnum(m.get('kl_full_vocab')):+.4f} |"
        )

    (out_dir / "report.md").write_text("\n".join(lines))
    log(f"Report written to {out_dir}/report.md")


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exp 4: gradient-descent intervention search in residual space."
    )
    parser.add_argument(
        "--variant", choices=["dense", "sparse"], default="dense",
        help="Search variant: 'dense' (R^d_model vector) or 'sparse' (SAE feature mixture).",
    )
    parser.add_argument(
        "--n-steps", type=int, default=None,
        help="Number of optimization steps (default: 100 dense, 150 sparse).",
    )
    parser.add_argument(
        "--lr", type=float, default=DEFAULT_LR,
        help=f"Adam learning rate (default: {DEFAULT_LR}).",
    )
    parser.add_argument(
        "--l2", type=float, default=DEFAULT_L2_LAMBDA,
        help=f"L2 regularization coefficient for dense variant (default: {DEFAULT_L2_LAMBDA}).",
    )
    parser.add_argument(
        "--l1", type=float, default=DEFAULT_L1_LAMBDA,
        help=f"L1 regularization coefficient for sparse variant (default: {DEFAULT_L1_LAMBDA}).",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output directory (default: reports/exp4_search/<variant>).",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device override (cuda/mps/cpu). Auto-detected if not given.",
    )
    args = parser.parse_args()

    device = args.device or detect_device()
    if device == "cpu":
        print(
            "\nWARNING: Running on CPU. Autograd through Gemma-2-2b at bf16 on CPU\n"
            "will take many hours per run. This harness is GPU-only in practice.\n"
            "See paper/exp4_design_doc.md for compute estimates.\n",
            file=sys.stderr,
        )

    n_steps = args.n_steps
    if n_steps is None:
        n_steps = DEFAULT_N_STEPS_SPARSE if args.variant == "sparse" else DEFAULT_N_STEPS

    out_base = Path(args.out) if args.out else _ROOT / "reports" / "exp4_search"
    out_dir = out_base / args.variant

    log(f"Exp 4 search harness — variant={args.variant}, device={device}, "
        f"n_steps={n_steps}, out={out_dir}")

    # --- Load model and SAE ---
    model, sae = load_model_and_sae(device)
    d_vocab = model.cfg.d_vocab

    # --- Build token sets ---
    log("Building token sets...")
    token_sets = build_token_sets(model.tokenizer, d_vocab)
    log(f"  digit={token_sets['digit'].size}, exact_digit={token_sets['exact_digit'].size}, "
        f"punctuation={token_sets['punctuation'].size}, "
        f"exact_the={token_sets['exact_the'].size}")

    # --- Baseline forward passes ---
    log("Capturing baseline logits...")
    baseline_logits = capture_baseline_logits(model, PROMPTS, device)

    # --- Build v1.4 baselines ---
    log("Building v1.4 baseline directions...")
    v14_baselines = build_v14_baselines(model, PROMPTS, device)

    # --- Evaluate baselines on eval doses ---
    log("Evaluating v1.4 baselines on eval doses...")
    baseline_evals: dict[str, dict[float, dict[str, float]]] = {}
    for name, bdir in v14_baselines.items():
        log(f"  evaluating {name}...")
        brows = eval_direction(model, bdir, PROMPTS, EVAL_DOSES,
                               baseline_logits, token_sets, device)
        baseline_evals[name] = aggregate_eval_rows(brows)

    # --- Optimization ---
    weights: np.ndarray | None = None
    top_features: list[dict[str, Any]] | None = None

    if args.variant == "dense":
        log("Starting dense optimization...")
        optimized_dir, loss_history = optimize_dense(
            model=model,
            prompts=PROMPTS,
            baseline_logits=baseline_logits,
            token_sets=token_sets,
            device=device,
            n_steps=n_steps,
            lr=args.lr,
            l2_lambda=args.l2,
        )
    else:
        log("Starting sparse optimization...")
        optimized_dir, weights, loss_history = optimize_sparse(
            model=model,
            sae=sae,
            prompts=PROMPTS,
            baseline_logits=baseline_logits,
            token_sets=token_sets,
            device=device,
            n_steps=n_steps,
            lr=args.lr,
            l1_lambda=args.l1,
        )
        top_features = top_features_summary(weights, sae, top_k=20)
        n_nonzero = int((weights > 1e-4).sum())
        log(f"Sparse solution: {n_nonzero} active features (weight > 1e-4)")

    # --- Evaluate optimized direction ---
    log("Evaluating optimized direction on all eval doses...")
    opt_rows = eval_direction(
        model, optimized_dir, PROMPTS, EVAL_DOSES, baseline_logits, token_sets, device
    )
    eval_agg = aggregate_eval_rows(opt_rows)
    slope = dose_response_slope(eval_agg)
    log(f"Dose-response slope: {slope:+.4f}")

    # --- Compare to baselines ---
    comparison = compare_to_baselines(
        optimized_dir, v14_baselines, eval_agg, baseline_evals
    )
    log(f"Most similar baseline: {comparison['most_similar_baseline']} "
        f"(cosine={comparison['most_similar_cosine']:+.4f})")

    # --- Write outputs ---
    write_report(
        out_dir=out_dir,
        variant=args.variant,
        optimized_dir=optimized_dir,
        loss_history=loss_history,
        eval_agg=eval_agg,
        comparison=comparison,
        slope=slope,
        weights=weights,
        top_features=top_features,
    )

    log(f"Done. Outputs in {out_dir}/")
    log(f"  optimized_direction.npy : {optimized_dir.shape} unit vector")
    log(f"  report.md               : human-readable summary")
    log(f"  eval_results.json       : full dose-response table")
    log(f"  baseline_comparison.json: cosine sims + metric comparison")
    if weights is not None:
        log(f"  sparse_weights.npy      : {weights.shape} SAE feature weights")


if __name__ == "__main__":
    main()
