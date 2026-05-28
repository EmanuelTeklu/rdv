"""Metrics: vector cosine, ΔKL correlation, bootstrap confidence intervals.

Precision contract
==================
The audit's delta_logit arrays can be stored in any precision (fp16, bf16,
fp32) — they're large at large vocabularies (e.g. 256k for gemma-2-2b) and
fp16 storage saves substantial RAM. But REDUCTIONS over the vocab dimension
(np.linalg.norm, .sum, dot products) must be performed in fp32 to avoid
overflow: sum(x^2) over 256k entries can exceed fp16's 65504 max even for
moderate x.

The helpers _safe_norm_per_token and _safe_dot_per_token below always cast
to fp32 before reducing. They also support chunked reduction over the
vocab axis, so peak transient memory stays bounded regardless of vocab
size — useful when computing pairwise cosines across many concepts at
large vocab.

Callers should always use these helpers rather than np.linalg.norm /
(a*b).sum(axis=1) directly on delta_logit arrays.
"""
from __future__ import annotations
from typing import Sequence, Callable

import numpy as np


# Default vocab-chunk size. For vocab=256k, chunk=16384 gives 16 chunks
# and bounds per-chunk peak memory at ~250 MB (16k positions × 16k vocab
# × 4 bytes for the fp32 cast).
_DEFAULT_VOCAB_CHUNK = 16384


def _safe_dot_per_token(
    a: np.ndarray,
    b: np.ndarray,
    chunk: int = _DEFAULT_VOCAB_CHUNK,
) -> np.ndarray:
    """Compute per-token dot products `(a*b).sum(axis=1)` in fp32 with
    chunked vocab reduction.

    Args:
        a, b: arrays shaped [n_tokens, d_vocab], any float dtype.
        chunk: max vocab columns to process per inner iteration.

    Returns:
        fp32 array shaped [n_tokens].
    """
    n_tok, d_vocab = a.shape
    out = np.zeros(n_tok, dtype=np.float32)
    for start in range(0, d_vocab, chunk):
        end = min(start + chunk, d_vocab)
        # Cast to fp32 lazily inside the loop — keeps peak transient
        # allocation to (n_tok * chunk * 4 bytes) at a time.
        a_c = a[:, start:end].astype(np.float32, copy=False)
        b_c = b[:, start:end].astype(np.float32, copy=False)
        out += (a_c * b_c).sum(axis=1)
    return out


def _safe_norm_per_token(
    a: np.ndarray,
    chunk: int = _DEFAULT_VOCAB_CHUNK,
) -> np.ndarray:
    """Compute per-token L2 norms `np.linalg.norm(a, axis=1)` in fp32 with
    chunked vocab reduction. Equivalent to sqrt(_safe_dot_per_token(a, a))."""
    n_tok, d_vocab = a.shape
    sq = np.zeros(n_tok, dtype=np.float32)
    for start in range(0, d_vocab, chunk):
        end = min(start + chunk, d_vocab)
        a_c = a[:, start:end].astype(np.float32, copy=False)
        sq += (a_c * a_c).sum(axis=1)
    return np.sqrt(sq)


def safe_vec_cosine_per_token(
    a: np.ndarray,
    b: np.ndarray,
    chunk: int = _DEFAULT_VOCAB_CHUNK,
) -> np.ndarray:
    """Per-token cosine similarity between row vectors of a and b.

    a, b: [n_tokens, d_vocab], any float dtype.
    Returns: fp32 array [n_tokens] of cos(a_t, b_t) values.

    All reductions performed in fp32 with chunked vocab traversal.
    """
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    dot = _safe_dot_per_token(a, b, chunk=chunk)
    na = _safe_norm_per_token(a, chunk=chunk)
    nb = _safe_norm_per_token(b, chunk=chunk)
    return dot / (na * nb + 1e-12)


def vec_cos_matrix(
    delta_logit_per_concept: dict[str, np.ndarray],
    ordered_concepts: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Per-token ΔLogit vector cosine matrix across concept pairs.

    delta_logit_per_concept[c]: [n_tokens, d_vocab], any float dtype.
    Returns (matrix, ordered list).

    Reductions are performed in fp32 with chunked vocab traversal (see
    safe_vec_cosine_per_token); inputs may be fp16/bf16 for memory.
    """
    if ordered_concepts is None:
        ordered_concepts = sorted(delta_logit_per_concept.keys())
    n_min = min(len(delta_logit_per_concept[c]) for c in ordered_concepts)
    out = np.zeros((len(ordered_concepts), len(ordered_concepts)))
    for i, ci in enumerate(ordered_concepts):
        for j, cj in enumerate(ordered_concepts):
            li = delta_logit_per_concept[ci][:n_min]
            lj = delta_logit_per_concept[cj][:n_min]
            cos_per_t = safe_vec_cosine_per_token(li, lj)
            out[i, j] = float(cos_per_t.mean())
    return out, list(ordered_concepts)


def kl_correlation_matrix(
    delta_kl_per_concept: dict[str, np.ndarray],
    ordered_concepts: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Per-token ΔKL scalar Pearson r matrix across concept pairs.

    The historic metric, reported alongside the residual measurement for
    diagnostic comparison. Scalar correlation can be dominated by magnitude
    pattern; vector cosine is the direction-sensitive measurement.
    """
    if ordered_concepts is None:
        ordered_concepts = sorted(delta_kl_per_concept.keys())
    n_min = min(len(delta_kl_per_concept[c]) for c in ordered_concepts)
    mat = np.stack([delta_kl_per_concept[c][:n_min] for c in ordered_concepts])
    return np.corrcoef(mat), list(ordered_concepts)


def offdiag(mat: np.ndarray) -> np.ndarray:
    """Upper-triangle off-diagonal entries (one per pair)."""
    n = mat.shape[0]
    off = np.triu_indices(n, k=1)
    return mat[off]


def bootstrap_ci(
    fn: Callable[[np.ndarray], float],
    n_units: int,
    n_bootstrap: int = 200,
    seed: int = 46,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Bootstrap (1 - alpha) CI for a function of (indices into n_units).

    fn: takes a 1-D array of indices (subset of np.arange(n_units)), returns scalar.
    Returns (point_estimate, ci_low, ci_high).
    """
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n_units))
    samples = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n_units, size=n_units, replace=True)
        try:
            samples.append(fn(idx))
        except Exception:
            samples.append(np.nan)
    samples = np.array(samples)
    samples = samples[~np.isnan(samples)]
    if len(samples) < 5:
        return point, np.nan, np.nan
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return point, lo, hi


def bootstrap_vec_cos(
    delta_logit_a: np.ndarray, delta_logit_b: np.ndarray, n_bootstrap: int = 200, seed: int = 46,
) -> tuple[float, float, float]:
    """Bootstrap CI for per-token ΔLogit vec cos between two concepts.

    delta_logit_a, delta_logit_b: [n_tokens, d_vocab], same n_tokens.
    Resamples token positions with replacement.
    """
    n = min(len(delta_logit_a), len(delta_logit_b))
    a = delta_logit_a[:n]
    b = delta_logit_b[:n]
    cos_per_tok = safe_vec_cosine_per_token(a, b)

    def cos_mean(idx):
        return float(cos_per_tok[idx].mean())

    return bootstrap_ci(cos_mean, n, n_bootstrap=n_bootstrap, seed=seed)


def matched_norm_random_baseline(
    delta_logit_per_concept: dict[str, np.ndarray],
    n_random_dirs: int = 5,
    seed: int = 46,
) -> dict[str, np.ndarray]:
    """Generate random unit-direction ΔLogit vectors with matched per-token norms,
    to serve as a baseline for the cross-concept cosine.

    For each token position, draws a random unit vector in d_vocab and rescales
    it to match the mean per-token norm of the input concepts. This is the
    "matched random direction" baseline from the falsification checklist.
    """
    rng = np.random.default_rng(seed)
    concepts = sorted(delta_logit_per_concept.keys())
    n_min = min(len(delta_logit_per_concept[c]) for c in concepts)
    sample = delta_logit_per_concept[concepts[0]][:n_min]
    n_t, d_v = sample.shape
    mean_norm_per_t = np.mean(
        [_safe_norm_per_token(delta_logit_per_concept[c][:n_min]) for c in concepts], axis=0
    )
    out = {}
    for i in range(n_random_dirs):
        rand_vecs = rng.standard_normal((n_t, d_v)).astype(np.float32)
        rand_norms = _safe_norm_per_token(rand_vecs).reshape(-1, 1)
        unit = rand_vecs / (rand_norms + 1e-12)
        scaled = unit * mean_norm_per_t[:, None]
        out[f"matched_random_{i}"] = scaled
    return out
