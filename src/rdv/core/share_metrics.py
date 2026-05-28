"""Universal-component share metrics.

The "share" of the universal component in an intervention effect can be
defined multiple ways. rdv reports two formal definitions:

  geometric_share = ||proj_U(Δ)||² / ||Δ||²
      Fraction of the effect's squared norm explained by the universal
      direction. Bounded [0, 1].

  behavioral_share = (Δ · concept_unembedding_dir) / (Δ_target · concept_unembedding_dir)
      Fraction of the target's behavioral effect (projection onto the
      concept's own W_U direction) explained by the universal component.
      Defined only when the concept's unembedding direction is provided.

If geometric_share is high but behavioral_share is low, the universal
component absorbs most of the geometric magnitude but the per-token
behavioral effect on concept-relevant logits is concept-specific. The
discriminant critique weakens.

If both are high, the universal component captures most of both geometric
and behavioral content; discriminant critique strengthens.

The two metrics are NOT equivalent. The audit must report both.
"""
from __future__ import annotations
import numpy as np


def geometric_share(delta_per_concept: dict[str, np.ndarray],
                    universal_per_token: np.ndarray) -> dict[str, float]:
    """Fraction of squared norm of each concept's ΔLogit explained by the
    universal-component projection.

    universal_per_token: [n_tokens, d_vocab]
    delta_per_concept[c]: [n_tokens, d_vocab]

    Returns: {concept: scalar in [0, 1]}
    """
    out = {}
    n_min = min(len(v) for v in delta_per_concept.values())
    u = universal_per_token[:n_min]
    u_norms = np.linalg.norm(u, axis=1)
    for c, d in delta_per_concept.items():
        d_min = d[:n_min]
        # Projection of d onto u per token
        dot = (d_min * u).sum(axis=1)
        proj_sq = (dot ** 2) / (u_norms ** 2 + 1e-12)   # per token
        d_sq = (d_min ** 2).sum(axis=1)
        # Per-token share, then mean
        per_t_share = proj_sq / (d_sq + 1e-12)
        out[c] = float(np.mean(per_t_share))
    return out


def behavioral_share(
    delta_per_concept: dict[str, np.ndarray],
    universal_per_token: np.ndarray,
    target_concept: str,
    concept_unembedding: dict[str, np.ndarray],
) -> dict[str, float | None]:
    """Fraction of the target's behavioral effect (logit shift on the
    concept's W_U direction) explained by the universal component.

    For each concept c, computes:
        behavioral_share[c] = (universal · W_U[c]) / (Δ_c · W_U[c])

    averaged over tokens. concept_unembedding[c] is a [d_vocab] vector
    representing the concept's behavioral target direction (typically
    the unembedding row for the concept token, or the mean unembedding
    for a multi-token concept).

    Returns: {concept: scalar or None if unembedding missing}
    """
    out = {}
    n_min = min(len(v) for v in delta_per_concept.values())
    u = universal_per_token[:n_min]
    for c, d in delta_per_concept.items():
        u_dir = concept_unembedding.get(c)
        if u_dir is None:
            out[c] = None
            continue
        n_dir = u_dir / (np.linalg.norm(u_dir) + 1e-12)
        d_min = d[:n_min]
        d_proj = (d_min * n_dir[None, :]).sum(axis=1)   # per token
        u_proj = (u * n_dir[None, :]).sum(axis=1)
        # Behavioral share: u_proj / d_proj per token, then median
        # (median is more robust than mean when d_proj is small per token)
        ratio = np.where(np.abs(d_proj) > 1e-9, u_proj / d_proj, 0.0)
        out[c] = float(np.median(ratio))
    return out


def rank_k_residual_cos(
    delta_per_concept: dict[str, np.ndarray],
    k_values: list[int] = [0, 1, 2, 4, 8],
    seed: int = 46,
) -> dict[int, dict[tuple[str, str], float]]:
    """For each rank k, subtract the top-k principal components of the
    stacked effect tensor and report cross-concept vec cos on the residual.

    If conclusions flip at low k, the universal component is not single-vector
    (per user critique: maybe Δ = global + family + concept-specific, not
    just universal + residual). The rank-k sweep tests this.

    Returns: {k: {(concept_i, concept_j): residual_cos}}
    """
    from scipy.sparse.linalg import eigsh

    concepts = sorted(delta_per_concept.keys())
    n_min = min(len(delta_per_concept[c]) for c in concepts)
    stacked = np.stack([delta_per_concept[c][:n_min] for c in concepts])
    n_c, n_t, d_v = stacked.shape
    all_vectors = stacked.reshape(n_c * n_t, d_v).astype(np.float32)
    mean_vec = all_vectors.mean(axis=0)
    centered = all_vectors - mean_vec

    # Subsample for tractable SVD
    max_samp = 2000
    if centered.shape[0] > max_samp:
        rng = np.random.default_rng(seed)
        idx = rng.choice(centered.shape[0], size=max_samp, replace=False)
        sample = centered[idx]
    else:
        sample = centered

    # Top-K principal components via eigsh on the (sample × sample.T) gram matrix.
    max_k = max(k_values + [1])
    if max_k > 0:
        gram = sample @ sample.T
        eigvals, eigvecs = eigsh(gram.astype(np.float64), k=min(max_k, gram.shape[0]-1), which="LM")
        # Sort descending
        order = np.argsort(-eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        # Right singular vectors = sample.T @ U / sigma
        sigmas = np.sqrt(np.maximum(eigvals, 1e-12))
        pcs = (sample.T @ eigvecs) / sigmas[None, :]   # [d_vocab, k]
        # Normalize
        pcs = pcs / (np.linalg.norm(pcs, axis=0, keepdims=True) + 1e-12)
    else:
        pcs = np.zeros((d_v, 0), dtype=np.float32)

    out = {}
    for k in k_values:
        if k == 0:
            residuals = {c: delta_per_concept[c][:n_min] - 0 for c in concepts}
        else:
            pcs_k = pcs[:, :k]   # [d_vocab, k]
            residuals = {}
            for c in concepts:
                d = delta_per_concept[c][:n_min] - mean_vec[None, :]
                # Project onto pcs_k subspace and subtract
                proj_coeff = d @ pcs_k   # [n_tokens, k]
                proj = proj_coeff @ pcs_k.T   # [n_tokens, d_vocab]
                residuals[c] = d - proj   # add mean_vec back? No — we want residual.
        # Cross-concept cos on residuals
        cos_pairs = {}
        for i in range(len(concepts)):
            for j in range(i+1, len(concepts)):
                a = residuals[concepts[i]]
                b = residuals[concepts[j]]
                na = np.linalg.norm(a, axis=1)
                nb = np.linalg.norm(b, axis=1)
                cos = float(((a * b).sum(axis=1) / (na * nb + 1e-12)).mean())
                cos_pairs[(concepts[i], concepts[j])] = cos
        out[k] = cos_pairs
    return out
