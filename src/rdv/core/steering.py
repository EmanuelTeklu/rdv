"""Behavioral evaluation via feature steering.

The explanatory test (cross-concept residual cos) tells you whether
single-feature ablation isolates concept-specific direction. The
behavioral test tells you whether amplifying the same feature drives the
model's outputs toward concept-typical tokens.

The two are dissociable:
  Behavioral PASS + Explanatory PASS  → fine_grained_valid
  Behavioral PASS + Explanatory FAIL  → BEHAVIORAL_ONLY — steering works
                                         but the attribution overclaims
  Behavioral FAIL + Explanatory PASS  → unusual (concept present but
                                         not steerable; possible
                                         feature is "read-only")
  Behavioral FAIL + Explanatory FAIL  → fully unsupported

Per Templeton et al. (2024), the Golden Gate feature steers behaviorally
to Golden Gate output regardless of whether single-feature ablation
isolates "the concept of the Golden Gate Bridge" — the field's standard
positive result is behavioral, not explanatory. rdv reports both.

Steering protocol:
  1. Identify the feature's mean activation on concept-positive contexts
     (this is the "natural" steering magnitude — the feature would fire
     at this level when the concept is actually present).
  2. At each prompt, run a forward pass with the feature's decoder
     direction added to the residual stream at the hook position, scaled
     by the natural steering magnitude.
  3. Measure the log-probability of concept-target tokens at the next-token
     position before vs after steering.
  4. behavioral_delta = mean(steered_logprob) - mean(baseline_logprob)
     where logprobs are over the concept's target token set.

Null baseline:
  Steer with a random unit-norm direction at the same per-token magnitude
  as the feature's W_dec direction. behavioral_delta_null = the same
  measurement for the random steer. The feature is behaviorally significant
  if behavioral_delta - behavioral_delta_null > 0.5 log-prob units.
"""
from __future__ import annotations
import time
from typing import Sequence, Callable, Any

import numpy as np
import torch


def get_concept_target_tokens(
    label_fn: Callable[[str], int],
    tokenizer: Any,
    vocab_size: int | None = None,
    max_targets: int = 5000,
) -> list[int]:
    """Enumerate target tokens for a concept by running its label_fn over
    the model's full vocabulary. Returns list of token IDs satisfying
    label_fn(decode(id)) == 1.

    Cached lookup is cheap because label_fns are simple string ops.
    """
    if vocab_size is None:
        vocab_size = tokenizer.vocab_size
    targets = []
    for tid in range(vocab_size):
        try:
            tok_str = tokenizer.decode([tid])
            if label_fn(tok_str):
                targets.append(tid)
                if len(targets) >= max_targets:
                    break
        except Exception:
            continue
    return targets


def _add_direction_hook(direction_tensor: torch.Tensor, magnitude: float):
    """Hook that adds magnitude * direction to the activation."""
    def fn(act, hook):
        return act + magnitude * direction_tensor
    return fn


def _replace_feature_activation_hook(sae, feature_idx: int, target_activation: float):
    """Hook that re-encodes through SAE, sets feature[fidx] = target_activation,
    decodes back. Cleaner than additive steering for SAE features because
    it stays in the SAE's natural decoding manifold."""
    def fn(act, hook):
        feats = sae.encode(act)
        # Set the feature to the steering target activation (max with current)
        feats[..., feature_idx] = torch.clamp(feats[..., feature_idx], min=target_activation)
        return sae.decode(feats)
    return fn


def evaluate_behavioral_steering(
    model: Any,
    sae: Any,
    hook_name: str,
    feature_idx: int,
    concept_target_tokens: list[int],
    prompts: Sequence[str],
    feature_natural_magnitude: float = 1.0,
    max_len: int = 48,
    verbose: bool = False,
) -> dict:
    """Evaluate whether amplifying the SAE feature steers the model's
    output distribution toward concept-target tokens.

    Returns dict with:
      behavioral_delta: mean change in log-prob of concept-target tokens
                       (positive = steering increases target probability)
      baseline_logprob: mean baseline log-prob of concept-target tokens
      steered_logprob:  mean steered log-prob
      behavioral_delta_null_random: same measurement for random direction
                                    steering (null baseline)
      n_prompts: int

    Args:
      feature_natural_magnitude: SAE-feature activation magnitude to set
        when steering. 1.0 is a sensible default for normalized SAEs;
        for unnormalized, use the feature's mean activation on
        concept-positive contexts (see compute_feature_natural_magnitude).
    """
    from scipy.special import log_softmax

    if not concept_target_tokens:
        return {
            "behavioral_delta": float("nan"),
            "baseline_logprob": float("nan"),
            "steered_logprob": float("nan"),
            "behavioral_delta_null_random": float("nan"),
            "n_prompts": 0,
            "note": "No concept target tokens — cannot evaluate behavioral steering.",
        }

    target_set = set(concept_target_tokens)

    baseline_logprobs = []
    steered_logprobs = []
    null_steered_logprobs = []

    # Construct a random direction for the null baseline at matched magnitude
    rng = np.random.default_rng(46)
    d_model = sae.cfg.d_in if hasattr(sae.cfg, "d_in") else model.cfg.d_model
    random_dir = rng.standard_normal(d_model).astype(np.float32)
    random_dir /= np.linalg.norm(random_dir) + 1e-12
    random_dir_t = torch.tensor(random_dir, dtype=torch.float32)
    # Match the feature direction's typical norm: W_dec[feature] has some norm
    feature_dec_norm = float(torch.norm(sae.W_dec[feature_idx]).item())

    for p in prompts:
        toks = model.to_tokens(p, prepend_bos=True)
        if toks.shape[1] > max_len:
            toks = toks[:, :max_len]
        with torch.no_grad():
            # Baseline
            base_logits = model(toks).squeeze(0).cpu().numpy()
            # Use the LAST position's logits (next-token prediction)
            last_logits = base_logits[-1]
            lp = log_softmax(last_logits, axis=-1)
            target_lps = lp[concept_target_tokens]
            # Use log-sum-exp of target token logprobs for "P(any target token)"
            baseline_logprobs.append(float(np.logaddexp.reduce(target_lps)))

            # Steered: set feature_idx activation to natural magnitude
            hook_fn = _replace_feature_activation_hook(sae, feature_idx, feature_natural_magnitude)
            steered_logits = model.run_with_hooks(
                toks, fwd_hooks=[(hook_name, hook_fn)]
            ).squeeze(0).cpu().numpy()
            last_logits_s = steered_logits[-1]
            lp_s = log_softmax(last_logits_s, axis=-1)
            target_lps_s = lp_s[concept_target_tokens]
            steered_logprobs.append(float(np.logaddexp.reduce(target_lps_s)))

            # Null: random direction at matched magnitude
            null_hook = _add_direction_hook(
                random_dir_t * feature_dec_norm, magnitude=feature_natural_magnitude
            )
            null_logits = model.run_with_hooks(
                toks, fwd_hooks=[(hook_name, null_hook)]
            ).squeeze(0).cpu().numpy()
            last_logits_n = null_logits[-1]
            lp_n = log_softmax(last_logits_n, axis=-1)
            target_lps_n = lp_n[concept_target_tokens]
            null_steered_logprobs.append(float(np.logaddexp.reduce(target_lps_n)))

    baseline_mean = float(np.mean(baseline_logprobs))
    steered_mean = float(np.mean(steered_logprobs))
    null_mean = float(np.mean(null_steered_logprobs))
    behavioral_delta = steered_mean - baseline_mean
    behavioral_delta_null = null_mean - baseline_mean

    return {
        "behavioral_delta": behavioral_delta,
        "baseline_logprob": baseline_mean,
        "steered_logprob": steered_mean,
        "null_steered_logprob": null_mean,
        "behavioral_delta_null_random": behavioral_delta_null,
        "behavioral_delta_minus_null": behavioral_delta - behavioral_delta_null,
        "n_prompts": len(prompts),
        "n_target_tokens": len(concept_target_tokens),
        "feature_dec_norm": feature_dec_norm,
        "steering_magnitude": feature_natural_magnitude,
    }


def compute_feature_natural_magnitude(
    sae_acts_for_feature: np.ndarray,
    concept_positive_mask: np.ndarray,
) -> float:
    """Compute the feature's mean activation on concept-positive contexts.

    sae_acts_for_feature: [n_positions] the feature's activation values
    concept_positive_mask: [n_positions] bool, True where concept is positive

    Returns: mean activation on concept-positive positions (used as the
    natural steering magnitude — what the feature "would fire at" when
    the concept is actually present).
    """
    if concept_positive_mask.sum() == 0:
        return 1.0
    return float(sae_acts_for_feature[concept_positive_mask].mean())


def behavioral_significance(behavioral_delta: float, behavioral_delta_null: float,
                            threshold: float = 0.5) -> bool:
    """A feature is behaviorally significant if its steering delta exceeds
    the random-direction null by more than `threshold` log-prob units.
    """
    if not np.isfinite(behavioral_delta) or not np.isfinite(behavioral_delta_null):
        return False
    return (behavioral_delta - behavioral_delta_null) > threshold
