# rdv

**Discriminant-validity audit framework for SAE feature attribution claims.**

`rdv` is a Python tool that audits whether a sparse-autoencoder feature attribution claim survives a residual discriminant-validity control. Given a published claim of the form *"SAE feature F at layer L of model M represents concept C"*, it tests whether the residual signal that single-feature ablation produces actually distinguishes C from a set of near and far control concepts — after subtracting the universal nuisance direction shared across all the interventions.

## The problem

Single-feature SAE attribution is a widely-used interpretability technique: pick a feature, ablate it, observe the effect on logits, claim the feature represents some concept C. But the observed effect vector contains both the concept-specific signal and a universal-nuisance direction shared across all single-feature ablations on that SAE. Without controlling for that nuisance, the residual cosine similarity between two unrelated features can be > 0.99 — and the "concept" interpretation lacks discriminant evidence.

This tool implements a 5-verdict classification over the residual signal, using a frozen concept-family taxonomy and a canonical leave-one-family-out (LOFO) universal-component estimator. It supports synthetic-negative claim configurations for adversarial threshold testing.

## The 5 verdicts

| Verdict | Meaning |
|---|---|
| `fine_grained_valid` | Residual signal distinguishes the target from both within-family and across-family controls. The fine-grained interpretation is supported. |
| `family_level_only` | Residual passes the cross-family test but not the within-family test. Restate the claim at family-level granularity. |
| `behavioral_only` | Residual fails both, but behavioral steering shows concept-consistent output behavior. Report as behavioral effect, not concept representation. |
| `residual_specificity_fail` | Residual fails both and no behavioral evidence. The claim is unsupported under this audit. |
| `unstable_insufficient_evidence` | Canonical and fallback estimators disagree on PASS/FAIL, or bootstrap CI is too wide. Verdict is suspended pending more data. |

## Install

```bash
git clone https://github.com/EmanuelTeklu/rdv.git
cd rdv
pip install -e .
```

Requires Python ≥3.10 and `transformer_lens`, `sae_lens`, `torch`, `datasets`, `numpy`, `scipy`, `pyyaml`.

## Quick start

Define a claim in YAML. Example: testing whether a Gemma-Scope-2b residual SAE feature at layer 12 represents the digit concept.

```yaml
# digit_claim.yaml
claim_id: my_digit_claim
paper: "Internal note (2026)"
claim_text: "Gemma-Scope feature represents digit-token detection"
claim_granularity: within_family
replication_class: direct
taxonomy_version: rdv_taxonomy_v0.1

model: gemma-2-2b
sae_release: gemma-scope-2b-pt-res-canonical
sae_id: layer_12/width_16k/canonical
hook_point: blocks.12.hook_resid_post

target_concept: digit
near_controls: [capitalized, punctuation]
far_controls: [exact_the, ends_with_ing, is_pure_alphabetic]

intervention: single_feature_ablation
n_prompts: 12
max_len: 16
seed: 46
```

Run the audit:

```bash
rdv validate digit_claim.yaml --out reports/digit_claim/
```

Or programmatically:

```python
from rdv.audit.validate import validate_claim
result = validate_claim("digit_claim.yaml")
print(result.summary())
```

Outputs:
- `reports/digit_claim/report.md` — human-readable verdict + diagnostic
- `reports/digit_claim/result.json` — machine-readable, full bootstrap CIs and per-estimator residuals
- `reports/digit_claim/reproduce.sh` — exact reproduction command with git commit hash

## What this tests, what it doesn't

**Tests**: residual discriminant validity of single-feature SAE attribution claims, under a frozen concept-family taxonomy and a canonical LOFO universal-component estimator, with synthetic-negative threshold calibration.

**Does not test**:
- Actuator validity (whether the feature works as a causal steering knob)
- Behavioral effects independent of attribution (use steering test separately)
- Causal sufficiency (whether the feature is necessary or sufficient for the behavior)
- Whether the SAE itself is well-trained (assumes the SAE is given)

The semantic-validity verdict is a *necessary but not sufficient* condition for downstream causal claims. A feature that fails `fine_grained_valid` should not be claimed as a fine-grained concept representation; a feature that passes is not thereby established as a controllable actuator.

## Estimator hierarchy

Universal-component subtraction is done by four estimators, with the canonical verdict from LOFO:

- **`leave_one_family_out`** (canonical) — estimates the universal from concepts outside the target's family. Zero target-family self-leakage.
- **`trimmed_mean`** (fallback) — used when family structure is unavailable. Approximates leave-one-out without explicit families.
- **`mean`** (baseline) — naïve estimate, sensitive to calibration-set composition.
- **`first_pc`** (diagnostic) — captures dominant direction; can absorb target-family signal when families over-represented in calibration.

Stability across the four is reported as a diagnostic spread. Verdict is determined by LOFO; a wide spread (especially first_pc disagreeing) flags PCA-style family contamination.

## Concept-family taxonomy

Family assignments are preregistered in `src/rdv/audit/taxonomy.py` and `taxonomy_v0.1.yaml`. Every claim YAML declares `taxonomy_version: rdv_taxonomy_v0.1`. The audit refuses to validate a claim whose concepts are not in the loaded taxonomy — this prevents post-hoc family assignment from biasing the LOFO estimator.

Adding new concepts requires versioning the taxonomy (e.g., `rdv_taxonomy_v0.2`). Once a version is published, its family assignments are frozen.

## Related work

- Bricken et al. 2023, *Toward Monosemanticity*
- Cunningham et al. 2023, *Sparse Autoencoders Find Highly Interpretable Features*
- Templeton et al. 2024, *Scaling Monosemanticity*
- Marks et al. 2024, *Sparse Feature Circuits*
- Karvonen et al. 2024, *SAEBench*

`rdv` operates downstream of SAE training: given an SAE and an attribution claim, it tests whether the claim survives discriminant validity. It does not train SAEs or evaluate SAE reconstruction quality.

## Status

`v0.1` — single-author research code. Tested against `gpt2-small-res-jb` and `gemma-scope-2b-pt-res-canonical`. Expect API changes.

## Citation

```bibtex
@software{teklu2026rdv,
  author = {Teklu, Emanuel},
  title  = {rdv: Discriminant-Validity Audit Calculus for SAE Feature Attribution Claims},
  year   = {2026},
  url    = {https://github.com/EmanuelTeklu/rdv}
}
```

## Contact

Issues and discussion: <https://github.com/EmanuelTeklu/rdv/issues>

License: MIT.
