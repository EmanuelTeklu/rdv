"""Claim schema: YAML format for SAE-attribution claims under audit."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Claim:
    """A single SAE-attribution claim under audit.

    Required fields:
      claim_id: unique identifier
      paper: citation
      model: model name (transformer_lens loadable)
      sae_release: sae_lens release name
      sae_id: sae_lens sae_id
      hook_point: residual-stream hook (e.g. blocks.8.hook_resid_pre)
      target_concept: name of the concept the paper claims the feature represents
      claim_text: the verbatim claim text (or paraphrase)
      claim_granularity: "within_family" or "across_family"
      near_controls: list of concept names in the same concept-family as target
                     (used for discriminant-validity test)
      far_controls: list of concept names in other concept-families
                    (used for cross-family separation)

    Optional fields:
      feature_ids: list of int — if provided, ablate exactly these features.
                   If not provided, rdv selects by hub-cascade-masked MD-top-1.
      target_concept_label_fn: name of a label-fn registered in the labels module
      replication_class: "direct" | "close_public" | "proxy" | "untestable"
      family_assignments: {concept_name: family_name} (overrides defaults)
      n_prompts: int
      max_len: int
      seed: int
    """
    claim_id: str
    paper: str
    model: str
    sae_release: str
    sae_id: str
    hook_point: str
    target_concept: str
    claim_text: str
    # REQUIRED: which frozen taxonomy this claim is preregistered against.
    # rdv refuses to validate if the taxonomy file is missing or if any
    # concept in the claim is not in the taxonomy.
    taxonomy_version: str = "rdv_taxonomy_v0.1"
    taxonomy_path: str | None = None   # explicit path override
    claim_granularity: str = "within_family"   # "within_family" or "across_family"
    near_controls: list[str] = field(default_factory=list)
    far_controls: list[str] = field(default_factory=list)
    feature_ids: list[int] | None = None
    target_concept_label_fn: str | None = None
    replication_class: str = "close_public"  # direct | close_public | proxy | untestable
    # User can supply explicit family assignments, but rdv prefers to derive
    # them from the loaded taxonomy. If both are present, claim assignments
    # override taxonomy (with a warning logged).
    family_assignments: dict[str, str] = field(default_factory=dict)
    n_prompts: int = 80
    max_len: int = 48
    seed: int = 46
    intervention: str = "single_feature_ablation"
    extra: dict[str, Any] = field(default_factory=dict)


def load_claim(path: str | Path) -> Claim:
    """Load a Claim from a YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Claim file at {path} did not parse as a dict.")
    known_fields = set(Claim.__dataclass_fields__.keys())
    extra = {k: v for k, v in data.items() if k not in known_fields}
    init_kwargs = {k: v for k, v in data.items() if k in known_fields}
    init_kwargs.setdefault("extra", {}).update(extra)
    return Claim(**init_kwargs)


def claim_concept_set(claim: Claim) -> list[str]:
    """All concepts referenced by the claim: target + near_controls + far_controls."""
    seen = []
    for c in [claim.target_concept] + list(claim.near_controls) + list(claim.far_controls):
        if c not in seen:
            seen.append(c)
    return seen


def default_family_assignments(claim: Claim, taxonomy=None) -> dict[str, str]:
    """Derive family assignments from the FROZEN taxonomy first; the claim's
    near/far_controls structure is the fallback when no taxonomy is loaded.

    Order of precedence:
      1. claim.family_assignments (explicit user override)
      2. taxonomy lookup (frozen, preregistered)
      3. claim.near_controls/far_controls inference (fallback)

    The third path is logged as a fallback in the verdict because it
    means the canonical (leave-one-family-out) estimator is using
    ad-hoc-from-the-claim family structure rather than preregistered
    structure. That's a methodological weakness the audit should surface.
    """
    if claim.family_assignments:
        return dict(claim.family_assignments)
    if taxonomy is not None:
        concepts = [claim.target_concept] + list(claim.near_controls) + list(claim.far_controls)
        # Taxonomy returns full family names; fall back to inferred for any unknowns.
        tax_fam = taxonomy.family_assignments_for_concepts(concepts)
        # Sanity: every concept must have a family
        if all(not v.endswith("__unknown_family") for v in tax_fam.values()):
            return tax_fam
        # Partial unknown — error out rather than silently use a hybrid
        unknown = [c for c, v in tax_fam.items() if v.endswith("__unknown_family")]
        raise ValueError(
            f"Taxonomy {taxonomy.version} does not contain concepts: {unknown}. "
            f"Either add them to the taxonomy (versioned) or supply explicit "
            f"family_assignments in the claim file."
        )
    # Fallback: structural inference from near/far controls.
    fam = {claim.target_concept: claim.target_concept + "_family"}
    for nc in claim.near_controls:
        fam[nc] = claim.target_concept + "_family"
    for fc in claim.far_controls:
        fam[fc] = fc + "_family"
    return fam
