"""Taxonomy loading and family-assignment lookup.

Taxonomies are FROZEN YAML files that declare concept-family assignments.
Each claim file references a `taxonomy_version`. rdv refuses to validate
a claim whose taxonomy_version is not loaded — to prevent post-hoc family
assignment that could bake the result into the audit.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any

import yaml


class TaxonomyError(Exception):
    pass


class Taxonomy:
    """A frozen concept-family taxonomy."""

    def __init__(self, data: dict[str, Any], source_path: str | Path | None = None):
        self.version: str = data.get("taxonomy_version", "unknown")
        self.frozen_at: str = data.get("frozen_at", "unknown")
        self.source_path = str(source_path) if source_path else None
        self.families: dict[str, list[str]] = {}
        # Build family → members and concept → family
        self.concept_to_family: dict[str, str] = {}
        for fam_name, fam_data in data.get("families", {}).items():
            members = fam_data.get("members", [])
            self.families[fam_name] = list(members)
            for m in members:
                if m in self.concept_to_family:
                    # Duplicate assignment — error
                    raise TaxonomyError(
                        f"Concept {m!r} assigned to both {self.concept_to_family[m]!r} "
                        f"and {fam_name!r} in taxonomy {self.version}. Each concept must "
                        f"belong to exactly one family."
                    )
                self.concept_to_family[m] = fam_name
        # Synthetic families (separate namespace)
        self.synthetic_families: dict[str, list[str]] = {}
        for fam_name, fam_data in data.get("synthetic_ground_truth_families", {}).items():
            self.synthetic_families[fam_name] = list(fam_data.get("members", []))
            for m in self.synthetic_families[fam_name]:
                self.concept_to_family.setdefault(m, fam_name)

    def family_of(self, concept: str) -> str | None:
        """Return the family of a concept, or None if unknown."""
        return self.concept_to_family.get(concept)

    def family_assignments_for_concepts(self, concepts: list[str]) -> dict[str, str]:
        """Family map for a subset of concepts. Unknown concepts get
        their concept name as singleton family."""
        out = {}
        for c in concepts:
            f = self.concept_to_family.get(c)
            if f is None:
                out[c] = f"{c}__unknown_family"
            else:
                out[c] = f
        return out

    def validate_claim_taxonomy(self, claim_concepts: list[str]) -> list[str]:
        """Return list of unknown concepts for the user to fix.

        rdv refuses to validate a claim if any concept is unknown to the
        loaded taxonomy. This prevents post-hoc family assignment.
        """
        unknown = [c for c in claim_concepts if c not in self.concept_to_family]
        return unknown


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Load a taxonomy YAML file. Raises TaxonomyError if malformed."""
    path = Path(path)
    if not path.exists():
        raise TaxonomyError(f"Taxonomy file not found: {path}")
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise TaxonomyError(f"Taxonomy file at {path} did not parse as a dict.")
    if "taxonomy_version" not in data:
        raise TaxonomyError(f"Taxonomy at {path} missing 'taxonomy_version' field.")
    return Taxonomy(data, source_path=path)


# Module-level default taxonomy (lazy-loaded)
_DEFAULT_TAXONOMY: Taxonomy | None = None
_DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent.parent.parent.parent / "paper" / "taxonomy_v0.1.yaml"


def get_default_taxonomy() -> Taxonomy:
    """Lazy-load the bundled v0.1 taxonomy."""
    global _DEFAULT_TAXONOMY
    if _DEFAULT_TAXONOMY is None:
        # Look in several plausible locations
        candidates = [
            _DEFAULT_TAXONOMY_PATH,
            Path("paper/taxonomy_v0.1.yaml"),
            Path(__file__).resolve().parent.parent.parent.parent.parent.parent.parent
                / "paper" / "taxonomy_v0.1.yaml",
        ]
        for cand in candidates:
            if Path(cand).exists():
                _DEFAULT_TAXONOMY = load_taxonomy(cand)
                return _DEFAULT_TAXONOMY
        raise TaxonomyError(
            "Default taxonomy file not found in any of: " + str(candidates) +
            ". Use load_taxonomy() with an explicit path."
        )
    return _DEFAULT_TAXONOMY
