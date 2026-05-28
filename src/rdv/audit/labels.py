"""Built-in concept label functions registry.

Each label function takes a token string and returns 0/1.
Claims reference these by name in the YAML; or supply a custom function
via the Python API.
"""
from __future__ import annotations
from typing import Callable

SING_SUBJ = {"he", "she", "it", "this", "that", "i", "He", "She", "It", "This", "That", "I"}
PLUR_SUBJ = {"they", "we", "you", "these", "those", "They", "We", "You", "These", "Those"}
MALE_PRONOUNS = {"he", "him", "his", "He", "Him", "His"}
FEMALE_PRONOUNS = {"she", "her", "hers", "She", "Her", "Hers"}
NEUTRAL_PRONOUNS = {"they", "them", "their", "theirs", "They", "Them", "Their", "Theirs"}
MODAL_VERBS = {"will", "can", "would", "could", "should", "must", "may", "might",
               "Will", "Can", "Would", "Could", "Should", "Must", "May", "Might"}
DEMONSTRATIVES = {"this", "that", "these", "those",
                  "This", "That", "These", "Those"}
POSSESSIVES = {"my", "your", "his", "her", "our", "their",
               "My", "Your", "His", "Her", "Our", "Their"}
WH_PRONOUNS = {"who", "whom", "whose", "which", "what",
               "Who", "Whom", "Whose", "Which", "What"}
SUBJECT_PRONOUNS = {"he", "she", "it", "they", "we", "i", "you",
                    "He", "She", "It", "They", "We", "I", "You"}
OBJECT_PRONOUNS = {"him", "her", "them", "us", "me",
                   "Him", "Her", "Them", "Us", "Me"}

VOWELS = set("aeiouAEIOU")


def _eq(tok, target):
    if not tok or not isinstance(tok, str): return 0
    return 1 if tok.strip().lower() == target else 0


def _in_set(s):
    def fn(tok):
        if not tok or not isinstance(tok, str): return 0
        return 1 if tok.strip() in s else 0
    return fn


REGISTERED_LABELS: dict[str, Callable[[str], int]] = {
    # Lexical
    "exact_the":             lambda t: _eq(t, "the"),
    "exact_of":              lambda t: _eq(t, "of"),
    "exact_and":             lambda t: _eq(t, "and"),
    # Subject/agreement
    "singular_subj":         _in_set(SING_SUBJ),
    "plural_subj":           _in_set(PLUR_SUBJ),
    "singular_subject_verb_agreement": _in_set(SING_SUBJ),   # alias for SFC-style naming
    "plural_subject_verb_agreement":   _in_set(PLUR_SUBJ),
    # Pronoun types
    "male_pronoun":          _in_set(MALE_PRONOUNS),
    "female_pronoun":        _in_set(FEMALE_PRONOUNS),
    "neutral_pronoun":       _in_set(NEUTRAL_PRONOUNS),
    "subject_pronoun":       _in_set(SUBJECT_PRONOUNS),
    "object_pronoun":        _in_set(OBJECT_PRONOUNS),
    "possessive":            _in_set(POSSESSIVES),
    "possessive_pronoun":    _in_set(POSSESSIVES),
    "demonstrative":         _in_set(DEMONSTRATIVES),
    "wh_pronoun":            _in_set(WH_PRONOUNS),
    "modal_verb":            _in_set(MODAL_VERBS),
    # Token features
    "capitalized":           lambda t: 1 if bool(t.strip()) and t.strip()[0].isupper() else 0,
    "digit":                 lambda t: 1 if any(c.isdigit() for c in t) else 0,
    "punctuation":           lambda t: 1 if bool(t.strip()) and all(not c.isalnum() for c in t.strip()) else 0,
    "single_char":           lambda t: 1 if len(t.strip()) == 1 else 0,
    "alphanumeric":          lambda t: 1 if bool(t.strip()) and t.strip().isalnum() else 0,
    "ends_with_period":      lambda t: 1 if t.strip().endswith(".") else 0,
    "length_gt_5":           lambda t: 1 if len(t.strip()) > 5 else 0,
    "contains_apostrophe":   lambda t: 1 if "'" in t else 0,
    "starts_with_vowel":     lambda t: 1 if bool(t.lstrip()) and t.lstrip()[0] in VOWELS else 0,
    "ends_with_ing":         lambda t: 1 if t.strip().lower().endswith("ing") else 0,
    "ends_with_ed":          lambda t: 1 if t.strip().lower().endswith("ed") else 0,
    "ends_with_ly":          lambda t: 1 if t.strip().lower().endswith("ly") else 0,
    "ends_with_s":           lambda t: 1 if (t.strip().lower().endswith("s") and not t.strip().lower().endswith("ss")) else 0,
    "has_internal_upper":    lambda t: 1 if (len(t.lstrip()) > 1 and any(c.isupper() for c in t.lstrip()[1:])) else 0,
    "starts_with_lower":     lambda t: 1 if (t.lstrip() and t.lstrip()[0].islower()) else 0,
    "starts_with_consonant": lambda t: 1 if (t.lstrip() and t.lstrip()[0].isalpha() and t.lstrip()[0] not in VOWELS) else 0,
    "is_pure_alphabetic":    lambda t: 1 if (t.strip() and t.strip().isalpha()) else 0,
    "starts_with_space":     lambda t: 1 if (len(t) > 0 and t[0] == " ") else 0,
}


def get_label_fn(name: str) -> Callable[[str], int]:
    """Look up a registered label fn by name. Raises KeyError if unknown."""
    if name not in REGISTERED_LABELS:
        raise KeyError(
            f"Unknown concept label: {name!r}. Registered labels: "
            f"{sorted(REGISTERED_LABELS.keys())}"
        )
    return REGISTERED_LABELS[name]
