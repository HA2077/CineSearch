"""Controlled query expansion from the cinema & plot synonym thesaurus.

The thesaurus in ``data/synonyms.json`` maps a plot word a user would type to
the words a synopsis would use ("meth" -> "methamphetamine", "drug", "cartel").
Expansion closes that vocabulary gap without letting the query drift: every
original stem keeps weight ``1.0`` and every synonym is added at a decayed
weight, so an original term always outweighs any single synonym. Three synonyms
can still add up past one original term, so the thesaurus leaves out words that
appear all over the catalog: a synonym carried by a fifth of the entries cannot
tell films apart.

Keys and values are both normalised with :func:`src.preprocessing.preprocess_text`
on load, so a lookup can never miss because the JSON stores a raw word while the
query holds a stem. The thesaurus is read once per process through
:func:`load_thesaurus` and then served from a dict, which keeps a query's
expansion well inside the 1 ms budget.

The module is deliberately free of scoring logic: it returns a mapping of
``{stem: weight}`` and knows nothing about BM25, TF-IDF or the GUI. Wiring those
weights into a ranking setup belongs to the ranking code (issue #8).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from src.preprocessing import preprocess_text
from src.resources import get_resource_path

SYNONYMS_PATH = "data/synonyms.json"
SYNONYM_WEIGHT = 0.45
MAX_SYNONYMS_PER_TERM = 3


def _single_stem(term: Any) -> str | None:
    """Return the one stem of ``term``, or ``None`` when it is not one term.

    A thesaurus entry has to be reachable from a single query stem, so a raw
    word that preprocesses to zero stems (a stopword, punctuation) or to more
    than one stem (a phrase) cannot be a key or a value.

    Args:
        term: Raw word from the thesaurus, of any type.

    Returns:
        The single stem, or ``None`` when ``term`` does not produce exactly one.
    """
    if not isinstance(term, str):
        return None
    stems = preprocess_text(term)
    return stems[0] if len(stems) == 1 else None


@lru_cache(maxsize=4)
def _read_thesaurus(path: str) -> dict[str, tuple[str, ...]]:
    """Load, normalise and cache the thesaurus stored at ``path``.

    Args:
        path: Absolute path of the thesaurus file.

    Returns:
        Mapping of stem to a tuple of distinct synonym stems. Empty when the
        file is missing or not a JSON object, so a broken or absent thesaurus
        degrades to "no expansion" instead of breaking a search.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}

    thesaurus: dict[str, tuple[str, ...]] = {}
    for key, values in raw.items():
        stem = _single_stem(key)
        if stem is None:
            continue
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            continue
        synonyms: list[str] = []
        for value in values:
            synonym = _single_stem(value)
            if synonym and synonym != stem and synonym not in synonyms:
                synonyms.append(synonym)
        if synonyms:
            thesaurus[stem] = tuple(synonyms)
    return thesaurus


def load_thesaurus(path: str | None = None) -> dict[str, tuple[str, ...]]:
    """Return the normalised thesaurus, reading it on first use.

    Args:
        path: Thesaurus file to read; ``data/synonyms.json`` when omitted.

    Returns:
        Mapping of stem to its synonym stems.
    """
    resolved = path if path is not None else get_resource_path(SYNONYMS_PATH)
    return _read_thesaurus(resolved)


def clear_cache() -> None:
    """Drop the cached thesaurus so the next call re-reads the file.

    Args:
        None.

    Returns:
        None.
    """
    _read_thesaurus.cache_clear()


def expand_query(
    stemmed_tokens: list[str],
    max_synonyms_per_term: int = MAX_SYNONYMS_PER_TERM,
    synonym_weight: float = SYNONYM_WEIGHT,
) -> dict[str, float]:
    """Map a query's stems to weights, adding thesaurus synonyms at a decay.

    Original stems are always present at ``1.0``. Each original term may add at
    most ``max_synonyms_per_term`` synonyms, in the order the thesaurus lists
    them, at ``synonym_weight``. A stem that is already an original query term
    keeps ``1.0`` even when another term lists it as a synonym, so an explicit
    user word is never downgraded. Repeated input tokens are collapsed, and
    synonyms are only ever looked up for the user's own terms, never for another
    synonym, so an expansion cannot fan out into a second generation.

    Args:
        stemmed_tokens: Query stems from the preprocessing pipeline.
        max_synonyms_per_term: Cap on synonyms added per original term; ``0``
            or less disables expansion.
        synonym_weight: Weight given to every expanded stem.

    Returns:
        Mapping of stem to query weight, originals first in input order.
    """
    weights: dict[str, float] = {}
    if not isinstance(stemmed_tokens, list):
        return weights
    originals = [token for token in stemmed_tokens if isinstance(token, str) and token]
    for token in originals:
        weights[token] = 1.0
    if max_synonyms_per_term <= 0:
        return weights

    thesaurus = load_thesaurus()
    for token in dict.fromkeys(originals):
        added = 0
        for synonym in thesaurus.get(token, ()):
            if added >= max_synonyms_per_term:
                break
            if synonym in weights:
                continue
            weights[synonym] = synonym_weight
            added += 1
    return weights
