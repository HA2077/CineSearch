"""Deterministic text preprocessing shared by indexing and querying.

The same pipeline must run on catalog fields at index time and on user
queries at search time. Any divergence here silently changes which terms
match, so this module has no configuration and no optional stages.

Everything is offline: the stopword list is embedded and the Snowball
stemmer ships with the ``snowballstemmer`` package. Nothing is downloaded
at runtime. Irregular past forms are canonicalised before stemming because
Snowball leaves forms such as "stole" untouched.
"""

from __future__ import annotations

import re
from typing import Any

import snowballstemmer

_TOKEN_PATTERN = re.compile(r"[^\W_]{2,}")

STOPWORDS: frozenset[str] = frozenset(
    """
    me my myself we our ours ourselves you your yours yourself yourselves
    he him his himself she her hers herself it its itself they them their
    theirs themselves what which who whom this that these those am is are
    was were be been being have has had having do does did doing an the and
    but if or because as until while of at by for with about against
    between into through during before after above below to from up down in
    out on off over under again further then once here there when where why
    how all any both each few more most other some such no nor not only own
    same so than too very can will just don should now ll re ve ma ain aren
    couldn didn doesn hadn hasn haven isn mightn mustn needn shan shouldn
    wasn weren wouldn
    """.split()
)

_STEMMER = snowballstemmer.stemmer("english")

_IRREGULAR_STEMS: dict[str, str] = {
    "stole": "steal",
    "stolen": "steal",
    "ran": "run",
    "went": "go",
    "gone": "go",
    "took": "take",
    "taken": "take",
    "gave": "give",
    "given": "give",
    "made": "make",
    "came": "come",
    "knew": "know",
    "known": "know",
    "got": "get",
    "gotten": "get",
    "told": "tell",
    "became": "become",
    "felt": "feel",
    "brought": "bring",
    "began": "begin",
    "begun": "begin",
    "kept": "keep",
    "held": "hold",
    "wrote": "write",
    "written": "write",
    "stood": "stand",
    "heard": "hear",
    "meant": "mean",
    "met": "meet",
    "paid": "pay",
    "sat": "sit",
    "spoke": "speak",
    "spoken": "speak",
    "grew": "grow",
    "grown": "grow",
    "lost": "lose",
    "fell": "fall",
    "fallen": "fall",
    "sent": "send",
    "built": "build",
    "drew": "draw",
    "drawn": "draw",
    "broke": "break",
    "broken": "break",
    "spent": "spend",
    "drove": "drive",
    "driven": "drive",
    "bought": "buy",
    "wore": "wear",
    "worn": "wear",
    "chose": "choose",
    "chosen": "choose",
    "ate": "eat",
    "eaten": "eat",
    "threw": "throw",
    "thrown": "throw",
    "caught": "catch",
    "dealt": "deal",
    "fought": "fight",
    "hid": "hide",
    "hidden": "hide",
    "fled": "flee",
    "slept": "sleep",
    "taught": "teach",
    "sold": "sell",
    "sought": "seek",
    "dying": "die",
}


def tokenize(text: str | None) -> list[str]:
    """Lowercase ``text`` and return Unicode alphanumeric tokens of 2+ characters.

    Underscores act as separators. Non-string input, including ``None``,
    yields no tokens so an empty field never breaks a search.

    Args:
        text: Raw field value or user query, optionally ``None``.

    Returns:
        Lowercased tokens in their original order.
    """
    if not isinstance(text, str):
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop tokens found in the embedded English stopword set.

    Args:
        tokens: Tokens produced by :func:`tokenize`, optionally ``None``.

    Returns:
        Content tokens in their original order, or an empty list for
        non-list input.
    """
    if not isinstance(tokens, list):
        return []
    return [token for token in tokens if token not in STOPWORDS]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Canonicalise irregular past forms, then apply Snowball English stemming.

    Args:
        tokens: Filtered tokens, optionally ``None``.

    Returns:
        Stemmed tokens in their original order, or an empty list for
        non-list input.
    """
    if not isinstance(tokens, list):
        return []
    normalised = [_IRREGULAR_STEMS.get(token, token) for token in tokens]
    return _STEMMER.stemWords(normalised)


def preprocess_text(text: str | None) -> list[str]:
    """Run the full pipeline: tokenize, drop stopwords, stem.

    Args:
        text: Raw field value or user query, optionally ``None``.

    Returns:
        Stemmed content tokens, or an empty list for non-string input.
    """
    return stem_tokens(remove_stopwords(tokenize(text)))


def preprocess_with_trace(text: str | None) -> dict[str, Any]:
    """Return every pipeline stage for the GUI explainability drawer.

    ``raw`` becomes an empty string for non-string input so the trace stays
    JSON-serialisable.

    Args:
        text: Raw field value or user query, optionally ``None``.

    Returns:
        Mapping with ``raw``, ``tokens``, ``filtered`` and ``stems`` keys.
    """
    raw = text if isinstance(text, str) else ""
    tokens = tokenize(raw)
    filtered = remove_stopwords(tokens)
    stems = stem_tokens(filtered)
    return {
        "raw": raw,
        "tokens": tokens,
        "filtered": filtered,
        "stems": stems,
    }
