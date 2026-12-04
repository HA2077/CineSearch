"""Deterministic text preprocessing shared by indexing and querying.

The same pipeline must run on catalog fields at index time and on user
queries at search time. Any divergence here silently changes which terms
match, so this module has no configuration and no optional stages.

Everything is offline: the stopword list is embedded and the Snowball
stemmer ships with the ``snowballstemmer`` package. Nothing is downloaded
at runtime.
"""

from __future__ import annotations

import re
from typing import Any

import snowballstemmer

# Tokenizer contract: lowercase the input, then take alphanumeric runs of at
# least two characters. The lowercasing happens before the match so the
# character class can stay ASCII-only.
_TOKEN_PATTERN = re.compile(r"\b[a-z0-9]{2,}\b")

# NLTK's standard English stopword list, embedded so a missing corpus download
# can never change indexing results. It is kept verbatim for provenance even
# though the tokenizer has already split the apostrophe forms: the fragments
# (``don``, ``ve``, ``re``) are the entries that actually match at runtime.
STOPWORDS: frozenset[str] = frozenset(
    """
    i me my myself i'd i'll i'm i've we we'd we'll we're we've our ours
    ourselves you you'd you'll you're you've your yours yourself yourselves he
    he'd he'll he's him his himself she she'd she'll she's her hers herself it
    it'd it'll it's its itself they they'd they'll they're they've them their
    theirs themselves what which who whom this that that'll these those am is
    are was were be been being have has had having do does did doing a an the
    and but if or because as until while of at by for with about against
    between into through during before after above below to from up down in out
    on off over under again further then once here there when where why how all
    any both each few more most other some such no nor not only own same so
    than too very s t can will just don don't should should've now d ll m o re
    ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't
    hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn
    needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't
    wouldn wouldn't
    """.split()  # noqa: SIM905 - grouped text is easier to audit than 198 literals
)

_STEMMER = snowballstemmer.stemmer("english")

# Snowball conflates regular inflections ("stealing" -> "steal", "steals" ->
# "steal") but leaves irregular past forms untouched ("stole" stays "stole")
# and turns "dying" into "dy". Plot descriptions swap tense constantly, so
# high-frequency irregular forms and that quirk are canonicalised before
# stemming. Ambiguous forms that are just as often nouns are deliberately
# absent ("saw", "left", "found", "rose", "shot").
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
    """Lowercase ``text`` and return alphanumeric tokens of 2+ characters.

    ``None`` and other non-string values return ``[]``. The catalog and the
    GUI both feed this function, and neither is allowed to crash a search
    because a field or query box was empty.
    """
    if not isinstance(text, str):
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Return ``tokens`` without entries in :data:`STOPWORDS`."""
    return [token for token in tokens if token not in STOPWORDS]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Canonicalise irregular forms, then apply Snowball English stemming."""
    normalised = [_IRREGULAR_STEMS.get(token, token) for token in tokens]
    return _STEMMER.stemWords(normalised)


def preprocess_text(text: str | None) -> list[str]:
    """Run the full pipeline: tokenize, drop stopwords, stem."""
    return stem_tokens(remove_stopwords(tokenize(text)))


def preprocess_with_trace(text: str | None) -> dict[str, Any]:
    """Return every pipeline stage for the GUI's explainability drawer.

    Keys are ``raw``, ``tokens``, ``filtered`` and ``stems``. ``raw`` is the
    original string (an empty string for ``None``) so the trace is always
    JSON-serialisable for the demo panel.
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
