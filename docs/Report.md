# CineSearch: Offline Ranked Information Retrieval System for Movies & TV Series

**Course:** Information Retrieval (IR)

**Team Members:**

* Hassan Ahmed
* Mahmoud Walid
* Ismail Hamada
* Omar Sabeha
* Youssef Walid
* Karim Ahmed
* Abdullah Essam

## 1. Project Aim

The primary objective of **CineSearch** is to solve the "tip-of-the-tongue" search problem in entertainment catalogs: users frequently remember the plot, theme, or setting of a movie or TV series, yet cannot recall its exact title. Traditional exact-keyword matching fails whenever a user's everyday phrasing diverges from the formal vocabulary used in official synopses.

To address this challenge, CineSearch aims to:

1. Build an **offline, fast, field-aware inverted index** over a curated catalog of **1,999** Hollywood/International and Egyptian movies and TV series.
2. Implement and compare two foundational Information Retrieval paradigms covered in the course: the **Vector Space Model (TF-IDF + Cosine Similarity)** and the **Probabilistic Retrieval Model (Okapi BM25 / BM25F)**.
3. Bridge vocabulary mismatches through **deterministic NLP preprocessing** (Unicode tokenization, stopword removal, irregular past-form canonicalization, and Snowball stemming), **decayed domain synonym expansion**, and **field-level importance weighting** (`title`, `keywords`, `genres`, `overview`).
4. Empirically benchmark retrieval effectiveness across controlled experimental setups using standard IR metrics: **Precision@5 (P@5)**, **Precision@10 (P@10)**, and **Recall@10 (R@10)**.
5. Deliver a self-contained, user-friendly Windows desktop application (`CineSearch.exe`) that exposes the underlying retrieval mechanics transparently during live evaluation.

## 2. Project Scope

### Boundaries & Dataset Coverage

* **Catalog Size & Mix:** **1,999** curated titles combining globally recognized Hollywood/International movies and TV series (e.g., *Breaking Bad*, *Inception*) with classic and contemporary Egyptian productions (e.g., *El-Feel El-Azraq*, *El-Kabeer Awi*, *Sabe' Gar*).
* **Language & Metadata:** All indexed entries use English titles, genres, plot keywords, and plot overviews stored locally in `data/catalog.json` (~1.29 MB).
* **Offline Execution:** Zero runtime internet access, external API calls, or dynamic corpus downloads. Both the serialized index (`index.pkl`, ~2.20 MB) and UI assets are bundled directly into the standalone executable.

### Core Functionalities

* **Dual Scoring Engines:** Switch live between **BM25 / BM25F** (`bm25`) and **TF-IDF + Cosine Similarity** (`tfidf`).
* **Three Experimental Modes:**
  1. *Setup 1 — Baseline (`baseline`):* Raw stemmed query terms with no expansion and equal field weights ($w_f = 1.0$), using standard Okapi BM25 or unweighted TF-IDF Cosine.
  2. *Setup 2 — Synonym Expansion (`expansion`):* Augments original query stems ($1.0$) with cached thesaurus synonyms from `data/synonyms.json` at a decayed weight ($0.45$), keeping equal field weights ($w_f = 1.0$).
  3. *Setup 3 — Field Weighting + Expansion (`weighted_expansion`):* Combines decayed synonym expansion with boosted field multipliers ($w_{\text{title}} = 2.5$, $w_{\text{keywords}} = 2.0$, $w_{\text{genres}} = 1.5$, $w_{\text{overview}} = 1.0$), switching probabilistic scoring to **BM25F** and vector scoring to **weighted TF-IDF Cosine**.
* **Search Transparency & Filtering:** Displays live query tokenization/filtering/stemming/expansion traces, per-field hit breakdowns, numeric relevance scores, and region filters (`All`, `International`, `Egyptian`) applied prior to `top_k` truncation.
* **Automated Benchmarking & Verification:** Includes an automated evaluation harness (`src/evaluate.py`), bundle integrity self-checks (`src/selfcheck.py`, `packaging/verify_bundle.py`), a full `pytest` unit/integration suite (`tests/`), and GitHub Actions CI/CD (`.github/workflows/windows-exe.yml`) for building `CineSearch.exe`.

## 3. Project Components

The repository (`ha2077/cinesearch`) is modularized into five functional layers:

### A. Data & Ground-Truth Layer (`data/`)

* `data/catalog.json`: Standardized JSON catalog of 1,999 records containing `id`, `title`, `type` (`Movie`/`Series`), `region` (`International`/`Egyptian`), `year`, `genres`, `keywords`, and `overview`.
* `data/synonyms.json`: Domain-specific cinema and plot concept thesaurus mapping colloquial user terms (e.g., `meth`, `driver`, `cop`, `ghost`) to formal synopsis equivalents.
* `data/qrels.json`: Benchmark query set of 25 queries (10 direct, 10 vocabulary-mismatch, and 5 Egyptian) paired with human-judged primary relevant `doc_id` ground truth.

### B. Core IR & Retrieval Engine (`src/`)

* `src/preprocessing.py`: Deterministic Unicode regex tokenization, embedded English stopword filtering, irregular past/participle verb canonicalization, Snowball stemming, and trace generation (`preprocess_with_trace`).
* `src/indexer.py`: Offline inverted index builder that parses `data/catalog.json`, computes per-field term frequencies, document frequencies ($\text{df}$), smoothed BM25 IDF (`idf`) and TF-IDF IDF (`idf_tfidf`), non-empty average field lengths, and L2 document vector norms (`equal` and `weighted`), serializing the result to `index.pkl`.
* `src/expander.py`: Controlled query expansion engine that loads and caches `data/synonyms.json` via `lru_cache`, normalizes single-stem entries through `preprocess_text`, caps expansion fan-out (`MAX_SYNONYMS_PER_TERM = 3`), and assigns decayed weights (`SYNONYM_WEIGHT = 0.45`) without second-generation fan-out.
* `src/rankers.py`: Retrieval engine (`SearchEngine`) implementing Okapi BM25, BM25F, unweighted TF-IDF Cosine, and field-weighted TF-IDF Cosine across all three experimental modes, returning ranked documents with `matched_terms` and per-field `field_hits`.
* `src/resources.py`: PyInstaller-compatible path resolver (`sys._MEIPASS`) ensuring seamless access to `index.pkl` and `data/*.json` both during local development and inside the frozen `.exe`.

### C. Desktop Graphical User Interface (`src/app.py`)

* Built with **CustomTkinter** using a layered dark-gray theme (`#1E1F22` base, `#2B2D31` elevated cards) and strict `.grid()` layout geometry.
* Provides a search input bar, model selector (`BM25` vs. `TF-IDF Cosine`), experiment setup selector (`Setup 1`–`3`), region filter, live preprocessing inspection bar, and scrollable result cards with recursive mouse-wheel binding.

### D. Evaluation, Verification & Automated Testing (`src/evaluate.py`, `src/selfcheck.py`, `tests/`)

* `src/evaluate.py`: Executes all 25 benchmark queries in `data/qrels.json` across every model and setup, computing **Precision@5 (P@5)**, **Precision@10 (P@10)**, and **Recall@10 (R@10)**, and writing detailed results to `docs/evaluation_results.md`.
* `src/selfcheck.py`: Runtime diagnostic module verifying resource loading, index integrity, and end-to-end search behavior inside packaged builds.
* `tests/`: Comprehensive `pytest` suite (`test_preprocessing.py`, `test_indexer.py`, `test_expander.py`, `test_rankers.py`, `test_evaluate.py`, `test_app.py`, `test_resources.py`, `test_packaging.py`, `test_selfcheck.py`).

### E. Packaging & CI/CD Pipeline (`CineSearch.spec`, `packaging/`, `.github/workflows/`)

* `CineSearch.spec` & `packaging/hooks/hook-customtkinter.py`: Configures PyInstaller to bundle `index.pkl`, `data/`, and CustomTkinter theme assets into a single Windows executable (`CineSearch.exe`).
* `packaging/verify_bundle.py` & `.github/workflows/windows-exe.yml`: Automates Windows `.exe` compilation and smoke-testing on GitHub Actions.

## 4. Tools and Technologies

| Category | Tool / Library | Role in CineSearch |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core implementation across indexing, ranking, evaluation, and GUI |
| **NLP & Stemming** | `snowballstemmer`, `re` | Deterministic Unicode tokenization, irregular verb mapping, and Porter2 (Snowball) stemming |
| **Data Structures & Math** | `math`, `pickle`, `json`, `collections`, `functools` | Inverted index postings, logarithmic TF-IDF/BM25/BM25F scoring, binary serialization, LRU caching |
| **Desktop GUI** | `customtkinter` | Modern dark-mode desktop interface, grid layout, scrollable result cards |
| **Testing & QA** | `pytest` | Automated unit, integration, and bundle verification test suite (9 test modules) |
| **Packaging & CI/CD** | `PyInstaller`, GitHub Actions | Standalone single-file Windows `.exe` build (`CineSearch.spec`) and automated verification |
| **Version Control** | Git & GitHub | Collaborative development, issue tracking, and automated workflow execution |

## 5. Source Code

Below are the core implementations representing the preprocessing pipeline, field-aware inverted index, controlled query expansion, and dual TF-IDF / BM25 / BM25F retrieval engine.

### 5.1 Deterministic Text Preprocessing (`src/preprocessing.py`)

```python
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
    if not isinstance(text, str):
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    if not isinstance(tokens, list):
        return []
    return [token for token in tokens if token not in STOPWORDS]


def stem_tokens(tokens: list[str]) -> list[str]:
    if not isinstance(tokens, list):
        return []
    normalised = [_IRREGULAR_STEMS.get(token, token) for token in tokens]
    return _STEMMER.stemWords(normalised)


def preprocess_text(text: str | None) -> list[str]:
    return stem_tokens(remove_stopwords(tokenize(text)))


def preprocess_with_trace(text: str | None) -> dict[str, Any]:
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
```

### 5.2 Field-Aware Inverted Index Builder (`src/indexer.py`)

```python
from __future__ import annotations

import json
import math
import pickle
import time
from collections import Counter
from typing import Any

from src.preprocessing import preprocess_text
from src.resources import get_resource_path

FIELDS = ("title", "keywords", "genres", "overview")
WEIGHTED_FIELDS = {"title": 2.5, "keywords": 2.0, "genres": 1.5, "overview": 1.0}
NORM_FLOOR = 1e-12


def build_index(documents: list[dict[str, Any]]) -> dict[str, Any]:
    num_docs = len(documents)
    postings: dict[str, dict[int, dict[str, int]]] = {}
    field_lengths: dict[int, dict[str, int]] = {}

    for document in documents:
        doc_id = document["id"]
        texts = {
            "title": document["title"],
            "keywords": " ".join(document["keywords"]),
            "genres": " ".join(document["genres"]),
            "overview": document["overview"],
        }
        lengths: dict[str, int] = {}
        for field in FIELDS:
            counts = Counter(preprocess_text(texts[field]))
            lengths[field] = sum(counts.values())
            for term, tf in counts.items():
                entry = postings.setdefault(term, {}).setdefault(
                    doc_id, dict.fromkeys(FIELDS, 0)
                )
                entry[field] = tf
        field_lengths[doc_id] = lengths

    df = {term: len(doc_map) for term, doc_map in postings.items()}
    idf = {
        term: math.log((num_docs - count + 0.5) / (count + 0.5) + 1)
        for term, count in df.items()
    }
    idf_tfidf = {
        term: math.log(num_docs / count) for term, count in df.items()
    }

    avg_field_lengths: dict[str, float] = {}
    for field in FIELDS:
        lengths = [entry[field] for entry in field_lengths.values() if entry[field]]
        avg_field_lengths[field] = (
            max(sum(lengths) / len(lengths), 1.0) if lengths else 1.0
        )

    equal_norms = dict.fromkeys(field_lengths, 0.0)
    weighted_norms = dict.fromkeys(field_lengths, 0.0)
    for term, doc_map in postings.items():
        cosine_idf = idf_tfidf[term]
        for doc_id, per_field in doc_map.items():
            equal_tf = sum(per_field.values())
            weighted_tf = sum(
                WEIGHTED_FIELDS[field] * per_field[field] for field in FIELDS
            )
            equal_norms[doc_id] += (
                cosine_idf * (1 + math.log(equal_tf))
            ) ** 2
            weighted_norms[doc_id] += (
                cosine_idf * (1 + math.log(weighted_tf))
            ) ** 2
    doc_norms = {
        "equal": {
            doc_id: max(math.sqrt(norm), NORM_FLOOR)
            for doc_id, norm in equal_norms.items()
        },
        "weighted": {
            doc_id: max(math.sqrt(norm), NORM_FLOOR)
            for doc_id, norm in weighted_norms.items()
        },
    }

    return {
        "num_docs": num_docs,
        "postings": postings,
        "df": df,
        "idf": idf,
        "idf_tfidf": idf_tfidf,
        "field_lengths": field_lengths,
        "avg_field_lengths": avg_field_lengths,
        "doc_norms": doc_norms,
    }


def main() -> None:
    started = time.perf_counter()
    with open(get_resource_path("data/catalog.json"), encoding="utf-8") as handle:
        documents = json.load(handle)
    index = build_index(documents)
    with open(get_resource_path("index.pkl"), "wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    elapsed = time.perf_counter() - started
    print(
        f"Indexed {index['num_docs']} documents, "
        f"{len(index['postings'])} terms in {elapsed:.2f}s"
    )
```

### 5.3 Controlled Query Expansion (`src/expander.py`)

```python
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
    if not isinstance(term, str):
        return None
    stems = preprocess_text(term)
    return stems[0] if len(stems) == 1 else None


@lru_cache(maxsize=4)
def _read_thesaurus(path: str) -> dict[str, tuple[str, ...]]:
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
    resolved = path if path is not None else get_resource_path(SYNONYMS_PATH)
    return _read_thesaurus(resolved)


def clear_cache() -> None:
    _read_thesaurus.cache_clear()


def expand_query(
    stemmed_tokens: list[str],
    max_synonyms_per_term: int = MAX_SYNONYMS_PER_TERM,
    synonym_weight: float = SYNONYM_WEIGHT,
) -> dict[str, float]:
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
```

### 5.4 Dual Retrieval Engine: TF-IDF Cosine & BM25 / BM25F (`src/rankers.py`)

```python
from __future__ import annotations

import json
import math
import pickle
from typing import Any

from src.expander import expand_query
from src.indexer import FIELDS, WEIGHTED_FIELDS
from src.preprocessing import preprocess_with_trace
from src.resources import get_resource_path

K1 = 1.5
B = 0.75
FIELD_WEIGHTS: dict[str, float] = dict(WEIGHTED_FIELDS)
MODES = ("baseline", "expansion", "weighted_expansion")
MODELS = ("bm25", "tfidf")


class SearchEngine:
    def __init__(
        self,
        index: dict[str, Any] | None = None,
        documents: list[dict[str, Any]] | None = None,
    ) -> None:
        if index is None:
            with open(get_resource_path("index.pkl"), "rb") as handle:
                index = pickle.load(handle)
        if documents is None:
            with open(
                get_resource_path("data/catalog.json"), encoding="utf-8"
            ) as handle:
                documents = json.load(handle)
        self.index = index
        self.documents = {document["id"]: dict(document) for document in documents}

    def search(
        self,
        query: str,
        model: str = "bm25",
        mode: str = "baseline",
        top_k: int = 10,
        region: str | None = None,
    ) -> dict[str, Any]:
        if model not in MODELS:
            raise ValueError(f"unknown model: {model}")
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")

        trace = preprocess_with_trace(query)
        stems = list(dict.fromkeys(trace["stems"]))
        if mode == "baseline":
            weights = {stem: 1.0 for stem in stems}
        else:
            weights = expand_query(stems)
        trace["expanded_terms"] = [
            stem for stem, weight in weights.items() if weight < 1.0
        ]
        trace["query_weights"] = dict(weights)

        terms = [term for term in weights if term in self.index["df"]]
        if not terms:
            return {"query_trace": trace, "results": []}

        postings = self.index["postings"]
        scores: dict[int, float] = {}
        matched: dict[int, set[str]] = {}
        field_hits: dict[int, dict[str, list[str]]] = {}
        for term in terms:
            for doc_id, per_field in postings[term].items():
                scores.setdefault(doc_id, 0.0)
                matched.setdefault(doc_id, set()).add(term)
                hits = field_hits.setdefault(doc_id, {field: [] for field in FIELDS})
                for field in FIELDS:
                    if per_field[field]:
                        hits[field].append(term)

        if model == "tfidf":
            if mode == "weighted_expansion":
                self._score_tfidf_weighted(terms, weights, scores)
            else:
                self._score_tfidf(terms, weights, scores)
        elif mode == "weighted_expansion":
            self._score_bm25f(terms, weights, scores)
        else:
            self._score_bm25(terms, weights, scores)

        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
        if region is not None:
            ranked = [
                doc_id
                for doc_id in ranked
                if self.documents[doc_id].get("region") == region
            ]
        results = []
        for doc_id in ranked[:top_k]:
            results.append(
                {
                    **self.documents[doc_id],
                    "doc_id": doc_id,
                    "score": round(scores[doc_id], 4),
                    "matched_terms": sorted(matched[doc_id]),
                    "field_hits": {
                        field: sorted(hits) for field, hits in field_hits[doc_id].items()
                    },
                }
            )
        return {"query_trace": trace, "results": results}

    def _score_tfidf(
        self,
        terms: list[str],
        weights: dict[str, float],
        scores: dict[int, float],
    ) -> None:
        idf = self.index["idf_tfidf"]
        norms = self.index["doc_norms"]["equal"]
        query_norm = math.sqrt(sum((weights[term] * idf[term]) ** 2 for term in terms))
        if query_norm == 0:
            return
        postings = self.index["postings"]
        for term in terms:
            term_weight = weights[term] * idf[term]
            for doc_id, per_field in postings[term].items():
                if doc_id not in scores:
                    continue
                tf = sum(per_field.values())
                scores[doc_id] += (
                    term_weight * (1 + math.log(tf)) / (norms[doc_id] * query_norm)
                )

    def _score_bm25(
        self,
        terms: list[str],
        weights: dict[str, float],
        scores: dict[int, float],
    ) -> None:
        avgdl = sum(self.index["avg_field_lengths"].values())
        field_lengths = self.index["field_lengths"]
        idf = self.index["idf"]
        postings = self.index["postings"]
        for term in terms:
            term_weight = weights[term] * idf[term]
            for doc_id, per_field in postings[term].items():
                if doc_id not in scores:
                    continue
                tf = sum(per_field.values())
                dl = sum(field_lengths[doc_id].values())
                denominator = tf + K1 * (1 - B + B * dl / avgdl)
                scores[doc_id] += term_weight * tf * (K1 + 1) / denominator

    def _score_tfidf_weighted(
        self,
        terms: list[str],
        weights: dict[str, float],
        scores: dict[int, float],
    ) -> None:
        idf = self.index["idf_tfidf"]
        norms = self.index["doc_norms"]["weighted"]
        query_norm = math.sqrt(sum((weights[term] * idf[term]) ** 2 for term in terms))
        if query_norm == 0:
            return
        postings = self.index["postings"]
        for term in terms:
            term_weight = weights[term] * idf[term]
            for doc_id, per_field in postings[term].items():
                if doc_id not in scores:
                    continue
                tf = sum(
                    FIELD_WEIGHTS[field] * per_field[field] for field in FIELDS
                )
                scores[doc_id] += (
                    term_weight * (1 + math.log(tf)) / (norms[doc_id] * query_norm)
                )

    def _score_bm25f(
        self,
        terms: list[str],
        weights: dict[str, float],
        scores: dict[int, float],
    ) -> None:
        avg_field_lengths = self.index["avg_field_lengths"]
        field_lengths = self.index["field_lengths"]
        idf = self.index["idf"]
        postings = self.index["postings"]
        for term in terms:
            term_weight = weights[term] * idf[term]
            for doc_id, per_field in postings[term].items():
                if doc_id not in scores:
                    continue
                lengths = field_lengths[doc_id]
                pseudo_tf = sum(
                    FIELD_WEIGHTS[field]
                    * per_field[field]
                    / (1 - B + B * lengths[field] / avg_field_lengths[field])
                    for field in FIELDS
                )
                scores[doc_id] += (
                    term_weight * pseudo_tf * (K1 + 1) / (pseudo_tf + K1)
                )
```

## 6. Code Explanation

### 1. Shared Deterministic Pipeline (`src/preprocessing.py`)

Both offline document indexing and online user queries invoke `preprocess_text()` (or `preprocess_with_trace()` for the UI explainability drawer). Lowercasing, Unicode regex tokenization (`[^\W_]{2,}`, treating underscores as separators), filtering against an embedded 153-word English stopword `frozenset`, canonicalizing 70+ irregular past/participle/gerund forms via `_IRREGULAR_STEMS` (so forms like `"stole"` and `"stolen"` map to `"steal"`, which Snowball otherwise leaves untouched), and applying Porter2 (`snowballstemmer`) ensure identical root stems at index and query time without runtime downloads.

### 2. Multi-Field Inverted Index (`src/indexer.py`)

Rather than flattening a movie into a single bag of words, `build_index()` tracks term frequencies separately across four structural fields: `title`, `keywords`, `genres`, and `overview`. It precomputes collection statistics—document frequencies ($\text{df}$), smoothed BM25 IDF (`idf`), TF-IDF IDF (`idf_tfidf`), per-document field lengths, non-empty average field lengths, and precomputed L2 document norms (`equal` and `weighted`, clamped at `NORM_FLOOR = 1e-12`)—and serializes the dictionary to `index.pkl` using `pickle.HIGHEST_PROTOCOL`.

### 3. Controlled Query Expansion (`src/expander.py`)

When users type colloquial or indirect concepts (such as *"meth"* instead of *"methamphetamine"*), `expand_query()` looks up deduplicated query stems in `data/synonyms.json` (cached in memory via `@lru_cache(maxsize=4)`). Both thesaurus keys and synonym values are normalized through `_single_stem()` on load so multi-word phrases and stopwords are excluded. Explicit user query terms always retain a weight of `1.0`, while inferred synonyms receive a decayed weight of `0.45` (`SYNONYM_WEIGHT`), are capped at 3 expansions per term (`MAX_SYNONYMS_PER_TERM`), and never trigger second-generation fan-out.

### 4. Vector-Space & Probabilistic Scoring (`src/rankers.py`)

`SearchEngine.search()` orchestrates preprocessing, query expansion, candidate scoring, deterministic tie-breaking (`(-scores[doc_id], doc_id)`), pre-truncation region filtering, and per-field match diagnostics across four scoring routines:

* **Unweighted & Weighted TF-IDF Cosine (`_score_tfidf`, `_score_tfidf_weighted`):** In Setups 1–2, raw term frequencies are summed across fields (`tf = sum(per_field.values())`), transformed sublinearly via $1 + \log(\text{tf})$, multiplied by `idf_tfidf`, and normalized by `doc_norms["equal"] * query_norm`. In Setup 3 (`weighted_expansion`), field term frequencies are scaled by `FIELD_WEIGHTS` (`title: 2.5`, `keywords: 2.0`, `genres: 1.5`, `overview: 1.0`) prior to logarithmic scaling and normalized by `doc_norms["weighted"] * query_norm`.
* **Okapi BM25 (`_score_bm25` — Setups 1 & 2):** Sums term frequencies across all four fields and normalizes against total document length (`dl`) and total average document length (`avgdl`) with $k_1 = 1.5$ and $b = 0.75$.
* **BM25F (`_score_bm25f` — Setup 3):** Weights each field's term frequency by `FIELD_WEIGHTS[field]` and normalizes each field independently by its own `avg_field_lengths[field]` before summing into a single `pseudo_tf` and applying non-linear $k_1$ saturation once.

### 5. Desktop GUI & Standalone Packaging (`src/app.py`, `src/resources.py`, `CineSearch.spec`)

`src/resources.py` resolves file paths dynamically via `sys._MEIPASS` when frozen by PyInstaller. `src/app.py` renders a layered dark-gray CustomTkinter interface using strict `.grid()` geometry, displaying live preprocessing traces and field-level hit breakdowns (`Title`, `Keywords`, `Genres`, `Overview`) on every result card. Automated tests in `tests/` and GitHub Actions workflows (`.github/workflows/windows-exe.yml`) continuously validate indexing accuracy, evaluation metrics, and `.exe` bundle integrity.

## 7. Experimental Evaluation & Conclusion

### Benchmark Results (`docs/evaluation_results.md`)

CineSearch was evaluated across **25 benchmark queries** (`10` direct, `10` vocabulary-mismatch, and `5` Egyptian) against the **1,999-document** catalog, with **1 primary relevant document per query** (yielding theoretical upper bounds of $\text{P@10} = 0.1000$, $\text{R@10} = 1.0000$, and $\text{P@5} = 0.2000$):

| Model | Setup | Macro P@10 | Macro R@10 | Macro P@5 | Direct P@10 | Mismatch P@10 | Egyptian P@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BM25** | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 | 0.1000 | 0.1000 | 0.1000 |
| **BM25** | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 | 0.1000 | 0.1000 | 0.1000 |
| **BM25F** | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 | 0.1000 | 0.1000 | 0.1000 |
| **TF-IDF** | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 | 0.1000 | 0.1000 | 0.1000 |
| **TF-IDF** | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 | 0.1000 | 0.1000 | 0.1000 |
| **TF-IDF** | Setup 3: Field Weighting + Expansion | 0.0960 | 0.9600 | 0.1920 | 0.1000 | 0.0900 | 0.1000 |

### Key Findings & Conclusion

* **100% Top-5 Retrieval with BM25 / BM25F:** Across all 25 direct, vocabulary-mismatch, and Egyptian queries, BM25 (Setups 1–2) and BM25F (Setup 3) achieved the maximum possible $\text{R@10} = 1.0000$ and $\text{P@5} = 0.2000$, placing every target movie or series within the top 5 results.
* **BM25F Robustness vs. Weighted TF-IDF Drift:** In Setup 3, combining synonym expansion with field multipliers caused weighted TF-IDF Cosine to miss one mismatch query (`Q12`: *"a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir"*), whereas BM25F's per-field length normalization and single non-linear saturation prevented field-boosted synonym noise from outranking the true match.
* **Self-Contained Offline Delivery:** Packaging the entire engine—including `index.pkl`, `catalog.json`, `synonyms.json`, an automated evaluation suite, and a responsive dark-mode CustomTkinter desktop GUI—into a standalone `CineSearch.exe` demonstrates that fast, explainable, offline search can be delivered with zero external runtime dependencies.

## 8. Future Work

1. **Hybrid Lexical + Dense Vector Search (Reciprocal Rank Fusion):** Pair the existing BM25F inverted index with dense neural sentence embeddings (e.g., `all-MiniLM-L6-v2` stored in FAISS or `sqlite-vec`) using Reciprocal Rank Fusion (RRF) to capture deep plot analogies beyond static synonym dictionaries while retaining BM25F's precision on exact titles and proper nouns.
2. **Bilingual Arabic & Franco-Arab Query Support:** Extend `src/preprocessing.py` with Arabic normalization (alef/yaa normalization, diacritic stripping, Arabic light stemming) and native Arabic synopses so users can search Egyptian movies and TV shows directly in Arabic script as well as English.
3. **Interactive Relevance Feedback (Rocchio Algorithm):** Allow users to mark top results as "More like this" in the GUI to dynamically re-weight query vectors using Rocchio relevance feedback.
4. **Fuzzy Typo Tolerance & Auto-Complete:** Integrate Levenshtein edit-distance or character n-gram spell correction prior to stemming so misspelled character names or titles still match accurately.
5. **Catalog Scaling & Incremental Index Updates:** Extend the indexer to support incremental document additions and scale from 1,999 titles to 50,000+ entries using compressed postings lists or memory-mapped storage.