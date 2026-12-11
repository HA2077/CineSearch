"""TF-IDF cosine and BM25/BM25F retrieval over the CineSearch index.

Three experiment setups share one engine:

``baseline``
    No query expansion, every field weighted ``1.0``. Scores are the Okapi
    BM25 and TF-IDF cosine of the 50% check-in, unchanged.
``expansion``
    :func:`src.expander.expand_query` adds thesaurus synonyms at a decayed
    weight, fields still weighted ``1.0``.
``weighted_expansion``
    Expansion plus the field multipliers, scored as BM25F (field-weighted
    pseudo term frequency saturated once) and as weighted TF-IDF cosine.

Only one thing changes between adjacent setups, so a benchmark comparison
attributes a difference to expansion or to field weighting, never both.
"""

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

#: Field multipliers of Setup 3. Defined once in the indexer, which also
#: precomputes the matching L2 document norms (``doc_norms["weighted"]``).
FIELD_WEIGHTS: dict[str, float] = dict(WEIGHTED_FIELDS)

MODES = ("baseline", "expansion", "weighted_expansion")


class SearchEngine:
    """Rank catalog documents for a plain-English plot query."""

    def __init__(
        self,
        index: dict[str, Any] | None = None,
        documents: list[dict[str, Any]] | None = None,
    ) -> None:
        """Create a search engine from an index and catalog, or load both.

        Args:
            index: Prebuilt index; loaded from index.pkl when omitted.
            documents: Catalog records; loaded from data/catalog.json when omitted.

        Returns:
            None.
        """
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
    ) -> dict[str, Any]:
        """Rank documents and return the query trace with the top-K results.

        Args:
            query: Plain-English plot description.
            model: Either ``"bm25"`` or ``"tfidf"``.
            mode: One of :data:`MODES`.
            top_k: Maximum number of results.

        Returns:
            Mapping with ``query_trace`` and ``results`` keys.
        """
        if model not in ("bm25", "tfidf"):
            raise ValueError(f"unknown model: {model}")
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")

        trace = preprocess_with_trace(query)
        stems = list(dict.fromkeys(trace["stems"]))
        if mode == "baseline":
            weights = {stem: 1.0 for stem in stems}
        else:
            weights = expand_query(stems)

Three experiment setups share one engine:

``baseline``
    No query expansion, every field weighted ``1.0``. Scores are the Okapi
    BM25 and TF-IDF cosine of the 50% check-in, unchanged.
``expansion``
    :func:`src.expander.expand_query` adds thesaurus synonyms at a decayed
    weight, fields still weighted ``1.0``.
``weighted_expansion``
    Expansion plus the field multipliers, scored as BM25F (field-weighted
    pseudo term frequency saturated once) and as weighted TF-IDF cosine.

Only one thing changes between adjacent setups, so a benchmark comparison
attributes a difference to expansion or to field weighting, never both.
"""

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

#: Field multipliers of Setup 3. Defined once in the indexer, which also
#: precomputes the matching L2 document norms (``doc_norms["weighted"]``).
FIELD_WEIGHTS: dict[str, float] = dict(WEIGHTED_FIELDS)

MODES = ("baseline", "expansion", "weighted_expansion")


class SearchEngine:
    """Rank catalog documents for a plain-English plot query."""

    def __init__(
        self,
        index: dict[str, Any] | None = None,
        documents: list[dict[str, Any]] | None = None,
    ) -> None:
        """Create a search engine from an index and catalog, or load both.

        Args:
            index: Prebuilt index; loaded from index.pkl when omitted.
            documents: Catalog records; loaded from data/catalog.json when omitted.

        Returns:
            None.
        """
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
        """Rank documents and return the query trace with the top-K results.

        Args:
            query: Plain-English plot description.
            model: Either ``"bm25"`` or ``"tfidf"``.
            mode: One of :data:`MODES`.
            top_k: Maximum number of results.
            region: Optional catalog region to keep (``"International"`` or
                ``"Egyptian"``). Filtering happens before ``top_k`` truncates,
                so a narrow region still fills the result list.

        Returns:
            Mapping with ``query_trace`` and ``results`` keys.
        """
        if model not in ("bm25", "tfidf"):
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
                        field: sorted(terms) for field, terms in field_hits[doc_id].items()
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
        """Accumulate cosine similarity scores for candidate documents.

        Args:
            terms: Query stems present in the index.
            weights: Query-term weights.
            scores: Candidate scores to update in place.

        Returns:
            None.
        """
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
        """Accumulate Okapi BM25 scores for candidate documents.

        Args:
            terms: Query stems present in the index.
            weights: Query-term weights.
            scores: Candidate scores to update in place.

        Returns:
            None.
        """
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
        """Accumulate weighted cosine similarity scores (Setup 3).

        Term frequency is field-weighted before the sublinear transform, and
        the cosine is normalized by ``doc_norms["weighted"]``, the norms the
        indexer precomputes with the same :data:`FIELD_WEIGHTS`.

        Args:
            terms: Weighted query stems present in the index.
            weights: Query-term weights.
            scores: Candidate scores to update in place.

        Returns:
            None.
        """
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
        """Accumulate BM25F scores for candidate documents (Setup 3).

        Each field's term frequency is weighted and length-normalized by its
        own average field length, the weighted frequencies are summed into one
        pseudo term frequency, and the non-linear ``k1`` saturation is applied
        once to that sum (Robertson et al.).

        Args:
            terms: Weighted query stems present in the index.
            weights: Query-term weights.
            scores: Candidate scores to update in place.

        Returns:
            None.
        """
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
