"""Baseline TF-IDF cosine and BM25 retrieval over the CineSearch index."""

from __future__ import annotations

import json
import math
import pickle
from typing import Any

from src.indexer import FIELDS
from src.preprocessing import preprocess_with_trace
from src.resources import get_resource_path

K1 = 1.5
B = 0.75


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
            mode: Only ``"baseline"`` is implemented in issue #5.
            top_k: Maximum number of results.

        Returns:
            Mapping with ``query_trace`` and ``results`` keys.
        """
        if model not in ("bm25", "tfidf"):
            raise ValueError(f"unknown model: {model}")
        if mode != "baseline":
            raise ValueError(f"unknown mode: {mode}")

        trace = preprocess_with_trace(query)
        stems = list(dict.fromkeys(trace["stems"]))
        weights = {stem: 1.0 for stem in stems}
        trace["expanded_terms"] = []
        trace["query_weights"] = dict(weights)

        terms = [stem for stem in stems if stem in self.index["df"]]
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
            self._score_tfidf(terms, weights, scores)
        else:
            self._score_bm25(terms, weights, scores)

        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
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
