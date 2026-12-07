"""Tests for baseline TF-IDF cosine and BM25 ranking."""

from __future__ import annotations

import math
import unittest

from src.indexer import FIELDS, build_index
from src.rankers import B, K1, SearchEngine

DOCUMENTS = [
    {
        "id": 1,
        "title": "Car Chase",
        "type": "Movie",
        "region": "International",
        "year": 2010,
        "keywords": ["car", "getaway"],
        "genres": ["Action"],
        "overview": "A driver steals a car.",
    },
    {
        "id": 2,
        "title": "Quiet House",
        "type": "Movie",
        "region": "Egyptian",
        "year": 2005,
        "keywords": [],
        "genres": [],
        "overview": "A ghost haunts a house.",
    },
    {
        "id": 3,
        "title": "Car",
        "type": "Series",
        "region": "International",
        "year": 2015,
        "keywords": [],
        "genres": [],
        "overview": "A car chase ends in a crash.",
    },
]

INDEX = build_index(DOCUMENTS)


class SearchContractTests(unittest.TestCase):
    def test_empty_query_returns_trace_and_no_results(self) -> None:
        """Verify stopword-only queries never raise and carry a full trace.

        Args:
            None.

        Returns:
            None.
        """
        output = SearchEngine(INDEX, DOCUMENTS).search("the and of")
        self.assertEqual(output["results"], [])
        trace = output["query_trace"]
        self.assertEqual(
            set(trace),
            {"raw", "tokens", "filtered", "stems", "expanded_terms", "query_weights"},
        )
        self.assertEqual(trace["expanded_terms"], [])
        self.assertEqual(trace["query_weights"], {})

    def test_tfidf_score_matches_manual_formula(self) -> None:
        """Verify cosine scores use the precomputed equal-weight norms.

        Args:
            None.

        Returns:
            None.
        """
        output = SearchEngine(INDEX, DOCUMENTS).search("car", model="tfidf")
        scores = {result["doc_id"]: result["score"] for result in output["results"]}
        for doc_id in (1, 3):
            tf = sum(INDEX["postings"]["car"][doc_id].values())
            expected = (1 + math.log(tf)) / INDEX["doc_norms"]["equal"][doc_id]
            self.assertAlmostEqual(scores[doc_id], round(expected, 4), places=4)

    def test_bm25_score_matches_manual_formula(self) -> None:
        """Verify BM25 uses summed field averages and the index IDF.

        Args:
            None.

        Returns:
            None.
        """
        output = SearchEngine(INDEX, DOCUMENTS).search("car", model="bm25")
        scores = {result["doc_id"]: result["score"] for result in output["results"]}
        avgdl = sum(INDEX["avg_field_lengths"].values())
        for doc_id in (1, 3):
            tf = sum(INDEX["postings"]["car"][doc_id].values())
            dl = sum(INDEX["field_lengths"][doc_id].values())
            denominator = tf + K1 * (1 - B + B * dl / avgdl)
            expected = INDEX["idf"]["car"] * tf * (K1 + 1) / denominator
            self.assertAlmostEqual(scores[doc_id], round(expected, 4), places=4)

    def test_results_are_sorted_and_complete(self) -> None:
        """Verify descending order and the full result contract for both models.

        Args:
            None.

        Returns:
            None.
        """
        engine = SearchEngine(INDEX, DOCUMENTS)
        for model in ("bm25", "tfidf"):
            results = engine.search("car", model=model)["results"]
            scores = [result["score"] for result in results]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for result in results:
                self.assertGreaterEqual(set(result), {"doc_id", "score", "matched_terms", "field_hits"})
                self.assertGreaterEqual(
                    set(result), {"title", "type", "region", "year", "genres", "keywords", "overview"}
                )
                self.assertEqual(set(result["field_hits"]), set(FIELDS))
                self.assertEqual(result["matched_terms"], sorted(result["matched_terms"]))

    def test_field_hits_reflect_matching_fields(self) -> None:
        """Verify a keyword match is reported only in the keyword field list.

        Args:
            None.

        Returns:
            None.
        """
        results = SearchEngine(INDEX, DOCUMENTS).search("car")["results"]
        first = next(result for result in results if result["doc_id"] == 1)
        self.assertEqual(first["field_hits"]["keywords"], ["car"])
        self.assertEqual(first["field_hits"]["genres"], [])
        self.assertEqual(first["matched_terms"], ["car"])

    def test_unknown_terms_are_skipped(self) -> None:
        """Verify an out-of-vocabulary stem does not break ranking.

        Args:
            None.

        Returns:
            None.
        """
        output = SearchEngine(INDEX, DOCUMENTS).search("car zzzzznotaword")
        self.assertEqual([result["doc_id"] for result in output["results"]], [1, 3])
        self.assertEqual(len(output["query_trace"]["stems"]), 2)

    def test_invalid_model_and_mode_raise(self) -> None:
        """Verify unsupported models and setups are rejected explicitly.

        Args:
            None.

        Returns:
            None.
        """
        engine = SearchEngine(INDEX, DOCUMENTS)
        with self.assertRaises(ValueError):
            engine.search("car", model="other")
        with self.assertRaises(ValueError):
            engine.search("car", mode="expansion")


class TieBreakTests(unittest.TestCase):
    def test_equal_scores_break_by_ascending_doc_id(self) -> None:
        """Verify identical documents are ordered by ascending id.

        Args:
            None.

        Returns:
            None.
        """
        documents = [
            {"id": 2, "title": "Car", "keywords": [], "genres": [], "overview": "Car chase."},
            {"id": 1, "title": "Car", "keywords": [], "genres": [], "overview": "Car chase."},
        ]
        engine = SearchEngine(build_index(documents), documents)
        results = engine.search("car")["results"]
        self.assertEqual([result["doc_id"] for result in results], [1, 2])
        self.assertEqual(results[0]["score"], results[1]["score"])


if __name__ == "__main__":
    unittest.main()
