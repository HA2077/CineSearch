"""Tests for baseline TF-IDF cosine and BM25 ranking."""

from __future__ import annotations

import math
import unittest

from src.indexer import FIELDS, WEIGHTED_FIELDS, build_index
from src.rankers import B, K1, MODES, SearchEngine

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
            engine.search("car", mode="setup9")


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


WEIGHTED_DOCUMENTS = [
    {
        "id": 1,
        "title": "Heist Movie",
        "keywords": [],
        "genres": [],
        "overview": "A quiet movie plot.",
    },
    {
        "id": 2,
        "title": "Quiet Movie",
        "keywords": [],
        "genres": [],
        "overview": "A heist movie plot.",
    },
    {
        "id": 3,
        "title": "Quiet Film",
        "keywords": [],
        "genres": [],
        "overview": "Nothing happens here.",
    },
]

WEIGHTED_INDEX = build_index(WEIGHTED_DOCUMENTS)


class SetupModeTests(unittest.TestCase):
    def test_baseline_trace_carries_no_expansion(self) -> None:
        """Verify Setup 1 never expands and weights every stem at 1.0.

        Args:
            None.

        Returns:
            None.
        """
        trace = SearchEngine(INDEX, DOCUMENTS).search("driver car")["query_trace"]
        self.assertEqual(trace["expanded_terms"], [])
        self.assertEqual(trace["query_weights"], {"driver": 1.0, "car": 1.0})

    def test_expansion_mode_adds_decayed_synonyms(self) -> None:
        """Verify Setup 2 puts thesaurus synonyms in the trace at 0.45.

        Args:
            None.

        Returns:
            None.
        """
        trace = SearchEngine(INDEX, DOCUMENTS).search(
            "driver", mode="expansion"
        )["query_trace"]
        self.assertEqual(trace["query_weights"]["driver"], 1.0)
        self.assertEqual(trace["expanded_terms"], ["getaway", "chase", "car"])
        for synonym in trace["expanded_terms"]:
            self.assertEqual(trace["query_weights"][synonym], 0.45)

    def test_expansion_mode_retrieves_a_document_the_baseline_misses(self) -> None:
        """Verify Setup 2 reaches a document that only carries a synonym.

        The corpus says "spirit" where the query says "ghost", which is the
        vocabulary mismatch the thesaurus exists to close.

        Args:
            None.

        Returns:
            None.
        """
        documents = [
            {
                "id": 1,
                "title": "Old House",
                "keywords": [],
                "genres": [],
                "overview": "A spirit haunts the attic.",
            },
            {
                "id": 2,
                "title": "Bus Ride",
                "keywords": [],
                "genres": [],
                "overview": "A commuter misses a stop.",
            },
        ]
        engine = SearchEngine(build_index(documents), documents)
        self.assertEqual(engine.search("ghost", model="tfidf")["results"], [])
        expanded = engine.search("ghost", mode="expansion", model="tfidf")
        self.assertIn("spirit", expanded["query_trace"]["expanded_terms"])
        self.assertEqual([result["doc_id"] for result in expanded["results"]], [1])

    def test_weighted_setup_ranks_a_title_match_above_an_overview_match(self) -> None:
        """Verify the issue #8 acceptance criterion for both models.

        A document matching in the title must outrank a document with the same
        single term count matching only in the overview, in Setup 3.

        Args:
            None.

        Returns:
            None.
        """
        engine = SearchEngine(WEIGHTED_INDEX, WEIGHTED_DOCUMENTS)
        for model in ("bm25", "tfidf"):
            results = engine.search(
                "heist", model=model, mode="weighted_expansion"
            )["results"]
            scores = {result["doc_id"]: result["score"] for result in results}
            self.assertGreater(scores[1], scores[2], model)

    def test_bm25f_score_matches_manual_formula(self) -> None:
        """Verify BM25F saturates once over field-weighted pseudo frequencies.

        Args:
            None.

        Returns:
            None.
        """
        output = SearchEngine(WEIGHTED_INDEX, WEIGHTED_DOCUMENTS).search(
            "heist", mode="weighted_expansion"
        )
        scores = {result["doc_id"]: result["score"] for result in output["results"]}
        lengths = WEIGHTED_INDEX["field_lengths"][1]
        averages = WEIGHTED_INDEX["avg_field_lengths"]
        pseudo_tf = sum(
            WEIGHTED_FIELDS[field]
            * WEIGHTED_INDEX["postings"]["heist"][1][field]
            / (1 - B + B * lengths[field] / averages[field])
            for field in FIELDS
        )
        expected = (
            WEIGHTED_INDEX["idf"]["heist"]
            * pseudo_tf
            * (K1 + 1)
            / (pseudo_tf + K1)
        )
        self.assertAlmostEqual(scores[1], round(expected, 4), places=4)

    def test_field_hits_name_the_fields_that_hold_the_term(self) -> None:
        """Verify the explainability breakdown reports the real per-field hits.

        The demo reads these counts off every result card, so a document whose
        title carries the term must not report hits in the fields that do not.

        Args:
            None.

        Returns:
            None.
        """
        results = SearchEngine(WEIGHTED_INDEX, WEIGHTED_DOCUMENTS).search(
            "heist", mode="weighted_expansion"
        )["results"]
        hits = {result["doc_id"]: result["field_hits"] for result in results}
        self.assertEqual(hits[1]["title"], ["heist"])
        self.assertEqual(hits[1]["keywords"], [])
        self.assertEqual(hits[1]["genres"], [])
        self.assertEqual(hits[1]["overview"], [])
        self.assertEqual(hits[2]["overview"], ["heist"])
        self.assertEqual(hits[2]["title"], [])

    def test_every_setup_runs_for_both_models(self) -> None:
        """Verify the GUI's six setup/model combinations all return results.

        Args:
            None.

        Returns:
            None.
        """
        engine = SearchEngine(INDEX, DOCUMENTS)
        for mode in MODES:
            for model in ("bm25", "tfidf"):
                results = engine.search("driver car", model=model, mode=mode)["results"]
                self.assertTrue(results, f"{mode}/{model}")
                scores = [result["score"] for result in results]
                self.assertEqual(scores, sorted(scores, reverse=True), f"{mode}/{model}")


class RegionFilterTests(unittest.TestCase):
    REGION_DOCUMENTS = [
        {
            "id": 1,
            "title": "Heist One",
            "type": "Movie",
            "region": "International",
            "year": 2001,
            "keywords": [],
            "genres": [],
            "overview": "A heist crew robs a bank.",
        },
        {
            "id": 2,
            "title": "Heist Two",
            "type": "Movie",
            "region": "International",
            "year": 2002,
            "keywords": [],
            "genres": [],
            "overview": "A heist crew robs a bank twice.",
        },
        {
            "id": 3,
            "title": "Layla",
            "type": "Movie",
            "region": "Egyptian",
            "year": 2003,
            "keywords": [],
            "genres": [],
            "overview": "A heist crew robs a bank in Cairo.",
        },
    ]

    def engine(self) -> SearchEngine:
        """Return an engine over the three-document region fixture.

        Args:
            None.

        Returns:
            Engine whose only Egyptian document ranks last for ``"heist"``.
        """
        return SearchEngine(build_index(self.REGION_DOCUMENTS), self.REGION_DOCUMENTS)

    def test_region_filter_keeps_only_that_region(self) -> None:
        """Verify a filtered search returns documents from one region only.

        Args:
            None.

        Returns:
            None.
        """
        results = self.engine().search("heist", region="Egyptian")["results"]
        self.assertEqual([result["doc_id"] for result in results], [3])
        self.assertEqual([result["region"] for result in results], ["Egyptian"])

    def test_region_filter_applies_before_the_top_k_cut(self) -> None:
        """Verify a region's best document survives a one-result cut.

        Filtering after truncation loses every document ranked below ``top_k``,
        so a narrow region could report no matches while matches exist.

        Args:
            None.

        Returns:
            None.
        """
        engine = self.engine()
        unfiltered = engine.search("heist", top_k=1)
        self.assertEqual([result["doc_id"] for result in unfiltered["results"]], [1])
        filtered = engine.search("heist", top_k=1, region="Egyptian")
        self.assertEqual([result["doc_id"] for result in filtered["results"]], [3])

    def test_unknown_region_returns_no_results(self) -> None:
        """Verify an unknown region filters everything out instead of raising.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(self.engine().search("heist", region="Atlantis")["results"], [])


if __name__ == "__main__":
    unittest.main()
