"""Tests for the benchmark qrels and the evaluation harness."""

from __future__ import annotations

import copy
import csv
import json
import os
import pathlib
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

from src.evaluate import (
    category_rows,
    evaluate,
    failure_rows,
    improvement_rows,
    load_qrels,
    main,
    p_at_5,
    precision_at_10,
    recall_at_10,
    render_markdown,
    summary_rows,
    validate_qrels,
    write_csv,
)
from src.indexer import build_index
from src.rankers import SearchEngine

ROOT = pathlib.Path(__file__).resolve().parents[1]


class QrelsFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qrels = json.loads((ROOT / "data" / "qrels.json").read_text(encoding="utf-8"))
        cls.documents = {
            document["id"]: document
            for document in json.loads(
                (ROOT / "data" / "catalog.json").read_text(encoding="utf-8")
            )
        }

    def test_is_a_json_array_with_the_expected_size(self) -> None:
        """Verify the suite holds the agreed 25 queries."""
        self.assertIsInstance(self.qrels, list)
        self.assertEqual(len(self.qrels), 25)

    def test_category_split_is_ten_ten_five(self) -> None:
        """Verify direct, mismatch and Egyptian categories have the right counts."""
        counts = Counter(entry["category"] for entry in self.qrels)
        self.assertEqual(
            counts, {"direct": 10, "mismatch": 10, "egyptian": 5}
        )

    def test_query_ids_are_unique_and_well_formed(self) -> None:
        """Verify every query has a unique Qnn identifier and non-empty text."""
        ids = [entry["query_id"] for entry in self.qrels]
        self.assertEqual(len(ids), len(set(ids)))
        for entry in self.qrels:
            self.assertRegex(entry["query_id"], r"^Q\d{2}$")
            self.assertTrue(entry["query"].strip())

    def test_every_query_has_exactly_one_primary_doc(self) -> None:
        """Verify the single-relevance contract used by the harness."""
        for entry in self.qrels:
            self.assertEqual(len(entry["relevant_doc_ids"]), 1, entry["query_id"])

    def test_relevant_ids_exist_in_the_catalog(self) -> None:
        """Verify every labeled doc id resolves to a catalog record."""
        for entry in self.qrels:
            for doc_id in entry["relevant_doc_ids"]:
                self.assertIn(doc_id, self.documents, entry["query_id"])

    def test_egyptian_queries_target_egyptian_documents(self) -> None:
        """Verify the Egyptian category labels the Egyptian region."""
        for entry in self.qrels:
            if entry["category"] != "egyptian":
                continue
            for doc_id in entry["relevant_doc_ids"]:
                self.assertEqual(
                    self.documents[doc_id]["region"], "Egyptian", entry["query_id"]
                )


class MetricTests(unittest.TestCase):
    def test_precision_recall_and_p_at_five(self) -> None:
        """Verify the three metric definitions on a known ranking."""
        retrieved = list(range(1, 11))
        relevant = {2, 10}
        self.assertAlmostEqual(precision_at_10(retrieved, relevant), 0.2)
        self.assertAlmostEqual(recall_at_10(retrieved, relevant), 1.0)
        self.assertAlmostEqual(p_at_5(retrieved, relevant), 0.2)

    def test_empty_relevance_is_guarded(self) -> None:
        """Verify recall returns zero rather than dividing by zero."""
        self.assertEqual(recall_at_10([1, 2], set()), 0.0)

    def test_cutoffs_truncate_the_ranking(self) -> None:
        """Verify documents below the cutoff do not score."""
        self.assertEqual(p_at_5([9, 8, 7, 6, 5, 1], {1}), 0.0)
        self.assertAlmostEqual(precision_at_10([9, 8, 7, 6, 5, 1], {1}), 0.1)


class ValidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qrels = load_qrels()
        cls.documents = {
            document["id"]: document
            for document in json.loads(
                (ROOT / "data" / "catalog.json").read_text(encoding="utf-8")
            )
        }

    def test_shipped_qrels_pass_validation(self) -> None:
        """Verify the committed qrels satisfy the harness contract."""
        validate_qrels(self.qrels, self.documents)

    def test_rejects_too_few_queries(self) -> None:
        """Verify a short suite is not accepted."""
        with self.assertRaises(ValueError):
            validate_qrels(self.qrels[:24], self.documents)

    def test_rejects_duplicate_query_id(self) -> None:
        """Verify query ids must be unique."""
        qrels = copy.deepcopy(self.qrels)
        qrels[1]["query_id"] = qrels[0]["query_id"]
        with self.assertRaises(ValueError):
            validate_qrels(qrels, self.documents)

    def test_rejects_unknown_category(self) -> None:
        """Verify only the three benchmark categories are allowed."""
        qrels = copy.deepcopy(self.qrels)
        qrels[0]["category"] = "random"
        with self.assertRaises(ValueError):
            validate_qrels(qrels, self.documents)

    def test_rejects_missing_document(self) -> None:
        """Verify every label points at a real catalog document."""
        qrels = copy.deepcopy(self.qrels)
        qrels[0]["relevant_doc_ids"] = [999999]
        with self.assertRaises(ValueError):
            validate_qrels(qrels, self.documents)

    def test_rejects_empty_relevance(self) -> None:
        """Verify every query keeps at least one relevant document."""
        qrels = copy.deepcopy(self.qrels)
        qrels[0]["relevant_doc_ids"] = []
        with self.assertRaises(ValueError):
            validate_qrels(qrels, self.documents)


EVAL_DOCUMENTS = [
    {
        "id": 1,
        "title": "Car Chase",
        "type": "Movie",
        "region": "International",
        "year": 2010,
        "keywords": ["car"],
        "genres": ["Action"],
        "overview": "A car chase through the city.",
    },
    {
        "id": 2,
        "title": "Quiet House",
        "type": "Movie",
        "region": "International",
        "year": 2005,
        "keywords": [],
        "genres": [],
        "overview": "A quiet house at night.",
    },
    {
        "id": 3,
        "title": "Heist Crew",
        "type": "Movie",
        "region": "International",
        "year": 2015,
        "keywords": ["heist"],
        "genres": ["Crime"],
        "overview": "A crew plans a heist.",
    },
]
EVAL_QRELS = [
    {
        "query_id": "Q01",
        "category": "direct",
        "query": "car chase",
        "relevant_doc_ids": [1],
    },
    {
        "query_id": "Q02",
        "category": "mismatch",
        "query": "heist crew",
        "relevant_doc_ids": [3],
    },
]
EVAL_ENGINE = SearchEngine(build_index(EVAL_DOCUMENTS), EVAL_DOCUMENTS)
EVAL_ROWS = evaluate(EVAL_ENGINE, EVAL_QRELS)


class EvaluateTests(unittest.TestCase):
    def test_evaluate_returns_every_configuration(self) -> None:
        """Verify six configurations times two queries are evaluated."""
        self.assertEqual(len(EVAL_ROWS), 12)
        self.assertEqual(len(summary_rows(EVAL_ROWS)), 6)
        self.assertEqual(EVAL_ROWS[0]["model"], "bm25")
        self.assertEqual(EVAL_ROWS[0]["setup"], "baseline")

    def test_summary_metrics_are_bounded(self) -> None:
        """Verify macro-averaged metrics stay in [0, 1] with the right keys."""
        for row in summary_rows(EVAL_ROWS):
            for key in ("precision_at_10", "recall_at_10", "p_at_5"):
                self.assertGreaterEqual(row[key], 0.0)
                self.assertLessEqual(row[key], 1.0)

    def test_category_rows_cover_all_categories(self) -> None:
        """Verify each configuration reports the three category averages."""
        categories = category_rows(EVAL_ROWS)
        self.assertEqual(len(categories), 6)
        for row in categories:
            self.assertEqual(set(row), {"model", "setup", "direct", "mismatch", "egyptian"})

    def test_improvements_and_failures_are_deterministic(self) -> None:
        """Verify improvement deltas descend and failures are top-five misses."""
        improvements = improvement_rows(EVAL_ROWS)
        for earlier, later in zip(improvements, improvements[1:]):
            self.assertGreaterEqual(earlier["delta"], later["delta"])
        for row in failure_rows(EVAL_ROWS):
            self.assertLessEqual(len(row["top5"]), 5)

    def test_write_csv_writes_six_labelled_rows(self) -> None:
        """Verify the CSV holds a header and one row per configuration."""
        with tempfile.TemporaryDirectory() as temporary:
            path = os.path.join(temporary, "results.csv")
            write_csv(summary_rows(EVAL_ROWS), path)
            with open(path, encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 6)
        self.assertIn("BM25", rows[0]["model"])
        self.assertIn("Setup", rows[0]["setup"])

    def test_render_markdown_contains_report_sections(self) -> None:
        """Verify the Markdown includes the agreed report sections."""
        summary = summary_rows(EVAL_ROWS)
        text = render_markdown(
            EVAL_QRELS,
            summary,
            category_rows(EVAL_ROWS),
            improvement_rows(EVAL_ROWS),
            failure_rows(EVAL_ROWS),
            EVAL_ROWS,
            len(EVAL_DOCUMENTS),
        )
        for heading in (
            "# CineSearch Evaluation Results",
            "## Macro-averaged results",
            "## Per-category Precision@10",
            "## Top improvements",
            "## Failure cases",
            "## Per-query metrics",
        ):
            self.assertIn(heading, text)
        self.assertGreaterEqual(text.count("Setup 1: Baseline"), 6)


class _FakeEngine:
    def __init__(self, qrels: list[dict[str, object]]) -> None:
        self.qrels = qrels
        self.documents = {
            doc_id: {"id": doc_id}
            for entry in qrels
            for doc_id in entry["relevant_doc_ids"]
        }

    def search(
        self,
        query: str,
        model: str = "bm25",
        mode: str = "baseline",
        top_k: int = 10,
        region: str | None = None,
    ) -> dict[str, object]:
        target = next(
            entry["relevant_doc_ids"][0]
            for entry in self.qrels
            if entry["query"] == query
        )
        return {"results": [{"doc_id": target}]}


class MainTests(unittest.TestCase):
    def test_main_writes_both_report_files(self) -> None:
        """Verify the CLI loads qrels and writes CSV and Markdown."""
        qrels = load_qrels()
        engine = _FakeEngine(qrels)
        with tempfile.TemporaryDirectory() as temporary, patch(
            "src.evaluate.load_qrels", return_value=qrels
        ), patch("src.evaluate.SearchEngine", return_value=engine), patch(
            "src.evaluate.get_resource_path",
            side_effect=lambda path: os.path.join(temporary, path),
        ), patch("builtins.print"):
            main()
            with open(
                os.path.join(temporary, "evaluation_results.csv"),
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            markdown = pathlib.Path(
                os.path.join(temporary, "evaluation_results.md")
            ).read_text(encoding="utf-8")
        self.assertEqual(len(rows), 6)
        self.assertIn("# CineSearch Evaluation Results", markdown)


if __name__ == "__main__":
    unittest.main()
