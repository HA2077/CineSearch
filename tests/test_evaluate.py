"""Validation tests for the benchmark qrels suite."""

from __future__ import annotations

import json
import pathlib
import unittest
from collections import Counter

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


if __name__ == "__main__":
    unittest.main()
