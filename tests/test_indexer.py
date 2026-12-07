"""Tests for the field-aware inverted index builder."""

from __future__ import annotations

import json
import math
import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

from src.indexer import FIELDS, NORM_FLOOR, build_index, main

DOCUMENTS = [
    {
        "id": 1,
        "title": "Car Chase",
        "keywords": ["getaway", "car"],
        "genres": ["Action"],
        "overview": "A driver steals a car and runs from the police.",
    },
    {
        "id": 2,
        "title": "Quiet House",
        "keywords": [],
        "genres": [],
        "overview": "A ghost haunts an empty house.",
    },
    {
        "id": 3,
        "title": "Car",
        "keywords": [],
        "genres": [],
        "overview": "A car.",
    },
]


class BuildIndexTests(unittest.TestCase):
    def test_postings_df_and_idf(self) -> None:
        """Verify posting counts, document frequency and both IDF formulas.

        Args:
            None.

        Returns:
            None.
        """
        index = build_index(DOCUMENTS)
        self.assertEqual(index["num_docs"], 3)
        self.assertEqual(set(index["postings"]["car"]), {1, 3})
        self.assertEqual(index["postings"]["car"][1]["title"], 1)
        self.assertEqual(index["postings"]["car"][1]["keywords"], 1)
        self.assertEqual(index["postings"]["car"][3]["overview"], 1)
        self.assertEqual(index["df"]["car"], 2)
        self.assertAlmostEqual(
            index["idf"]["car"], math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)
        )
        self.assertAlmostEqual(index["idf_tfidf"]["car"], math.log(3 / 2))

    def test_field_lengths_and_averages(self) -> None:
        """Verify all fields are recorded and averages skip empty fields.

        Args:
            None.

        Returns:
            None.
        """
        index = build_index(DOCUMENTS)
        self.assertEqual(set(index["field_lengths"]), {1, 2, 3})
        for lengths in index["field_lengths"].values():
            self.assertEqual(set(lengths), set(FIELDS))
        self.assertEqual(index["field_lengths"][2]["keywords"], 0)
        self.assertEqual(index["field_lengths"][2]["genres"], 0)
        self.assertEqual(index["avg_field_lengths"]["keywords"], 2.0)
        self.assertEqual(index["avg_field_lengths"]["genres"], 1.0)

    def test_doc_norms_cover_every_document(self) -> None:
        """Verify both norm sets exist and field weighting changes the norm.

        Args:
            None.

        Returns:
            None.
        """
        index = build_index(DOCUMENTS)
        self.assertEqual(set(index["doc_norms"]), {"equal", "weighted"})
        for norms in index["doc_norms"].values():
            self.assertEqual(set(norms), {1, 2, 3})
            self.assertTrue(all(norm >= NORM_FLOOR for norm in norms.values()))
        self.assertGreater(
            index["doc_norms"]["weighted"][1], index["doc_norms"]["equal"][1]
        )

    def test_fully_empty_document_is_safe(self) -> None:
        """Verify a document with no tokens still yields valid entries.

        Args:
            None.

        Returns:
            None.
        """
        index = build_index(
            [{"id": 7, "title": "", "keywords": [], "genres": [], "overview": ""}]
        )
        self.assertEqual(index["postings"], {})
        self.assertEqual(index["field_lengths"][7], dict.fromkeys(FIELDS, 0))
        self.assertEqual(index["doc_norms"]["equal"][7], NORM_FLOOR)
        self.assertEqual(index["doc_norms"]["weighted"][7], NORM_FLOOR)


class MainTests(unittest.TestCase):
    def test_main_writes_index_file(self) -> None:
        """Verify the CLI reads the catalog and serializes an index.

        Args:
            None.

        Returns:
            None.
        """
        with tempfile.TemporaryDirectory() as temporary:
            os.makedirs(os.path.join(temporary, "data"))
            with open(
                os.path.join(temporary, "data", "catalog.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(DOCUMENTS, handle)
            with patch(
                "src.indexer.get_resource_path",
                side_effect=lambda path: os.path.join(temporary, path),
            ):
                main()
            with open(os.path.join(temporary, "index.pkl"), "rb") as handle:
                index = pickle.load(handle)
        self.assertEqual(index["num_docs"], 3)


if __name__ == "__main__":
    unittest.main()
