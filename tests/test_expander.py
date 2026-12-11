"""Tests for the thesaurus-backed query expansion (issue #7)."""

from __future__ import annotations

import json
import time
import unittest

from src.expander import (
    MAX_SYNONYMS_PER_TERM,
    SYNONYM_WEIGHT,
    clear_cache,
    expand_query,
    load_thesaurus,
)
from src.preprocessing import preprocess_text
from src.rankers import SearchEngine
from src.resources import get_resource_path


class ExpandQueryTests(unittest.TestCase):
    def test_originals_keep_full_weight(self) -> None:
        """Verify every original stem is present at weight 1.0.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["teacher", "drug"])
        self.assertEqual(weights["teacher"], 1.0)
        self.assertEqual(weights["drug"], 1.0)

    def test_synonyms_are_added_at_decay_weight(self) -> None:
        """Verify thesaurus synonyms arrive at the decayed weight.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["meth"])
        self.assertEqual(weights["meth"], 1.0)
        for synonym in ("methamphetamin", "drug", "cartel"):
            self.assertEqual(weights[synonym], SYNONYM_WEIGHT)
        self.assertEqual(SYNONYM_WEIGHT, 0.45)

    def test_explicit_term_is_never_downgraded(self) -> None:
        """Verify a synonym the user typed stays an original at 1.0.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["driver", "car"])
        self.assertEqual(weights["car"], 1.0)
        self.assertEqual(weights["getaway"], SYNONYM_WEIGHT)
        self.assertEqual(weights["chase"], SYNONYM_WEIGHT)

    def test_synonyms_per_term_are_capped(self) -> None:
        """Verify no term adds more than three synonyms by default.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(MAX_SYNONYMS_PER_TERM, 3)
        weights = expand_query(["meth", "teacher"])
        self.assertEqual(len(weights), 2 + 3 + 3)
        for original in ("meth", "teacher"):
            added = [
                stem
                for stem, weight in weights.items()
                if weight == SYNONYM_WEIGHT and stem in load_thesaurus()[original]
            ]
            self.assertEqual(len(added), 3)

    def test_cap_and_weight_are_configurable(self) -> None:
        """Verify a caller can widen the cap and change the decay weight.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["meth"], max_synonyms_per_term=1, synonym_weight=0.2)
        self.assertEqual(weights["meth"], 1.0)
        self.assertEqual(weights["methamphetamin"], 0.2)
        self.assertEqual(len(weights), 2)

    def test_expansion_can_be_disabled(self) -> None:
        """Verify a zero cap leaves only the original query terms.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(expand_query(["meth"], max_synonyms_per_term=0), {"meth": 1.0})

    def test_unknown_and_repeated_tokens(self) -> None:
        """Verify out-of-vocabulary terms pass through and repeats collapse.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["zzzznotaword", "zzzznotaword"])
        self.assertEqual(weights, {"zzzznotaword": 1.0})

    def test_a_synonym_of_a_synonym_is_not_expanded(self) -> None:
        """Verify expansion only looks up the terms the user actually typed.

        ``cop`` expands to ``detect``, ``polic`` and ``investig``, which are
        thesaurus keys themselves. Expanding those again would fan the query
        out into ``murder``, ``clue`` and ``mysteri``, the vocabulary of a
        different query.

        Args:
            None.

        Returns:
            None.
        """
        weights = expand_query(["cop"])
        self.assertEqual(list(weights), ["cop", "detect", "polic", "investig"])
        for chained in ("murder", "clue", "mysteri"):
            self.assertNotIn(chained, weights)

    def test_output_is_deterministic(self) -> None:
        """Verify two identical calls return the same mapping in the same order.

        Args:
            None.

        Returns:
            None.
        """
        tokens = ["driver", "ghost", "teacher"]
        self.assertEqual(expand_query(tokens), expand_query(tokens))
        self.assertEqual(list(expand_query(tokens)), list(expand_query(tokens)))

    def test_empty_and_non_list_input(self) -> None:
        """Verify empty and malformed input returns no weights.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(expand_query([]), {})
        self.assertEqual(expand_query(None), {})  # type: ignore[arg-type]

    def test_expansion_runs_under_one_millisecond(self) -> None:
        """Verify expansion stays inside the acceptance budget per query.

        Args:
            None.

        Returns:
            None.
        """
        tokens = ["driver", "criminal", "ghost", "teacher", "memory", "space"]
        expand_query(tokens)  # warm the cached thesaurus
        runs = 1000
        started = time.perf_counter()
        for _ in range(runs):
            expand_query(tokens)
        per_call = (time.perf_counter() - started) / runs
        self.assertLess(per_call, 0.001)


class ThesaurusFileTests(unittest.TestCase):
    def test_file_holds_thirty_five_to_fifty_entries(self) -> None:
        """Verify the curated thesaurus meets the issue's size requirement.

        Args:
            None.

        Returns:
            None.
        """
        with open(get_resource_path("data/synonyms.json"), encoding="utf-8") as handle:
            raw = json.load(handle)
        self.assertGreaterEqual(len(raw), 35)
        self.assertLessEqual(len(raw), 50)

    def test_every_entry_normalises_to_single_stems(self) -> None:
        """Verify each key and value is exactly one stem after preprocessing.

        Args:
            None.

        Returns:
            None.
        """
        clear_cache()
        with open(get_resource_path("data/synonyms.json"), encoding="utf-8") as handle:
            raw = json.load(handle)
        for key, values in raw.items():
            self.assertIsInstance(values, list, key)
            self.assertGreaterEqual(len(values), 1, key)
            self.assertEqual(len(preprocess_text(key)), 1, key)
            for value in values:
                self.assertIsInstance(value, str, key)
                self.assertEqual(len(preprocess_text(value)), 1, f"{key}: {value}")

    def test_thesaurus_loads_every_entry(self) -> None:
        """Verify no curated entry is silently dropped while loading.

        Args:
            None.

        Returns:
            None.
        """
        with open(get_resource_path("data/synonyms.json"), encoding="utf-8") as handle:
            raw = json.load(handle)
        thesaurus = load_thesaurus()
        self.assertEqual(len(thesaurus), len(raw))
        self.assertEqual(thesaurus[preprocess_text("driver")[0]][0], "getaway")

    def test_no_expansion_is_a_catalog_wide_word(self) -> None:
        """Verify no synonym is common enough to stop telling films apart.

        Expansion only pays off when a synonym is more specific than the word
        the user typed. ``family`` used to expand ``orphan`` and ``honor``
        while sitting in a quarter of the catalog, which pushed family films
        above the film the query was about, so the ceiling is one entry in
        five.

        Args:
            None.

        Returns:
            None.
        """
        engine = SearchEngine()
        ceiling = engine.index["num_docs"] // 5
        for key, values in load_thesaurus().items():
            for value in values:
                count = engine.index["df"].get(value, 0)
                self.assertLessEqual(
                    count, ceiling, f"{key} -> {value} appears in {count} entries"
                )

    def test_missing_file_degrades_to_no_expansion(self) -> None:
        """Verify an absent thesaurus returns nothing instead of raising.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(load_thesaurus("/nonexistent/synonyms.json"), {})


if __name__ == "__main__":
    unittest.main()
