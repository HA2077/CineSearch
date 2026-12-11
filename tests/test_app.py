"""Tests for the GUI formatting and colour helpers (no Tk window is created)."""

from __future__ import annotations

import unittest

from src.app import (
    SETUP_MODES,
    SETUPS,
    field_breakdown,
    mix,
    placeholder_copy,
    snippet,
    trace_parts,
)
from src.rankers import MODES


class FormattingTests(unittest.TestCase):
    def test_snippet_collapses_whitespace_and_truncates(self) -> None:
        """Verify overviews become single-line, length-bounded snippets."""
        self.assertEqual(snippet("A driver\n  steals a car."), "A driver steals a car.")
        self.assertEqual(snippet("x" * 10, limit=10), "x" * 10)
        long = snippet("word " * 100, limit=20)
        self.assertLessEqual(len(long), 20)
        self.assertTrue(long.endswith("\u2026"))
        self.assertFalse(long.endswith(" \u2026"))

    def test_trace_parts_show_tokens_deduped_stems_and_expansion(self) -> None:
        """Verify the strip segments report tokens, unique stems and expansion."""
        trace = {
            "tokens": ["high", "school", "teacher", "teacher"],
            "stems": ["high", "school", "teacher", "teacher"],
            "expanded_terms": [],
        }
        tokens, stems, expanded = trace_parts(trace)
        self.assertEqual(tokens, "high school teacher teacher")
        self.assertEqual(stems, "high, school, teacher")
        self.assertEqual(expanded, "none")

    def test_field_breakdown_counts_matches_per_field(self) -> None:
        """Verify the breakdown line reports terms and per-field hit counts."""
        result = {
            "matched_terms": ["chemistri", "drug"],
            "field_hits": {
                "title": [],
                "keywords": ["drug"],
                "genres": [],
                "overview": ["chemistri", "drug"],
            },
        }
        line = field_breakdown(result)
        self.assertIn("Matched: chemistri, drug", line)
        self.assertIn("Title(0)", line)
        self.assertIn("Keywords(1)", line)
        self.assertIn("Overview(2)", line)


class EmptyStateTests(unittest.TestCase):
    def test_nomatch_names_the_active_region(self) -> None:
        """Verify a filtered no-match state blames the region, not the catalog."""
        caption, headline, subline = placeholder_copy("nomatch", "Egyptian")
        self.assertEqual(caption, "NO MATCHES")
        self.assertIn("Egyptian", headline)
        self.assertIn("All", subline)

    def test_nomatch_without_a_region_keeps_the_catalog_copy(self) -> None:
        """Verify the unfiltered no-match state still says nothing matches."""
        headline = placeholder_copy("nomatch", "All")[1]
        self.assertEqual(headline, "Nothing in the catalog matches that plot.")

    def test_other_states_ignore_the_region(self) -> None:
        """Verify the start and filler states read the same in every region."""
        self.assertEqual(placeholder_copy("start", "Egyptian"), placeholder_copy("start", "All"))
        self.assertEqual(placeholder_copy("filler", "Egyptian"), placeholder_copy("filler", "All"))
        self.assertEqual(placeholder_copy("start")[0], "START HERE")
        self.assertEqual(placeholder_copy("filler")[0], "NO KEYWORDS")


class SetupSelectorTests(unittest.TestCase):
    def test_every_setup_label_selects_one_engine_mode(self) -> None:
        """Verify the selector offers each setup once and maps it in order.

        The three labels are the demo's headline control; a label wired to the
        wrong mode would silently show setup 1 while claiming setup 2.
        """
        self.assertEqual(tuple(SETUP_MODES), SETUPS)
        self.assertEqual(tuple(SETUP_MODES.values()), MODES)
        self.assertEqual(len(set(SETUP_MODES.values())), len(SETUPS))


class ColourTests(unittest.TestCase):
    def test_mix_interpolates_between_endpoints(self) -> None:
        """Verify colour blending hits both endpoints and the midpoint."""
        self.assertEqual(mix("#000000", "#ffffff", 0.0), "#000000")
        self.assertEqual(mix("#000000", "#ffffff", 1.0), "#ffffff")
        self.assertEqual(mix("#0a0b0d", "#111419", 0.5), "#0e1013")


if __name__ == "__main__":
    unittest.main()
