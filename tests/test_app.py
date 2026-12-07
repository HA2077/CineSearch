"""Tests for the GUI formatting and colour helpers (no Tk window is created)."""

from __future__ import annotations

import unittest

from src.app import ease_out, field_breakdown, mix, snippet, trace_parts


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


class ColourTests(unittest.TestCase):
    def test_mix_interpolates_between_endpoints(self) -> None:
        """Verify colour blending hits both endpoints and the midpoint."""
        self.assertEqual(mix("#000000", "#ffffff", 0.0), "#000000")
        self.assertEqual(mix("#000000", "#ffffff", 1.0), "#ffffff")
        self.assertEqual(mix("#0a0b0d", "#111419", 0.5), "#0e1013")

    def test_ease_out_is_monotonic_and_bounded(self) -> None:
        """Verify the entrance easing starts at 0 and ends at 1."""
        self.assertEqual(ease_out(0.0), 0.0)
        self.assertEqual(ease_out(1.0), 1.0)
        self.assertLess(ease_out(0.5), 0.9)
        self.assertGreater(ease_out(0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
