"""Tests for GUI helpers, selector wiring and the 6.0 window behavior."""

from __future__ import annotations

import inspect
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.app import (
    MODELS,
    SETUPS,
    SETUP_MODES,
    TOP_K,
    CineSearchApp,
    field_breakdown,
    measure,
    reduced_motion,
    snippet,
    trace_parts,
)
from src.rankers import MODES as ENGINE_MODES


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


class SelectorTests(unittest.TestCase):
    def test_setup_labels_map_to_engine_modes(self) -> None:
        """Verify every setup label selects a real engine mode."""
        self.assertEqual(len(SETUPS), len(ENGINE_MODES))
        self.assertEqual(list(SETUP_MODES.values()), list(ENGINE_MODES))

    def test_search_passes_model_mode_region_and_limit(self) -> None:
        """Verify all four selectors reach the engine in one search call."""
        engine = Mock()
        engine.search.return_value = {
            "results": [{"doc_id": 1}],
            "query_trace": {"tokens": ["car"], "stems": ["car"], "expanded_terms": []},
        }
        app = SimpleNamespace(
            query=SimpleNamespace(get=lambda: " car chase "),
            model_var=SimpleNamespace(get=lambda: "BM25"),
            setup_var=SimpleNamespace(get=lambda: SETUPS[2]),
            region_var=SimpleNamespace(get=lambda: "Egyptian"),
            engine=engine,
            latency=Mock(),
            count=Mock(),
            _draw_strip=Mock(),
            _show_placeholder=Mock(),
            _render_results=Mock(),
        )
        CineSearchApp._on_search(app)
        kwargs = engine.search.call_args.kwargs
        self.assertEqual(engine.search.call_args.args, ("car chase",))
        self.assertEqual(kwargs["model"], MODELS["BM25"])
        self.assertEqual(kwargs["mode"], SETUP_MODES[SETUPS[2]])
        self.assertEqual(kwargs["region"], "Egyptian")
        self.assertEqual(kwargs["top_k"], TOP_K)
        app._render_results.assert_called_once()


class WindowTests(unittest.TestCase):
    def test_start_placeholder_copy(self) -> None:
        """Verify the start state keeps its title and description."""
        app = SimpleNamespace(
            phase_caption=Mock(),
            phase_headline=Mock(),
            phase_sub=Mock(),
            results=Mock(),
            placeholder=Mock(),
        )
        CineSearchApp._show_placeholder(app, "start")
        self.assertEqual(
            app.phase_headline.configure.call_args.kwargs["text"],
            "Describe a plot, a character or a mood.",
        )
        self.assertEqual(
            app.phase_caption.configure.call_args.kwargs["text"], "START HERE"
        )

    def test_maximize_uses_platform_specific_attribute(self) -> None:
        """Verify Linux zooms via -zoomed while other systems use state()."""
        app = SimpleNamespace(attributes=Mock(), state=Mock())
        with patch("src.app.sys.platform", "linux"):
            CineSearchApp._maximize_window(app)
        app.attributes.assert_called_once_with("-zoomed", True)
        app.state.assert_not_called()

        app = SimpleNamespace(attributes=Mock(), state=Mock())
        with patch("src.app.sys.platform", "win32"):
            CineSearchApp._maximize_window(app)
        app.state.assert_called_once_with("zoomed")
        app.attributes.assert_not_called()

    def test_centered_grid_and_delayed_maximize_are_wired(self) -> None:
        """Verify the window sets spacer columns and schedules maximization."""
        source = inspect.getsource(CineSearchApp.__init__)
        self.assertIn("grid_columnconfigure(2, weight=1)", source)
        self.assertIn("minsize=960", source)
        self.assertIn("self.after(0, self._maximize_window)", source)

    def test_reduced_motion_environment_override(self) -> None:
        """Verify CINESEARCH_MOTION forces motion on without Windows APIs."""
        with patch.dict(os.environ, {"CINESEARCH_MOTION": "1"}):
            self.assertFalse(reduced_motion())

    def test_private_ctk_patches_are_gone(self) -> None:
        """Verify the 5.x workarounds were removed from the window class."""
        source = inspect.getsource(CineSearchApp)
        for name in ("_style_dropdown", "_bind_wheel", "_on_wheel", "_apply_wheel"):
            self.assertNotIn(f"def {name}", source)
        for marker in ("Button-4", "Button-5", "_draw_engine", "bind_all"):
            self.assertNotIn(marker, source)

    def test_measure_cache_includes_font_size(self) -> None:
        """Verify different font sizes no longer share a measurement."""
        small = SimpleNamespace(
            name="Mono", cget=lambda key: -10, measure=lambda t: len(t) * 10
        )
        large = SimpleNamespace(
            name="Mono", cget=lambda key: -20, measure=lambda t: len(t) * 20
        )
        text = "size-cache-probe"
        self.assertEqual(measure(small, text), len(text) * 10)
        self.assertEqual(measure(large, text), len(text) * 20)


if __name__ == "__main__":
    unittest.main()
