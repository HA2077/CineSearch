"""Tests for the GUI formatting and colour helpers, plus the dropdown arrow."""

from __future__ import annotations

import unittest

from src.app import (
    MODELS,
    SETUP_MODES,
    SETUPS,
    CineSearchApp,
    field_breakdown,
    mix,
    placeholder_copy,
    snippet,
    trace_parts,
)
from src.rankers import MODELS as RANKING_MODELS, MODES


def _tk_available() -> bool:
    """Report whether a Tk window can be opened here (Tk installed and a display)."""
    try:
        import tkinter

        root = tkinter.Tk()
    except Exception:  # noqa: BLE001 - any failure means "skip the GUI test"
        return False
    root.destroy()
    return True


TK_AVAILABLE = _tk_available()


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

    def test_every_model_label_names_a_model_the_engine_accepts(self) -> None:
        """Verify the two model labels map onto the engine's own model names.

        The engine rejects anything outside :data:`src.rankers.MODELS`, so a
        typo in a label's value would turn the TF-IDF selector into a crash.
        """
        self.assertEqual(tuple(MODELS.values()), RANKING_MODELS)
        self.assertEqual(len(MODELS), len(RANKING_MODELS))


@unittest.skipUnless(TK_AVAILABLE, "needs Tk and a display")
class DropdownArrowTests(unittest.TestCase):
    def test_the_chevron_is_drawn_rather_than_a_font_glyph(self) -> None:
        """Verify the styled menu carries a drawn arrow, not CTk's glyph.

        CTk draws the arrow as text in ``CustomTkinter_shapes_font`` and only
        registers that font on Windows, so anywhere else the button renders a
        literal ``Y``. Styling must replace the glyph with the line.
        """
        import tkinter

        import customtkinter as ctk

        root = ctk.CTk()
        try:
            menu = ctk.CTkOptionMenu(root, values=[SETUPS[0], SETUPS[1]])
            menu.grid(row=0, column=0)
            root.update()
            CineSearchApp._style_dropdown(menu)
            root.update()
            items = menu._canvas.find_withtag("dropdown_arrow")
            self.assertEqual(len(items), 1)
            self.assertEqual(menu._canvas.type(items[0]), "line")
            # CTkCanvas.coords swallows the getter's return value, so read it
            # through the plain Canvas method.
            self.assertEqual(len(tkinter.Canvas.coords(menu._canvas, items[0])), 6)
            self.assertEqual(float(menu._canvas.itemcget(items[0], "width")), 2.0)
        finally:
            root.destroy()


class ColourTests(unittest.TestCase):
    def test_mix_interpolates_between_endpoints(self) -> None:
        """Verify colour blending hits both endpoints and the midpoint."""
        self.assertEqual(mix("#000000", "#ffffff", 0.0), "#000000")
        self.assertEqual(mix("#000000", "#ffffff", 1.0), "#ffffff")
        self.assertEqual(mix("#0a0b0d", "#111419", 0.5), "#0e1013")


class _VarStub:
    """Stand-in for a Tk variable holding one fixed value."""

    def __init__(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        """Return the held value."""
        return self.value


class _WidgetStub:
    """Stand-in for a widget that only has to accept ``configure``."""

    def configure(self, **_kwargs: object) -> None:
        """Accept and ignore a configuration call."""


class _EngineStub:
    """Record what the GUI asks the search engine to run."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def search(self, query: str, **kwargs: object) -> dict[str, object]:
        """Record one search call and return an empty result set."""
        self.calls.append({"query": query, **kwargs})
        return {
            "query_trace": {
                "tokens": ["ghost"],
                "stems": ["ghost"],
                "expanded_terms": [],
            },
            "results": [],
        }


class _AppStub:
    """The slice of the app that ``_on_search`` touches, with no Tk window."""

    def __init__(self, model: str, setup: str, region: str = "All") -> None:
        self.query = _VarStub("ghost")
        self.model_var = _VarStub(model)
        self.setup_var = _VarStub(setup)
        self.region_var = _VarStub(region)
        self.latency = _WidgetStub()
        self.count = _WidgetStub()
        self.engine = _EngineStub()
        self.phase = "start"
        self._strip_trace = ("", "", "")

    def _draw_strip(self) -> None:
        """Skip the canvas repaint."""

    def _render(self, results: list) -> None:
        """Record the rendered result list."""
        self.rendered = results


class _ControlStub:
    """The slice of the app that ``_on_control_change`` touches."""

    def __init__(self, query: str) -> None:
        self.query = _VarStub(query)
        self.searches = 0

    def _on_search(self, _event: object = None) -> str:
        """Count one re-run of the last query."""
        self.searches += 1
        return "break"


class SelectorWiringTests(unittest.TestCase):
    def test_every_setup_and_model_reaches_the_engine(self) -> None:
        """Verify both models and all three setups arrive at the engine.

        Issue #8's acceptance criterion is the GUI selector switching across
        all three setups for both models, so this drives the real handler and
        checks what the engine was asked to run.
        """
        for model in MODELS:
            for setup in SETUPS:
                stub = _AppStub(model, setup)
                CineSearchApp._on_search(stub)
                call = stub.engine.calls[-1]
                self.assertEqual(call["query"], "ghost", setup)
                self.assertEqual(call["model"], MODELS[model], setup)
                self.assertEqual(call["mode"], SETUP_MODES[setup], setup)
                self.assertIsNone(call["region"], setup)

    def test_the_region_selector_reaches_the_engine(self) -> None:
        """Verify a chosen region is passed through and ``All`` means none."""
        stub = _AppStub("BM25", SETUPS[0], region="Egyptian")
        CineSearchApp._on_search(stub)
        self.assertEqual(stub.engine.calls[-1]["region"], "Egyptian")

    def test_a_selector_change_reruns_the_last_query(self) -> None:
        """Verify changing a selector re-runs the query the box already holds.

        The README promises the model, setup and region selectors all rerun,
        and an empty box must stay put instead of searching for nothing.
        """
        stub = _ControlStub("ghost")
        CineSearchApp._on_control_change(stub)
        self.assertEqual(stub.searches, 1)
        blank = _ControlStub("   ")
        CineSearchApp._on_control_change(blank)
        self.assertEqual(blank.searches, 0)


if __name__ == "__main__":
    unittest.main()
