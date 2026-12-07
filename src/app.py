"""CustomTkinter desktop GUI for the CineSearch retrieval demo.

The window is a thin shell over :class:`src.rankers.SearchEngine`: it renders
the query trace so the NLP pipeline is visible during the live demo and shows
one card per ranked document with its score and per-field hit counts.

Visual language: near-black canvas, one warm accent, hairline borders, and a
three-tier type ramp (semibold headings, regular body, mono for numbers and
metadata). Result cards are built once and reused, and text fades in on a
stagger unless the OS asks for reduced motion.

Card text uses plain ``tk`` labels: they render identically to ``CTkLabel`` on a
solid surface but construct ~12x faster, which keeps a search under 100 ms.
"""

from __future__ import annotations

import ctypes
import os
import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any

import customtkinter as ctk

from src.rankers import SearchEngine

# --- tokens ---------------------------------------------------------------
BG = "#0A0B0D"
SURFACE = "#111419"
SURFACE_HI = "#1A1F27"
HAIRLINE = "#262C36"
TEXT = "#F5F7FA"
TEXT_2 = "#B9C0CA"
MUTED = "#7C8492"
ACCENT = "#E7B24F"
ACCENT_HI = "#F2C46B"
ACCENT_DIM = "#33290F"

MOTION_MS = 190
STAGGER_MS = 26
FRAME_MS = 16

MODELS: dict[str, str] = {"BM25": "bm25", "TF-IDF Cosine": "tfidf"}
SETUPS = (
    "Setup 1: Baseline",
    "Setup 2: Synonym Expansion",
    "Setup 3: Field Weighting + Expansion",
)
REGIONS = ("All", "International", "Egyptian")
TOP_K = 10
SNIPPET_CHARS = 260


# --- helpers --------------------------------------------------------------
def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and truncate an overview on a word boundary.

    Args:
        text: Raw overview from the catalog.
        limit: Maximum number of characters kept.

    Returns:
        Single-line text of at most ``limit`` characters.
    """
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    head = collapsed[: limit - 1]
    return (head[: head.rfind(" ")] if " " in head else head).rstrip(",;:") + "\u2026"


def trace_parts(trace: dict[str, Any]) -> tuple[str, str, str]:
    """Return the three segments of the preprocessing strip.

    Args:
        trace: ``query_trace`` mapping returned by ``SearchEngine.search``.

    Returns:
        ``(tokens, stems, expanded)`` display strings.
    """
    tokens = " ".join(trace["tokens"][:12]) or "\u2014"
    stems = ", ".join(dict.fromkeys(trace["stems"])) or "\u2014"
    expanded = ", ".join(trace["expanded_terms"]) or "none"
    return tokens, stems, expanded


def field_breakdown(result: dict[str, Any]) -> str:
    """Render the matched terms and per-field hit counts of one result.

    Args:
        result: Single ranked result from ``SearchEngine.search``.

    Returns:
        Line such as ``Matched: chemistri | Fields: Title(0), Keywords(0)...``.
    """
    matched = ", ".join(result["matched_terms"]) or "none"
    counts = ", ".join(
        f"{field.title()}({len(result['field_hits'][field])})"
        for field in result["field_hits"]
    )
    return f"Matched: {matched}    Fields: {counts}"


def mix(start: str, end: str, t: float) -> str:
    """Blend two ``#rrggbb`` colours by ``t`` in ``[0, 1]``.

    Args:
        start: Colour at ``t == 0``.
        end: Colour at ``t == 1``.
        t: Blend position.

    Returns:
        Hex colour string.
    """
    pairs = zip(
        (int(start[1:3], 16), int(start[3:5], 16), int(start[5:7], 16)),
        (int(end[1:3], 16), int(end[3:5], 16), int(end[5:7], 16)),
    )
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * t) for a, b in pairs)


def ease_out(t: float) -> float:
    """Decelerating easing curve for entrances."""
    return 1 - (1 - t) ** 3


def reduced_motion() -> bool:
    """Report whether the OS animation setting is turned off.

    ``CINESEARCH_MOTION=1`` forces motion on, which is useful for demoing on a
    session (remote desktop, VM) that reports client-area animation as off.

    Returns:
        ``True`` when animations should be skipped, else ``False``.
    """
    if os.environ.get("CINESEARCH_MOTION") == "1":
        return False
    try:
        enabled = ctypes.c_int(1)
        ctypes.windll.user32.SystemParametersInfoW(  # type: ignore[attr-defined]
            0x1042, 0, ctypes.byref(enabled), 0
        )
        return not enabled.value
    except Exception:  # non-Windows or restricted: assume motion is fine
        return False


class _Card:
    """One ranked result, built once and refilled on every search."""

    def __init__(self, parent: Any, fonts: dict[str, tuple[str, int]]) -> None:
        """Create the empty card widgets.

        Args:
            parent: Scrollable frame that owns the card.
            fonts: Font tuples keyed by role.

        Returns:
            None.
        """
        self.fonts = fonts
        self.fade: list[tuple[tk.Label, str, str]] = []
        self.shell = tk.Frame(
            parent,
            bg=SURFACE,
            highlightbackground=HAIRLINE,
            highlightthickness=1,
            bd=0,
        )
        self.shell.grid_columnconfigure(2, weight=1)

        self.rank = self._label(self.shell, MUTED, "rank", width=3)
        self.rank.grid(row=0, column=0, rowspan=3, padx=(18, 12), pady=18, sticky="n")
        tk.Frame(self.shell, bg=HAIRLINE, width=1).grid(
            row=0, column=1, rowspan=3, sticky="ns", pady=16
        )

        heading = tk.Frame(self.shell, bg=SURFACE)
        heading.grid(row=0, column=2, sticky="w", padx=(16, 0), pady=(16, 0))
        self.title = self._label(heading, TEXT, "title")
        self.title.pack(side="left")
        self.year = self._label(heading, MUTED, "year")
        self.year.pack(side="left", padx=(10, 0), pady=(3, 0))

        score_box = tk.Frame(self.shell, bg=SURFACE)
        score_box.grid(row=0, column=3, sticky="ne", padx=(12, 18), pady=(14, 0))
        self.score = self._label(score_box, TEXT_2, "score")
        self.score.pack(anchor="e")
        self.score_caption = self._label(score_box, MUTED, "caption", text="SCORE")
        self.score_caption.pack(anchor="e")

        self.badges = tk.Frame(self.shell, bg=SURFACE)
        self.badges.grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(16, 18), pady=(8, 0)
        )
        self.tags = [self._tag(self.badges) for _ in range(5)]

        self.overview = self._label(self.shell, TEXT_2, "body")
        self.overview.grid(
            row=2, column=2, columnspan=2, sticky="ew", padx=(16, 18), pady=(10, 0)
        )
        self.breakdown = self._label(self.shell, MUTED, "meta")
        self.breakdown.grid(
            row=3, column=2, columnspan=2, sticky="ew", padx=(16, 18), pady=(10, 16)
        )
        self.base_fade = list(self.fade)

    def _label(
        self,
        parent: Any,
        color: str,
        role: str,
        text: str = "",
        width: int | None = None,
    ) -> tk.Label:
        """Create a card label in ``color`` and register it for the fade."""
        label = tk.Label(
            parent,
            text=text,
            bg=SURFACE,
            fg=color,
            font=self.fonts[role],
            anchor="w",
            justify="left",
            width=width,
            bd=0,
            padx=0,
            pady=0,
        )
        self.fade.append((label, SURFACE, color))
        return label

    def _tag(self, parent: Any) -> tk.Label:
        """Create one reusable metadata tag."""
        return tk.Label(
            parent,
            text="",
            bg=SURFACE_HI,
            fg=TEXT_2,
            font=self.fonts["tag"],
            bd=0,
            padx=8,
            pady=3,
        )

    def show(self, rank: int, result: dict[str, Any], wrap: int) -> None:
        """Fill the card with one ranked result.

        Args:
            rank: 1-based position in the displayed list.
            result: Ranked result from ``SearchEngine.search``.
            wrap: Wrap width for the text column.

        Returns:
            None.
        """
        self.rank.configure(text=f"{rank:02d}")
        self.title.configure(text=result["title"])
        self.year.configure(text=str(result["year"]))
        self.score.configure(text=f"{result['score']:.4f}")
        self.overview.configure(text=snippet(result["overview"]), wraplength=wrap)
        self.breakdown.configure(text=field_breakdown(result), wraplength=wrap)

        badges = [
            (result["type"].upper(), TEXT_2),
            (result["region"].upper(), ACCENT if result["region"] == "Egyptian" else TEXT_2),
        ]
        badges += [(genre.upper(), MUTED) for genre in result["genres"][:3]]
        for tag, (text, color) in zip(self.tags, badges):
            tag.configure(text=text, fg=color)
            tag.pack(side="left", padx=(0, 6))
        for tag in self.tags[len(badges):]:
            tag.pack_forget()

        self.fade = list(self.base_fade)
        self.fade.extend(
            (tag, SURFACE_HI, color) for tag, (_, color) in zip(self.tags, badges)
        )

    def begin_fade(self) -> None:
        """Push every label back to its start colour."""
        for label, start, _final in self.fade:
            label.configure(fg=start)

    def step_fade(self, t: float) -> None:
        """Advance the fade to position ``t`` in ``[0, 1]``."""
        for label, start, final in self.fade:
            label.configure(fg=mix(start, final, t))


class CineSearchApp(ctk.CTk):
    """Dark-mode search window: control bar, trace strip and result cards."""

    def __init__(self, engine: SearchEngine | None = None) -> None:
        """Build the window and load the index.

        Args:
            engine: Prebuilt engine for tests; loaded from disk when omitted.

        Returns:
            None.
        """
        super().__init__(fg_color=BG)
        self.engine = engine or SearchEngine()
        self.motion = not reduced_motion()
        self._resolve_fonts()
        self._window_fade_in()

        self.title("CineSearch")
        self.geometry("1040x820")
        self.minsize(900, 620)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(5, weight=1)
        self.bind("<Configure>", self._on_resize)
        self._build_header()
        self._build_search_bar()
        self._build_controls()
        self._build_strip()
        self._build_results_header()
        self.results_frame = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            border_width=0,
            scrollbar_button_color=HAIRLINE,
            scrollbar_button_hover_color=MUTED,
        )
        self.results_frame.grid(
            row=5, column=0, sticky="nsew", padx=28, pady=(0, 24)
        )
        self.results_frame.grid_columnconfigure(0, weight=1)
        self.cards = [_Card(self.results_frame, self.fonts) for _ in range(TOP_K)]
        self.generation = 0

    # --- construction -----------------------------------------------------
    def _resolve_fonts(self) -> None:
        """Pick installed families and build the type ramp."""
        available = set(tkfont.families(self))
        sans = self._first(available, "Segoe UI Variable Text", "Segoe UI", "Arial")
        semibold = self._first(
            available, "Segoe UI Variable Display", "Segoe UI Semibold", sans
        )
        mono = self._first(available, "Cascadia Mono", "Consolas", "Courier New")
        self.families = {"sans": sans, "semibold": semibold, "mono": mono}
        self.fonts = {
            "title": (semibold, 17),
            "rank": (mono, 17),
            "year": (mono, 12),
            "score": (mono, 14),
            "caption": (mono, 9),
            "body": (sans, 13),
            "meta": (mono, 11),
            "tag": (mono, 10),
        }

    @staticmethod
    def _first(available: set[str], *candidates: str) -> str:
        """Return the first installed family from ``candidates``."""
        for family in candidates:
            if family in available:
                return family
        return candidates[-1]

    def _ctk_font(self, size: int, *, mono: bool = False, semibold: bool = False) -> ctk.CTkFont:
        """Build a CTk font for chrome widgets (entries, buttons, menus)."""
        family = self.families["mono" if mono else ("semibold" if semibold else "sans")]
        return ctk.CTkFont(family=family, size=size)

    def _caption(self, parent: Any, text: str, color: str = MUTED) -> ctk.CTkLabel:
        """Build a small uppercase mono caption label."""
        return ctk.CTkLabel(
            parent,
            text=text.upper(),
            font=self._ctk_font(10, mono=True),
            text_color=color,
        )

    def _build_header(self) -> None:
        """Add the wordmark, subtitle and latency readout."""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 0))
        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        self._caption(brand, "Offline IR search").pack(anchor="w")
        ctk.CTkLabel(
            brand,
            text="CineSearch",
            font=self._ctk_font(26, semibold=True),
            text_color=TEXT,
        ).pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(
            brand,
            text="1,999 Hollywood and Egyptian titles \u00b7 BM25 and TF-IDF cosine",
            font=self._ctk_font(12),
            text_color=MUTED,
        ).pack(anchor="w", pady=(4, 0))

        readout = ctk.CTkFrame(header, fg_color="transparent")
        readout.grid(row=0, column=1, sticky="ne")
        self.latency = ctk.CTkLabel(
            readout, text="\u2014", font=self._ctk_font(22, mono=True), text_color=TEXT
        )
        self.latency.pack(anchor="e")
        self._caption(readout, "Search ms").pack(anchor="e")

    def _build_search_bar(self) -> None:
        """Add the plot entry, Enter binding and Search button."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=28, pady=(22, 0))
        bar.grid_columnconfigure(0, weight=1)
        self.query = ctk.CTkEntry(
            bar,
            height=46,
            corner_radius=10,
            border_width=1,
            border_color=HAIRLINE,
            fg_color=SURFACE,
            text_color=TEXT,
            placeholder_text_color=MUTED,
            font=self._ctk_font(14),
            placeholder_text="Describe a movie or series plot\u2026",
        )
        self.query.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.query.bind("<Return>", self._on_search)
        self.query.bind("<FocusIn>", lambda _e: self.query.configure(border_color=ACCENT))
        self.query.bind("<FocusOut>", lambda _e: self.query.configure(border_color=HAIRLINE))
        ctk.CTkButton(
            bar,
            text="Search",
            width=118,
            height=46,
            corner_radius=10,
            fg_color=ACCENT,
            hover_color=ACCENT_HI,
            text_color="#14100A",
            font=self._ctk_font(14, semibold=True),
            command=self._on_search,
        ).grid(row=0, column=1)

    def _build_controls(self) -> None:
        """Add the model, experiment-setup and region selectors."""
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=28, pady=(16, 0))
        self.model_var = ctk.StringVar(value="BM25")
        self.setup_var = ctk.StringVar(value=SETUPS[0])
        self.region_var = ctk.StringVar(value=REGIONS[0])
        groups = (
            ("Model", self.model_var, list(MODELS), 150),
            ("Experiment setup", self.setup_var, list(SETUPS), 300),
            ("Region", self.region_var, list(REGIONS), 160),
        )
        for index, (label, variable, values, width) in enumerate(groups):
            group = ctk.CTkFrame(controls, fg_color="transparent")
            group.grid(row=0, column=index, sticky="w", padx=(0 if index == 0 else 22, 0))
            self._caption(group, label).pack(anchor="w", pady=(0, 6))
            ctk.CTkOptionMenu(
                group,
                variable=variable,
                values=values,
                width=width,
                height=34,
                corner_radius=8,
                fg_color=SURFACE,
                button_color=SURFACE_HI,
                button_hover_color=HAIRLINE,
                text_color=TEXT,
                dropdown_fg_color=SURFACE_HI,
                dropdown_hover_color=HAIRLINE,
                dropdown_text_color=TEXT,
                font=self._ctk_font(12),
                dropdown_font=self._ctk_font(12),
                anchor="w",
                command=self._on_control_change,
            ).pack(anchor="w")

    def _build_strip(self) -> None:
        """Add the preprocessing transparency strip."""
        strip = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=10)
        strip.grid(row=3, column=0, sticky="ew", padx=28, pady=(18, 0))
        inner = ctk.CTkFrame(strip, fg_color="transparent")
        inner.pack(fill="x", padx=16, pady=12)
        self._caption(inner, "Pipeline", ACCENT).pack(side="left", padx=(0, 14))
        self.trace_tokens = ctk.CTkLabel(
            inner, text="\u2014", font=self._ctk_font(11, mono=True), text_color=TEXT_2
        )
        self.trace_tokens.pack(side="left")
        ctk.CTkLabel(
            inner, text="\u2192", font=self._ctk_font(11, mono=True), text_color=MUTED
        ).pack(side="left", padx=10)
        self.trace_stems = ctk.CTkLabel(
            inner, text="\u2014", font=self._ctk_font(11, mono=True), text_color=ACCENT
        )
        self.trace_stems.pack(side="left")
        ctk.CTkLabel(
            inner, text="\u00b7", font=self._ctk_font(11, mono=True), text_color=MUTED
        ).pack(side="left", padx=10)
        self.trace_expanded = ctk.CTkLabel(
            inner, text="expanded: none", font=self._ctk_font(11, mono=True), text_color=MUTED
        )
        self.trace_expanded.pack(side="left")

    def _build_results_header(self) -> None:
        """Add the results heading and the live result count."""
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=4, column=0, sticky="ew", padx=28, pady=(22, 10))
        row.grid_columnconfigure(0, weight=1)
        self._caption(row, "Ranked results", TEXT_2).grid(row=0, column=0, sticky="w")
        self.count = ctk.CTkLabel(
            row, text="0", font=self._ctk_font(11, mono=True), text_color=MUTED
        )
        self.count.grid(row=0, column=1, sticky="e")

    # --- behaviour --------------------------------------------------------
    def _on_control_change(self, _value: str | None = None) -> None:
        """Re-run the current query when a selector changes."""
        if self.query.get().strip():
            self._on_search()

    def _on_search(self, _event: Any = None) -> str:
        """Search the current query and repaint the strip and result cards.

        Args:
            _event: Optional Tk event from the Enter binding.

        Returns:
            ``"break"`` so Enter does not propagate further.
        """
        query = self.query.get().strip()
        if not query:
            self.latency.configure(text="\u2014")
            return "break"

        model = MODELS[self.model_var.get()]
        setup = self.setup_var.get()
        region = self.region_var.get()
        started = time.perf_counter()
        output = self.engine.search(
            query, model=model, top_k=TOP_K if region == "All" else TOP_K * 5
        )
        elapsed = (time.perf_counter() - started) * 1000
        results = [
            result
            for result in output["results"]
            if region == "All" or result["region"] == region
        ][:TOP_K]

        tokens, stems, expanded = trace_parts(output["query_trace"])
        self.trace_tokens.configure(text=tokens)
        self.trace_stems.configure(text=stems)
        self.trace_expanded.configure(text=f"expanded: {expanded}")
        self.latency.configure(text=f"{elapsed:.1f}")
        note = "" if setup == SETUPS[0] else " \u00b7 setup pending #7/#8"
        self.count.configure(text=f"{len(results)}{note}")
        self._render(results)
        return "break"

    def _render(self, results: list[dict[str, Any]]) -> None:
        """Refill the pooled cards with the current results."""
        wrap = self._wrap_width()
        self.generation += 1
        generation = self.generation
        for index, card in enumerate(self.cards):
            if index >= len(results):
                card.shell.grid_remove()
                continue
            card.show(index + 1, results[index], wrap)
            card.shell.grid(row=index, column=0, sticky="ew", pady=(0, 12))
            if self.motion:
                card.begin_fade()
                self.after(
                    index * STAGGER_MS, lambda c=card, g=generation: self._fade(c, g)
                )
        # CTkScrollableFrame exposes no public scroll API, so reach the canvas.
        self.results_frame._parent_canvas.yview_moveto(0.0)

    def _fade(self, card: _Card, generation: int) -> None:
        """Fade one card's text in over ``MOTION_MS``.

        Args:
            card: Card to animate.
            generation: Render id; a newer render cancels this fade.

        Returns:
            None.
        """
        frames = max(1, MOTION_MS // FRAME_MS)

        def step(frame: int) -> None:
            if generation != self.generation:
                return
            card.step_fade(ease_out(frame / frames))
            if frame < frames:
                self.after(FRAME_MS, step, frame + 1)

        step(1)

    def _wrap_width(self) -> int:
        """Wrap width that fits a card's text column at the current window size."""
        return max(320, self.winfo_width() - 195)

    def _on_resize(self, event: Any) -> None:
        """Re-wrap card text when the window width changes."""
        if event.widget is not self:
            return
        width = max(320, event.width - 195)
        for card in self.cards:
            for label in (card.overview, card.breakdown):
                if abs(int(label.cget("wraplength")) - width) > 8:
                    label.configure(wraplength=width)

    def _window_fade_in(self) -> None:
        """Fade the window in on launch unless motion is reduced."""
        if not self.motion:
            return
        try:
            self.attributes("-alpha", 0.0)
        except Exception:
            return
        for step in range(1, 11):
            self.after(step * 16, lambda a=step / 10: self.attributes("-alpha", a))


def main() -> None:
    """Launch the desktop GUI."""
    ctk.set_appearance_mode("dark")
    CineSearchApp().mainloop()


if __name__ == "__main__":
    main()
