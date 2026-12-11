"""CustomTkinter desktop window for the CineSearch retrieval demo.

Two jobs: show what the preprocessing did with the query, and show the ranked
documents with their scores and per-field hit counts.

Layout is grid from the root down to the badges inside a card. The result list
is a CTkScrollableFrame full of card frames; Tk sends the wheel to the widget
under the cursor, so the wheel is bound on every card and on every widget
inside a card as well, otherwise scrolling stops the moment the pointer is over
a title or an overview.
"""

from __future__ import annotations

import ctypes
import os
import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any

import customtkinter as ctk

from src.preprocessing import stem_tokens
from src.rankers import MODELS as RANKING_MODELS, MODES as RANKING_MODES, SearchEngine

# =============================================================================
# Palette
# =============================================================================
# Four greys, lightest use wins: the window is the darkest, plates sit one step
# above it, borders one step above that. Nothing is pure black, so the cards
# read as raised rather than cut out.
BG = "#1E1F22"
SURFACE = "#2B2D31"
SURFACE_HI = "#383A40"
HAIRLINE = "#383A40"
TEXT = "#F2F3F5"
MUTED = "#B5BAC1"
ACCENT = "#F5C518"
INK = "#141414"

# --- motion ---------------------------------------------------------------
FRAME_MS = 16
WHEEL_PX = 46
HOVER_RATE = 16.0  # button and chip fills
CARET_RATE = 20.0  # carets and indicators

#: Display label -> engine model. The values must stay the names
#: :data:`src.rankers.MODELS` accepts, which ``tests/test_app.py`` checks.
MODELS: dict[str, str] = {"BM25": "bm25", "TF-IDF Cosine": "tfidf"}

SETUPS = (
    "Setup 1: Baseline",
    "Setup 2: Synonym Expansion",
    "Setup 3: Field Weighting + Expansion",
)
#: Each setup label selects one engine mode, in the order of
#: :data:`src.rankers.MODES`, so the selector cannot drift from the ranking code.
SETUP_MODES: dict[str, str] = dict(zip(SETUPS, RANKING_MODES))
REGIONS = ("All", "International", "Egyptian")
EXAMPLES = (
    "chemistry teacher cooks drugs",
    "haunted house and impostors",
    "a thief plans one last heist",
)
TOP_K = 10
SNIPPET_CHARS = 300


# =============================================================================
# Small helpers
# =============================================================================
def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and truncate an overview on a word boundary."""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    head = collapsed[: limit - 1]
    return (head[: head.rfind(" ")] if " " in head else head).rstrip(",;:") + "\u2026"


def trace_parts(trace: dict[str, Any]) -> tuple[str, str, str]:
    """Return the three segments of the preprocessing strip."""
    tokens = " ".join(trace["tokens"][:12]) or "\u2014"
    stems = ", ".join(dict.fromkeys(trace["stems"])) or "\u2014"
    expanded = ", ".join(trace["expanded_terms"]) or "none"
    return tokens, stems, expanded


def field_breakdown(result: dict[str, Any]) -> str:
    """Render the matched terms and per-field hit counts of one result."""
    matched = ", ".join(result["matched_terms"]) or "none"
    counts = ", ".join(
        f"{field.title()}({len(result['field_hits'][field])})"
        for field in result["field_hits"]
    )
    return f"Matched: {matched}    Fields: {counts}"


def rect_points(
    x1: float, y1: float, x2: float, y2: float, radius: float
) -> tuple[float, ...]:
    """Return the point list of a rounded rectangle with duplicated corners."""
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    return (
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    )


def round_rect(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    **kw: Any,
) -> int:
    """Draw a rounded rectangle as one chamfered polygon item.

    A smooth polygon would look nicer, but Tk drops pixels along the long
    vertical edges of a tall shape, so the strip uses the chamfer.
    """
    return canvas.create_polygon(
        rect_points(x1, y1, x2, y2, radius), smooth=False, **kw
    )


_MEASURED: dict[tuple[str, str], int] = {}


def measure(font: tkfont.Font, text: str) -> int:
    """Measure ``text`` in ``font``, cached per font resource."""
    key = (font.name, text)
    cached = _MEASURED.get(key)
    if cached is None:
        cached = _MEASURED[key] = font.measure(text)
    return cached


def fit_text(text: str, font: tkfont.Font, width: int) -> str:
    """Truncate ``text`` with an ellipsis so it measures within ``width``."""
    if width <= 0:
        return ""
    if measure(font, text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if measure(font, text[:mid] + "\u2026") <= width:
            low = mid
        else:
            high = mid - 1
    return text[:low] + "\u2026"


def reduced_motion() -> bool:
    """Report whether the OS animation setting is turned off."""
    if os.environ.get("CINESEARCH_MOTION") == "1":
        return False
    try:
        enabled = ctypes.c_int(1)
        ctypes.windll.user32.SystemParametersInfoW(  # type: ignore[attr-defined]
            0x1042, 0, ctypes.byref(enabled), 0
        )
        return not enabled.value
    except Exception:
        return False


# =============================================================================
# Window
# =============================================================================
class CineSearchApp(ctk.CTk):
    """Search window: search bar, pipeline strip and a scrollable result list."""

    # Card geometry, in pixels. Kept here so the card body and the wraplength
    # maths below cannot drift apart.
    META_W = 64
    SCORE_W = 96
    CARD_GAP = 10

    def __init__(self, engine: SearchEngine | None = None) -> None:
        """Build the window and load the index."""
        super().__init__(fg_color=BG)
        self.engine = engine or SearchEngine()
        self.motion = not reduced_motion()
        self._build_fonts()

        self.title("CineSearch")
        self.geometry("1240x900")
        self.minsize(1040, 720)
        self.update_idletasks()
        self._dark_titlebar()
        self.bind("<Map>", lambda _e: self._dark_titlebar(), add="+")

        # Only the result area grows; everything above it keeps its height.
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(5, weight=1)

        self._build_header()
        self._build_search_bar()
        self._build_controls()
        self._build_strip()
        self._build_results()

        # Slash focuses the field, Escape empties it and runs the empty search.
        self.bind_all("<KeyPress-slash>", self._focus_query)
        self.bind_all("<Escape>", self._clear_query)
        self._show_placeholder("start")
        if self.motion:
            self._fade_in()

    # =========================================================================
    # Layout
    # =========================================================================
    def _build_header(self) -> None:
        """Wordmark, subtitle and the latency readout."""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 0))
        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        brand.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            brand,
            text="CineSearch",
            font=self.fonts["display"],
            text_color=TEXT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            brand,
            text="1,999 Hollywood and Egyptian titles",
            font=self.fonts["small"],
            text_color=MUTED,
            anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        readout = ctk.CTkFrame(header, fg_color="transparent")
        readout.grid(row=0, column=1, sticky="e")
        readout.grid_columnconfigure(0, weight=1)
        self.latency = ctk.CTkLabel(
            readout,
            text="\u2014",
            font=self.fonts["readout"],
            text_color=MUTED,
            anchor="e",
        )
        self.latency.grid(row=0, column=0, sticky="e")
        self._caption(readout, "Search ms").grid(row=1, column=0, sticky="e")

    def _build_search_bar(self) -> None:
        """The plot field and its search button."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=32, pady=(24, 0))
        bar.grid_columnconfigure(0, weight=1)

        self.query = ctk.CTkEntry(
            bar,
            height=52,
            corner_radius=6,
            fg_color=SURFACE,
            border_width=1,
            border_color=HAIRLINE,
            text_color=TEXT,
            placeholder_text="Describe a movie or series plot\u2026",
            placeholder_text_color=MUTED,
            font=self.fonts["field"],
        )
        self.query.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.query.bind("<Return>", self._on_search)
        self.query.bind("<KP_Enter>", self._on_search)

        # CTkEntry is a frame around a real entry; the focus events land on the
        # inner widget, so the accent border is bound there.
        entry = getattr(self.query, "_entry", None)
        if entry is not None:
            entry.bind("<FocusIn>", self._focus_border, add="+")
            entry.bind("<FocusOut>", self._blur_border, add="+")

        ctk.CTkButton(
            bar,
            text="SEARCH",
            width=160,
            height=52,
            corner_radius=4,
            border_width=0,
            fg_color=ACCENT,
            hover_color="#FFD84A",
            text_color=INK,
            font=self.fonts["button"],
            command=self._on_search,
        ).grid(row=0, column=1, sticky="e")

    def _build_controls(self) -> None:
        """Model, experiment setup and region selectors."""
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=32, pady=(18, 0))
        self.model_var = ctk.StringVar(value="BM25")
        self.setup_var = ctk.StringVar(value=SETUPS[0])
        self.region_var = ctk.StringVar(value=REGIONS[0])
        groups = (
            ("Model", self.model_var, list(MODELS), 170),
            ("Experiment setup", self.setup_var, list(SETUPS), 320),
            ("Region", self.region_var, list(REGIONS), 170),
        )
        for column, (label, variable, values, width) in enumerate(groups):
            group = ctk.CTkFrame(controls, fg_color="transparent")
            group.grid(
                row=0, column=column, sticky="w", padx=(0 if column == 0 else 24, 0)
            )
            group.grid_columnconfigure(0, weight=1)
            self._caption(group, label).grid(row=0, column=0, sticky="w", pady=(0, 6))
            menu = ctk.CTkOptionMenu(
                group,
                variable=variable,
                values=values,
                width=width,
                height=36,
                corner_radius=4,
                fg_color=SURFACE,
                button_color=SURFACE_HI,
                button_hover_color=HAIRLINE,
                text_color=TEXT,
                dropdown_fg_color=SURFACE,
                dropdown_hover_color=SURFACE_HI,
                dropdown_text_color=TEXT,
                font=self.fonts["control"],
                dropdown_font=self.fonts["control"],
                anchor="w",
                command=self._on_control_change,
            )
            menu.grid(row=1, column=0, sticky="w")
            self._style_dropdown(menu)

    def _build_strip(self) -> None:
        """The preprocessing strip under the controls."""
        self.strip = tk.Canvas(self, height=44, bg=BG, highlightthickness=0, bd=0)
        self.strip.grid(row=3, column=0, sticky="ew", padx=32, pady=(18, 0))
        self._strip_trace = ("", "", "")
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())
        self._draw_strip()

    def _build_results(self) -> None:
        """Heading, scrollable result list and the empty state."""
        heading = ctk.CTkFrame(self, fg_color="transparent")
        heading.grid(row=4, column=0, sticky="ew", padx=32, pady=(22, 8))
        heading.grid_columnconfigure(0, weight=1)
        self._caption(heading, "Ranked results", TEXT).grid(row=0, column=0, sticky="w")
        self.count = ctk.CTkLabel(
            heading, text="", font=self.fonts["small"], text_color=MUTED
        )
        self.count.grid(row=0, column=1, sticky="e")

        area = ctk.CTkFrame(self, fg_color="transparent")
        area.grid(row=5, column=0, sticky="nsew", padx=(32, 18), pady=(0, 26))
        area.grid_columnconfigure(0, weight=1)
        area.grid_rowconfigure(0, weight=1)

        # The list and the empty state share one grid cell; only one of them is
        # mapped at a time, so the switch never moves the heading above them.
        self.results = ctk.CTkScrollableFrame(
            area,
            fg_color="transparent",
            corner_radius=0,
            border_width=0,
            scrollbar_fg_color=BG,
            scrollbar_button_color=SURFACE_HI,
            scrollbar_button_hover_color=MUTED,
        )
        self.results.grid(row=0, column=0, sticky="nsew")
        self.results.grid_columnconfigure(0, weight=1)
        self._bind_wheel(self.results)
        frame_canvas = getattr(self.results, "_parent_canvas", None)
        if frame_canvas is not None:
            self._bind_wheel(frame_canvas)

        self.cards: list[dict[str, Any]] = []
        self._wheel_pending = 0
        self._wheel_job: str | None = None

        self.placeholder = ctk.CTkFrame(area, fg_color="transparent")
        self.placeholder.grid(row=0, column=0, sticky="nsew")
        self.placeholder.grid_columnconfigure(0, weight=1)
        self.placeholder.grid_rowconfigure(0, weight=1)
        self.placeholder.grid_rowconfigure(5, weight=1)
        self.phase_caption = ctk.CTkLabel(
            self.placeholder, text="", font=self.fonts["label"], text_color=ACCENT
        )
        self.phase_caption.grid(row=1, column=0, pady=(0, 6))
        self.phase_headline = ctk.CTkLabel(
            self.placeholder, text="", font=self.fonts["headline"], text_color=TEXT
        )
        self.phase_headline.grid(row=2, column=0)
        self.phase_sub = ctk.CTkLabel(
            self.placeholder, text="", font=self.fonts["small"], text_color=MUTED
        )
        self.phase_sub.grid(row=3, column=0, pady=(4, 18))

        chips = ctk.CTkFrame(self.placeholder, fg_color="transparent")
        chips.grid(row=4, column=0)
        for column, text in enumerate(EXAMPLES):
            ctk.CTkButton(
                chips,
                text=text,
                width=self.fonts["chip"].measure(text) + 26,
                height=32,
                corner_radius=4,
                border_width=1,
                border_color=HAIRLINE,
                fg_color="transparent",
                hover_color=SURFACE,
                text_color=MUTED,
                font=self.fonts["chip"],
                command=lambda value=text: self._run_example(value),
            ).grid(row=0, column=column, padx=(0 if column == 0 else 8, 0))

    # =========================================================================
    # Search callbacks
    # =========================================================================
    def _on_search(self, _event: Any = None) -> str:
        """Run the query, update the strip and repaint the list."""
        query = self.query.get().strip()
        if not query:
            self._show_empty_search()
            return "break"

        model = MODELS[self.model_var.get()]
        region = self.region_var.get()
        started = time.perf_counter()
        output = self.engine.search(
            query, model=model, top_k=TOP_K if region == "All" else TOP_K * 5
        )
        elapsed = (time.perf_counter() - started) * 1000

        # The engine always returns TOP_K results; the region filter can drop
        # some of them, so ask for more when a filter is on and slice back.
        results = [
            result
            for result in output["results"]
            if region == "All" or result["region"] == region
        ][:TOP_K]

        tokens, stems, expanded = trace_parts(output["query_trace"])
        self._strip_trace = (tokens, stems, expanded)
        self._draw_strip()
        self.latency.configure(text=f"{elapsed:.1f}", text_color=TEXT)

        # Setups 2 and 3 are menu entries only until #7 and #8 land. Saying so
        # in the header is cheaper than a dialog and keeps the demo honest.
        note = "" if self.setup_var.get() == SETUPS[0] else " \u00b7 setup pending #7/#8"
        self.count.configure(text=f"{len(results)} results{note}" if results else "")

        if not output["query_trace"]["stems"]:
            self._show_placeholder("filler")
        elif not results:
            self._show_placeholder("nomatch")
        else:
            self._render_results(results)
        return "break"

    def _show_empty_search(self) -> None:
        """Reset the readouts and go back to the start screen."""
        self.latency.configure(text="\u2014", text_color=MUTED)
        self.count.configure(text="")
        self._strip_trace = ("", "", "")
        self._draw_strip()
        self._show_placeholder("start")

    def _on_control_change(self, _value: str | None = None) -> None:
        """Re-run the current query when a selector changes."""
        if self.query.get().strip():
            self._on_search()

    def _run_example(self, text: str) -> None:
        """Put an example query in the field and run it."""
        self.query.delete(0, "end")
        self.query.insert(0, text)
        self.query.focus_set()
        self._on_search()

    def _focus_query(self, _event: Any = None) -> str | None:
        """Focus the field when ``/`` is pressed outside a text input."""
        if isinstance(self.focus_get(), (tk.Entry, tk.Text)):
            return None
        self.query.focus_set()
        return "break"

    def _clear_query(self, _event: Any = None) -> str | None:
        """Clear the query and return to the start state."""
        if not self.query.get():
            return None
        self.query.delete(0, "end")
        self._on_search()
        return "break"

    def _focus_border(self, _event: Any = None) -> None:
        """Light the field border while it has the caret."""
        self.query.configure(border_color=ACCENT)

    def _blur_border(self, _event: Any = None) -> None:
        """Drop the field border back to the hairline colour."""
        self.query.configure(border_color=HAIRLINE)

    # =========================================================================
    # Result cards
    # =========================================================================
    def _render_results(self, results: list[dict[str, Any]]) -> None:
        """Fill the card pool and snap the list back to the top.

        Cards are built once and reused. Creating ten cards of widgets costs
        about a second on this machine, and the demo searches repeatedly, so a
        second search only rewrites the text that changed.
    @staticmethod
    def _style_dropdown(menu: Any) -> None:
        """Strip the native menu border and draw a crisp chevron on the button.

        CTk draws the arrow as a glyph of its ``CustomTkinter_shapes_font``,
        and it registers that font on Windows only, so on any other machine the
        button shows a literal ``Y``. The chevron is a drawn line instead, at
        2 px with butt caps and the glyph's own geometry, so it needs no font
        and its edges stay sharp at any scale.
        """
        while len(self.cards) < len(results):
            self._build_card()
        best = max((result["score"] for result in results), default=0.0)
        for index, result in enumerate(results):
            self._fill_card(index, result, best)
        for index in range(len(results), len(self.cards)):
            self.cards[index]["card"].grid_remove()

        canvas = getattr(self.results, "_parent_canvas", None)
        if canvas is not None:
            # CTkScrollableFrame has no public scroll API; its canvas does.
            # The scrollregion only covers the new cards after the layout
            # settles, so the jump is repeated once the idle queue is empty.
            canvas.yview_moveto(0.0)
            self.after_idle(canvas.yview_moveto, 0.0)
        self.placeholder.grid_remove()
        self.results.grid()

    def _build_card(self) -> None:
        """Create one empty card, grid it and park it in the pool.

        The card plate is a CTk frame; its text is plain labels. A CTkLabel
        redraws its rounded background on every text change, which costs about
        2 ms per label, and a card has nine of them.
        """
        fonts = self.card_fonts
        card = ctk.CTkFrame(
            self.results,
            fg_color=SURFACE,
            corner_radius=8,
            border_width=1,
            border_color=HAIRLINE,
        )
        card.grid(row=len(self.cards), column=0, sticky="ew", pady=(0, self.CARD_GAP))
        card.grid_columnconfigure(1, weight=1)

        # Left gutter: the rank. The year already sits in the title.
        rank = tk.Label(
            card, text="", font=fonts["rank"], fg=MUTED, bg=SURFACE, anchor="w"
        )
        rank.grid(row=0, column=0, sticky="nw", padx=(16, 14), pady=(12, 0))

        title = tk.Label(
            card, text="", font=fonts["title"], fg=TEXT, bg=SURFACE, anchor="w",
            justify="left",
        )
        title.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=(12, 4))

        def chevron(x: float, y: float, size: float) -> bool:
            """Draw the arrow as a two-point-wide line, replacing CTk's glyph."""
            canvas = menu._canvas
            existing = canvas.find_withtag("dropdown_arrow")
            if existing and canvas.type(existing[0]) != "line":
                # CTk has already drawn its font glyph here; the tag alone does
                # not tell it apart from our line, so drop it by item type.
                canvas.delete(*existing)
                existing = ()
            if not existing:
                canvas.create_line(
                    0, 0, 0, 0, tags="dropdown_arrow",
                    width=2, capstyle=tk.BUTT, joinstyle=tk.MITER,
                )
                canvas.tag_raise("dropdown_arrow")
            half, rise = size / 2, size / 5
            canvas.coords(
                "dropdown_arrow",
                x - half, y - rise,
                x, y + rise,
                x + half, y - rise,
            )
            canvas.itemconfigure(
                "dropdown_arrow",
                fill=menu._apply_appearance_mode(menu._text_color),
                width=2,
            )
            return False

        try:
            menu._draw_engine.draw_dropdown_arrow = chevron
            # The menu drew its glyph while it was being constructed, so swap it
            # now rather than waiting for the next resize to call the patch.
            chevron(
                menu._apply_widget_scaling(
                    menu._current_width - menu._current_height / 2
                ),
                menu._apply_widget_scaling(menu._current_height / 2),
                menu._apply_widget_scaling(menu._current_height / 3),
            )
        except AttributeError:
            pass

        matched = tk.Label(
            card, text="", font=fonts["meta"], fg=MUTED, bg=SURFACE, anchor="w",
            justify="left", wraplength=700,
        )
        matched.grid(row=3, column=1, sticky="w", padx=(0, 12), pady=(0, 12))

        score = tk.Label(
            card, text="", font=fonts["score"], fg=MUTED, bg=SURFACE, anchor="e"
        )
        score.grid(row=0, column=2, sticky="e", padx=(0, 16), pady=(12, 0))

        slot = {
            "card": card,
            "rank": rank,
            "title": title,
            "pills": pills,
            "overview": overview,
            "matched": matched,
            "score": score,
        }
        self.cards.append(slot)
        self._bind_wheel(card)
        card.bind("<Configure>", lambda event, s=slot: self._wrap_card(event, s))

    def _fill_card(self, index: int, result: dict[str, Any], best: float) -> None:
        """Write one result into the card at ``index``."""
        slot = self.cards[index]
        slot["card"].grid()
        slot["rank"].configure(text=f"#{index + 1}", fg=TEXT if index == 0 else MUTED)
        slot["title"].configure(text=f"{result['title']} ({result['year']})")
        slot["score"].configure(
            text=f"{result['score']:.4f}", fg=TEXT if index == 0 else MUTED
        )

        entries = [
            (result["type"].upper(), MUTED),
            (
                result["region"].upper(),
                ACCENT if result["region"] == "Egyptian" else MUTED,
            ),
        ]
        entries += [(genre.upper(), MUTED) for genre in result["genres"][:3]]
        for position, pill in enumerate(slot["pills"]):
            if position < len(entries):
                text, colour = entries[position]
                pill.configure(text=text, fg=colour)
                pill.grid()
            else:
                pill.grid_remove()

        slot["overview"].configure(text=snippet(result["overview"]))
        slot["matched"].configure(text=field_breakdown(result))

    def _wrap_card(self, event: Any, slot: dict[str, Any]) -> None:
        """Keep the wrapped rows inside the card's current width.

        Configure fires for every child that is laid out, so the width is
        cached on each label and only rewritten when it actually changes.
        """
        width = max(240, event.width - self.META_W - self.SCORE_W - 60)
        for key in ("title", "overview", "matched"):
            label = slot[key]
            if getattr(label, "_wrapped", None) != width:
                label._wrapped = width  # type: ignore[attr-defined]
                label.configure(wraplength=width)


    # =========================================================================
    # Wheel scrolling
    # =========================================================================
    def _bind_wheel(self, widget: Any) -> None:
        """Bind the wheel on ``widget`` and everything inside it.

        Tk delivers <MouseWheel> to the widget under the pointer, not to the
        scrollable frame, so every title, badge and overview needs its own
        binding or the list stops scrolling when the pointer is over a card.
        """
        widget.bind("<MouseWheel>", self._on_wheel)
        widget.bind("<Button-4>", self._on_wheel)   # Linux wheel up
        widget.bind("<Button-5>", self._on_wheel)   # Linux wheel down
        for child in widget.winfo_children():
            self._bind_wheel(child)

    def _on_wheel(self, event: Any) -> str:
        """Bank the notch; the scroll itself runs at most once per frame."""
        if event.num == 4:
            self._wheel_pending -= 20
        elif event.num == 5:
            self._wheel_pending += 20
        else:
            self._wheel_pending += -int(event.delta / 6)
        if self._wheel_job is None:
            self._wheel_job = self.after(16, self._apply_wheel)
        return "break"

    def _apply_wheel(self) -> None:
        """Apply the banked scroll and let Tk finish the move before painting."""
        self._wheel_job = None
        step, self._wheel_pending = self._wheel_pending, 0
        if not step:
            return
        canvas = getattr(self.results, "_parent_canvas", None)
        if canvas is None:
            return
        canvas.yview_scroll(step, "units")
        canvas.update_idletasks()

    # =========================================================================
    # Empty states
    # =========================================================================
    def _show_placeholder(self, phase: str) -> None:
        """Swap the list for the empty state that matches the phase."""
        copy = {
            "start": (
                "START HERE",
                "Describe a plot, a character or a mood.",
                "The engine reads titles, keywords, genres and overviews.",
            ),
            "nomatch": (
                "NO MATCHES",
                "Nothing in the catalog matches that plot.",
                "Try fewer or more general words.",
            ),
            "filler": (
                "NO KEYWORDS",
                "That query is all filler words.",
                "Describe what happens, not just who or when.",
            ),
        }
        caption, headline, subline = copy.get(phase, copy["start"])
        self.phase_caption.configure(text=caption)
        self.phase_headline.configure(text=headline)
        self.phase_sub.configure(text=subline)
        self.results.grid_remove()
        self.placeholder.grid()

    # =========================================================================
    # Preprocessing strip
    # =========================================================================
    def _draw_strip(self) -> None:
        """Lay the trace out on the strip, truncating it to the width."""
        canvas = self.strip
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        round_rect(canvas, 0, 0, width, height, 6, fill=SURFACE, outline=HAIRLINE)
        label_font, text_font = self.strip_fonts["label"], self.strip_fonts["meta"]
        tokens, stems, expanded = self._strip_trace
        stems = "no content words" if stems in ("", "\u2014") else stems
        middle = height / 2
        x = 18
        canvas.create_text(
            x, middle, text="PIPELINE", anchor="w", font=label_font, fill=ACCENT
        )
        x += measure(label_font, "PIPELINE") + 18

        if not tokens:
            canvas.create_text(
                x, middle,
                text="run a query to see the tokeniser at work",
                anchor="w", font=text_font, fill=MUTED,
            )
            return

        arrow, dot = "\u2192", "\u00b7"
        gap = 10
        arrow_w = measure(text_font, arrow) + gap * 2
        expanded_text = f"expanded: {expanded}"
        room = width - 18 - x
        full_tokens = measure(text_font, tokens)
        full_stems = measure(text_font, stems)
        full_expanded = measure(text_font, expanded_text)

        # Wide window: show the whole trace. Narrow window: keep the tokens and
        # stems, and give the expansion whatever room is left over.
        if full_tokens + arrow_w + full_stems + arrow_w + full_expanded <= room:
            pieces = (
                (tokens, TEXT, gap),
                (arrow, MUTED, gap),
                (stems, ACCENT, gap),
                (dot, MUTED, gap),
                (expanded_text, MUTED, 0),
            )
        else:
            reserve = min(full_expanded, max(0, room // 3))
            space = room - arrow_w * 2 - reserve
            if space < 90:
                reserve, space = 0, room - arrow_w
                tail: tuple[tuple[str, str, int], ...] = ()
            else:
                tail = (
                    (dot, MUTED, gap),
                    (fit_text(expanded_text, text_font, reserve), MUTED, 0),
                )
            shown_tokens = fit_text(tokens, text_font, int(space * 0.55))
            shown_stems = fit_text(
                stems, text_font, space - measure(text_font, shown_tokens) - gap * 2
            )
            pieces = (
                (shown_tokens, TEXT, gap),
                (arrow, MUTED, gap),
                (shown_stems, ACCENT, gap),
            ) + tail

        for piece, colour, extra in pieces:
            canvas.create_text(
                x, middle, text=piece, anchor="w", font=text_font, fill=colour
            )
            x += measure(text_font, piece) + extra

    # =========================================================================
    # Type, chrome and menus
    # =========================================================================
    def _build_fonts(self) -> None:
        """Pick installed families and build both type ramps."""
        available = set(tkfont.families(self))
        sans = self._first(available, "Segoe UI Variable Text", "Segoe UI", "Arial")
        semibold = self._first(
            available, "Segoe UI Variable Display", "Segoe UI Semibold", sans
        )
        mono = self._first(available, "Cascadia Mono", "Consolas", "Courier New")
        self.families = {"sans": sans, "semibold": semibold, "mono": mono}

        # CTk fonts are used by CTk widgets; the strip draws on a plain canvas
        # and needs real Tk fonts for measuring.
        self.fonts = {
            "display": self._ctk_font(32, semibold=True),
            "label": self._ctk_font(10, mono=True),
            "small": self._ctk_font(11, mono=True),
            "control": self._ctk_font(13),
            "button": self._ctk_font(13, semibold=True),
            "field": self._ctk_font(15),
            "headline": self._ctk_font(20),
            "chip": self._ctk_font(11, mono=True),
            "readout": self._ctk_font(24, mono=True),
        }
        self.strip_fonts = {
            "label": tkfont.Font(self, family=mono, size=10),
            "meta": tkfont.Font(self, family=mono, size=11),
        }
        self.card_fonts = {
            "rank": tkfont.Font(self, family=mono, size=13),
            "title": tkfont.Font(self, family=semibold, size=18),
            "body": tkfont.Font(self, family=sans, size=14),
            "meta": tkfont.Font(self, family=mono, size=11),
            "badge": tkfont.Font(self, family=mono, size=10),
            "score": tkfont.Font(self, family=mono, size=18),
        }

    @staticmethod
    def _first(available: set[str], *candidates: str) -> str:
        """Return the first installed family from ``candidates``."""
        for family in candidates:
            if family in available:
                return family
        return candidates[-1]

    def _ctk_font(
        self, size: int, *, mono: bool = False, semibold: bool = False
    ) -> ctk.CTkFont:
        """Build a CTk font from the resolved families."""
        family = self.families["mono" if mono else ("semibold" if semibold else "sans")]
        return ctk.CTkFont(family=family, size=size)

    def _caption(self, parent: Any, text: str, colour: str = MUTED) -> ctk.CTkLabel:
        """Build a small uppercase mono caption."""
        return ctk.CTkLabel(
            parent,
            text=text.upper(),
            font=self.fonts["label"],
            text_color=colour,
        )

    def _style_dropdown(self, menu: Any) -> None:
        """Strip the menu border and draw a crisp chevron on the button.

        CTk's arrow is a three-point line with round caps and a third of the
        size as stroke width, which reads as a blob. Same geometry, 2 px,
        butt caps.
        """
        try:
            popup = menu._dropdown_menu

            def flatten() -> None:
                popup.configure(borderwidth=0, activeborderwidth=0, relief="flat")

            popup._configure_menu_for_platforms = flatten
            flatten()
        except AttributeError:
            pass

        def chevron(x: float, y: float, size: float) -> bool:
            canvas = menu._canvas
            if not canvas.find_withtag("dropdown_arrow"):
                canvas.create_line(
                    0, 0, 0, 0, tags="dropdown_arrow",
                    width=2, capstyle=tk.BUTT, joinstyle=tk.MITER,
                )
            half, rise = 5.0, 2.6
            canvas.coords(
                "dropdown_arrow",
                x - half, y - rise,
                x, y + rise,
                x + half, y - rise,
            )
            canvas.itemconfigure("dropdown_arrow", fill=MUTED, width=2)
            return False

        try:
            menu._draw_engine.draw_dropdown_arrow = chevron
        except AttributeError:
            pass

    def _dark_titlebar(self) -> None:
        """Ask Windows to paint the title bar dark so it matches the window."""
        try:
            dwm = ctypes.windll.dwmapi  # type: ignore[attr-defined]
            parent = ctypes.windll.user32.GetParent(self.winfo_id())  # type: ignore[attr-defined]
            value = ctypes.c_int(1)
            for attribute in (20, 19):
                dwm.DwmSetWindowAttribute(
                    parent, attribute, ctypes.byref(value), ctypes.sizeof(value)
                )
            for attribute, colour in {35: 0x00221F1E, 36: 0x00F5F3F2}.items():
                dwm.DwmSetWindowAttribute(
                    parent, attribute, ctypes.byref(ctypes.c_int(colour)), 4
                )
        except Exception:
            pass

    def _fade_in(self) -> None:
        """Fade the window in on launch unless motion is reduced."""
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
