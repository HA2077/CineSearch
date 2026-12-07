"""CustomTkinter desktop GUI for the CineSearch retrieval demo.

The window is a thin shell over :class:`src.rankers.SearchEngine`: it renders
the query trace so the NLP pipeline is visible during the live demo and shows
one card per ranked document with its score and per-field hit counts.

Visual language: near-black canvas, one warm accent, hairline borders, and a
three-tier type ramp (semibold headings, regular body, mono for numbers and
metadata). Result text fades in on a stagger unless the OS asks for reduced
motion.

The result list is drawn as canvas items rather than widgets. Scrolling child
windows on Windows tears: the list bit-blits or moves window surfaces while the
children repaint separately, so cards flash blank boxes mid-scroll. One canvas
has one window, so a scroll is a single atomic repaint.
"""

from __future__ import annotations

import ctypes
import os
import string
import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any

import customtkinter as ctk

from src.preprocessing import stem_tokens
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

STAGGER_MS = 26
FRAME_MS = 16
CARD_GAP = 12
WHEEL_PX = 60
PAGE_FADE = 0.72  # page changes land at 72 % opacity and settle, per the brand guide
LERP_RATE = 6.0  # the loader's colour/fill/opacity rate
RISE_PX = 8  # modal entrance: 8 px rise
RISE_MS = 180

MODELS: dict[str, str] = {"BM25": "bm25", "TF-IDF Cosine": "tfidf"}
SETUPS = (
    "Setup 1: Baseline",
    "Setup 2: Synonym Expansion",
    "Setup 3: Field Weighting + Expansion",
)
REGIONS = ("All", "International", "Egyptian")
EXAMPLES = (
    "chemistry teacher cooks drugs",
    "haunted house and impostors",
    "a thief plans one last heist",
)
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


def rect_points(
    x1: float, y1: float, x2: float, y2: float, radius: float
) -> tuple[float, ...]:
    """Return the point list of a rounded rectangle with duplicated corners.

    Duplicating each corner point lets Tk's ``smooth=True`` spline round only
    the corners instead of bowing the straight edges.

    Args:
        x1: Left edge.
        y1: Top edge.
        x2: Right edge.
        y2: Bottom edge.
        radius: Corner radius in pixels.

    Returns:
        Flat ``(x, y)`` sequence suitable for ``create_polygon``/``coords``.
    """
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    return (
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    )


def round_rect(
    canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float, **kw: Any
) -> int:
    """Draw a rounded rectangle as one smooth polygon item.

    Args:
        canvas: Canvas to draw on.
        x1: Left edge.
        y1: Top edge.
        x2: Right edge.
        y2: Bottom edge.
        radius: Corner radius in pixels.
        **kw: Canvas item options such as ``fill`` and ``outline``.

    Returns:
        Canvas item id.
    """
    return canvas.create_polygon(rect_points(x1, y1, x2, y2, radius), smooth=True, **kw)


_MEASURED: dict[tuple[str, str], int] = {}


def measure(font: tkfont.Font, text: str) -> int:
    """Measure ``text`` in ``font``, cached per font resource.

    Every string measurement is a Tcl round trip; laying out ten cards costs
    ~500 of them, which is the bulk of a render. The same words repeat across
    results, so a small cache pays for itself.

    Args:
        font: Font to measure with.
        text: String to measure.

    Returns:
        Width in pixels.
    """
    key = (font.name, text)
    cached = _MEASURED.get(key)
    if cached is None:
        cached = _MEASURED[key] = font.measure(text)
    return cached


def fit_text(text: str, font: tkfont.Font, width: int) -> str:
    """Truncate ``text`` with an ellipsis so it measures within ``width``.

    Args:
        text: Full string.
        font: Font used to measure.
        width: Available width in pixels.

    Returns:
        The longest prefix that fits, with ``\\u2026`` appended if shortened.
    """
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


def lerp_rate(value: float, target: float, dt: float, rate: float) -> float:
    """Step ``value`` toward ``target`` the way the ZingyHook loader does.

    The loader animates with a rate rather than a fixed duration:
    ``value += (target - value) * min(1, dt * rate)``. Rate 6 is the house value
    for colour, fill and opacity transitions (it settles in ~160 ms) and 20 is
    reserved for carets.

    Args:
        value: Current value.
        target: Value to approach.
        dt: Seconds since the previous frame.
        rate: Settling rate; higher is faster.

    Returns:
        The next value, snapped to ``target`` once close enough.
    """
    if dt <= 0:
        return value
    value += (target - value) * min(1.0, dt * rate)
    return target if abs(target - value) < 0.0005 else value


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
    """Draws one ranked result as canvas items and remembers its fade targets."""

    PAD = 18
    X_DIV = 44
    X_TEXT = 58
    BADGE_H = 22
    SCORE_COL = 100
    RADIUS = 12

    def __init__(
        self, canvas: tk.Canvas, fonts: dict[str, tkfont.Font], dim: bool = False
    ) -> None:
        """Bind the card to a canvas.

        Args:
            canvas: Canvas that owns the result list.
            fonts: ``tkfont.Font`` objects keyed by role.
            dim: Draw text in the surface colour now, for the entrance fade.
        """
        self.canvas = canvas
        self.fonts = fonts
        self.dim = dim
        self.fade: list[tuple[int | str, str, str]] = []
        self.tag = ""

    def _label(
        self,
        x: float,
        y: float,
        text: str,
        anchor: str,
        font: tkfont.Font,
        final: str,
        start: str = SURFACE,
        width: int = 0,
    ) -> int:
        """Draw a text item and register it for the fade.

        Returns:
            Canvas item id.
        """
        options: dict[str, Any] = {}
        if width:
            options["width"] = width
        item = self.canvas.create_text(
            x,
            y,
            text=text,
            anchor=anchor,
            font=font,
            fill=mix(start, final, PAGE_FADE) if self.dim else final,
            **options,
        )
        self.fade.append((item, start, final))
        return item

    def draw(
        self,
        top: int,
        width: int,
        rank: int,
        result: dict[str, Any],
        wrap: int,
        wrap_full: int,
    ) -> int:
        """Draw one card at ``top`` and return its height.

        Args:
            top: Y coordinate of the card's top edge.
            width: Card width in pixels.
            rank: 1-based position in the displayed list.
            result: Ranked result from ``SearchEngine.search``.
            wrap: Wrap width for the overview, which stops at the score column.
            wrap_full: Wrap width for the metadata line, which may use it all.

        Returns:
            Height of the drawn card, excluding the gap to the next one.
        """
        canvas, fonts = self.canvas, self.fonts
        pad = self.PAD
        x_right = width - pad
        y = top + pad
        title = result["title"]

        body = round_rect(
            canvas, 0, top, width, top + 10, self.RADIUS, fill=SURFACE, outline=HAIRLINE
        )
        self.tag = f"c{body}"
        self._label(self.PAD, y, f"{rank:02d}", "nw", fonts["rank"], MUTED)
        divider = canvas.create_line(self.X_DIV, y, self.X_DIV, y + 10, fill=HAIRLINE)

        year_w = measure(fonts["year"], str(result["year"])) + 10
        title = fit_text(
            title,
            fonts["title"],
            x_right - self.SCORE_COL - self.X_TEXT - year_w,
        )
        self._label(self.X_TEXT, y, title, "nw", fonts["title"], TEXT)
        year_x = self.X_TEXT + measure(fonts["title"], title) + 10
        self._label(
            year_x,
            y + fonts["title"].metrics("linespace") - fonts["year"].metrics("linespace"),
            str(result["year"]),
            "nw",
            fonts["year"],
            MUTED,
        )

        self._label(
            x_right, y - 2, f"{result['score']:.4f}", "ne", fonts["score"], TEXT_2
        )
        self._label(
            x_right,
            y + fonts["score"].metrics("linespace") - 2,
            "SCORE",
            "ne",
            fonts["caption"],
            MUTED,
        )

        badges = [
            (result["type"].upper(), TEXT_2),
            (
                result["region"].upper(),
                ACCENT if result["region"] == "Egyptian" else TEXT_2,
            ),
        ]
        badges += [(genre.upper(), MUTED) for genre in result["genres"][:3]]
        badge_y = y + fonts["title"].metrics("linespace") + 8
        badge_x = self.X_TEXT
        limit = x_right - self.SCORE_COL
        for text, color in badges:
            badge_w = measure(fonts["tag"], text) + 16
            if badge_x + badge_w > limit:
                break
            round_rect(
                canvas,
                badge_x,
                badge_y,
                badge_x + badge_w,
                badge_y + self.BADGE_H,
                6,
                fill=SURFACE_HI,
                outline="",
            )
            self._label(
                badge_x + 8,
                badge_y + self.BADGE_H / 2,
                text,
                "w",
                fonts["tag"],
                color,
                start=SURFACE_HI,
            )
            badge_x += badge_w + 6

        overview_y = badge_y + self.BADGE_H + 10
        overview_h = self._paragraph(
            self.X_TEXT,
            overview_y,
            snippet(result["overview"]),
            fonts["body"],
            wrap,
            TEXT_2,
            result["matched_terms"],
        )

        meta_y = overview_y + overview_h + 10
        meta = self._label(
            self.X_TEXT,
            meta_y,
            field_breakdown(result),
            "nw",
            fonts["meta"],
            MUTED,
            width=wrap_full,
        )
        bottom = canvas.bbox(meta)[3] + pad

        canvas.coords(body, *rect_points(0, top, width, bottom, self.RADIUS))
        canvas.coords(divider, self.X_DIV, y, self.X_DIV, bottom - pad)
        return bottom - top

    def _paragraph(
        self,
        x: float,
        y: float,
        text: str,
        font: tkfont.Font,
        width: int,
        base: str,
        terms: list[str],
    ) -> int:
        """Draw wrapped text with query terms in the accent colour.

        Canvas text cannot be coloured inline, so the paragraph is laid out word
        by word and emitted as runs: consecutive words of the same colour share
        one item. A 45-word overview becomes ~6 items instead of 45, which keeps
        the whole list under the frame budget.

        Returns:
            Height of the laid-out paragraph.
        """
        words = text.split()
        stems = stem_tokens(
            [word.strip(string.punctuation).lower() for word in words]
        )
        space = measure(font, " ")
        line_height = font.metrics("linespace")

        lines: list[list[tuple[str, int, bool]]] = []
        line: list[tuple[str, int, bool]] = []
        used = 0
        for word, stem in zip(words, stems):
            word_w = measure(font, word)
            if line and used + word_w > width:
                lines.append(line)
                line, used = [], 0
            used += word_w + (space if line else 0)
            line.append((word, word_w, stem in terms))
        if line:
            lines.append(line)
        if not lines:
            return line_height

        plain_tag, match_tag = f"{self.tag}-w", f"{self.tag}-m"
        for row, row_words in enumerate(lines):
            row_y = y + row * line_height
            cursor = x
            run: list[str] = []
            run_x, run_match = x, False
            for word, word_w, matched in row_words:
                if run and matched != run_match:
                    self._run(run_x, row_y, run, font, run_match, plain_tag, match_tag, base)
                    run = []
                if not run:
                    run_x, run_match = cursor, matched
                run.append(word)
                cursor += word_w + space
            if run:
                self._run(run_x, row_y, run, font, run_match, plain_tag, match_tag, base)

        self.fade.append((plain_tag, SURFACE, base))
        self.fade.append((match_tag, SURFACE, ACCENT))
        return len(lines) * line_height

    def _run(
        self,
        x: float,
        y: float,
        words: list[str],
        font: tkfont.Font,
        matched: bool,
        plain_tag: str,
        match_tag: str,
        base: str,
    ) -> None:
        """Emit one colour run of a wrapped line."""
        color = ACCENT if matched else base
        self.canvas.create_text(
            x,
            y,
            text=" ".join(words),
            anchor="nw",
            font=font,
            fill=mix(SURFACE, color, PAGE_FADE) if self.dim else color,
            tags=(match_tag if matched else plain_tag,),
        )

    def step_fade(self, t: float) -> None:
        """Advance the fade to position ``t`` in ``[0, 1]``."""
        for item, start, final in self.fade:
            self.canvas.itemconfigure(item, fill=mix(start, final, t))


class _Scrollbar(tk.Canvas):
    """Thin custom scrollbar.

    CTkScrollbar redraws its whole rounded track and flushes the idle queue on
    every ``set``, which costs ~3 ms and makes wheel scrolling stutter. This
    only moves one rectangle.
    """

    WIDTH = 6

    def __init__(self, parent: Any, command: Any) -> None:
        """Create the track and its thumb.

        Args:
            parent: Frame that holds the results area.
            command: Callable invoked with ``("moveto", fraction)``.
        """
        super().__init__(
            parent,
            width=self.WIDTH,
            bg=BG,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.command = command
        self.first = 0.0
        self.last = 1.0
        self.thumb = self.create_rectangle(0, 0, 0, 0, fill=HAIRLINE, width=0)
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self.itemconfigure(self.thumb, fill=MUTED))
        self.bind("<Leave>", lambda _e: self.itemconfigure(self.thumb, fill=HAIRLINE))
        self.bind("<Button-1>", self._jump)
        self.bind("<B1-Motion>", self._jump)

    def set(self, first: float, last: float) -> None:
        """Place the thumb at the given visible range."""
        first, last = float(first), float(last)
        if (first, last) == (self.first, self.last):
            return
        self.first, self.last = first, last
        self._draw()

    def _draw(self) -> None:
        height = max(1, self.winfo_height())
        self.coords(
            self.thumb,
            1,
            round(self.first * height),
            self.WIDTH - 1,
            round(self.last * height),
        )

    def _jump(self, event: Any) -> None:
        height = max(1, self.winfo_height())
        self.command("moveto", min(max(event.y / height, 0.0), 1.0))


class _Constellation:
    """The launcher's drifting particle field, drawn under the placeholder.

    Same algorithm as ``Ui::DrawConstellation`` in the loader: a seeded xorshift
    places the dots, they travel at a fixed pixel rate, bounce off the edges, and
    draw a line to any neighbour inside the link radius with an alpha falloff.
    Tk has no alpha channel, so the alphas are pre-blended against the background.
    """

    COUNT = 22
    SPEED = 16.0
    LINK = 56.0
    NEAR = 22.0
    DOT_ALPHA = 0.22
    LINE_ALPHA = 0.34
    FRAME_MS = 66
    BUCKETS = 3

    def __init__(self, canvas: tk.Canvas, motion: bool) -> None:
        """Create the field owner without drawing anything yet."""
        self.canvas = canvas
        self.motion = motion
        self.job: str | None = None
        self.size = (0, 0)
        self.parts: list[list[float]] = []
        self.dots: list[int] = []
        self.lines: list[int] = []
        self.last = 0.0

    def start(self, width: float, height: float) -> None:
        """Place the particles and begin ticking, if motion is allowed."""
        if self.job is not None and self.size == (width, height):
            return
        self.stop()
        if not self.motion or width < 120 or height < 120:
            return
        self.size = (width, height)
        state = 0x5EEDC0DE

        def rnd() -> int:
            nonlocal state
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            return state & 0xFFFF

        self.parts = []
        for _ in range(self.COUNT):
            self.parts.append(
                [
                    rnd() / 65535 * width,
                    rnd() / 65535 * height,
                    1.0 if rnd() & 1 else -1.0,
                    1.0 if rnd() & 1 else -1.0,
                ]
            )
        dot_color = mix(BG, ACCENT, self.DOT_ALPHA)
        self.dots = [
            self.canvas.create_oval(
                x - 1.6, y - 1.6, x + 1.6, y + 1.6,
                fill=dot_color, outline="", tags=("sky",),
            )
            for x, y, _dx, _dy in self.parts
        ]
        self.tints = [
            mix(BG, ACCENT, self.LINE_ALPHA * step / (self.BUCKETS - 1))
            for step in range(self.BUCKETS)
        ]
        self.lines = [
            self.canvas.create_line(
                0, 0, 0, 0, fill=self.tints[-1],
                tags=("sky",), state="hidden",
            )
            for _ in range(self.COUNT * 2)
        ]
        self.buckets = [-1] * len(self.lines)
        self.canvas.tag_lower("sky")
        self.last = time.perf_counter()
        self.job = self.canvas.after(self.FRAME_MS, self._tick)

    def stop(self) -> None:
        """Stop ticking; the items are left for the next canvas clear."""
        if self.job is not None:
            self.canvas.after_cancel(self.job)
            self.job = None

    def _tick(self) -> None:
        """Advance the field one frame."""
        self.job = None
        now = time.perf_counter()
        dt = min(0.05, now - self.last)
        self.last = now
        width, height = self.size
        step = self.SPEED * dt
        radius = 1.6
        for part in self.parts:
            part[0] += part[2] * step
            part[1] += part[3] * step
            if part[0] < radius or part[0] > width - radius:
                part[2] = -part[2]
                part[0] = min(max(part[0], radius), width - radius)
            if part[1] < radius or part[1] > height - radius:
                part[3] = -part[3]
                part[1] = min(max(part[1], radius), height - radius)
        for dot, (x, y, _dx, _dy) in zip(self.dots, self.parts):
            self.canvas.coords(dot, x - radius, y - radius, x + radius, y + radius)

        pairs: list[tuple[float, int, int]] = []
        parts = self.parts
        link = self.LINK
        for i, a in enumerate(parts):
            ax, ay = a[0], a[1]
            for j in range(i + 1, len(parts)):
                b = parts[j]
                dx, dy = b[0] - ax, b[1] - ay
                distance = (dx * dx + dy * dy) ** 0.5
                if distance <= link:
                    pairs.append((distance, i, j))
        pairs.sort()

        span = link - self.NEAR
        for index, item in enumerate(self.lines):
            if index >= len(pairs):
                if self.buckets[index] != -1:
                    self.canvas.itemconfigure(item, state="hidden")
                    self.buckets[index] = -1
                continue
            distance, i, j = pairs[index]
            a, b = parts[i], parts[j]
            self.canvas.coords(item, a[0], a[1], b[0], b[1])
            if distance <= self.NEAR:
                bucket = self.BUCKETS - 1
            else:
                bucket = int((1.0 - (distance - self.NEAR) / span) * (self.BUCKETS - 1))
            if bucket != self.buckets[index]:
                self.canvas.itemconfigure(
                    item, fill=self.tints[bucket], state="normal"
                )
                self.buckets[index] = bucket
        self.job = self.canvas.after(self.FRAME_MS, self._tick)


class CineSearchApp(ctk.CTk):
    """Dark-mode search window: control bar, trace strip and result list."""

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
        self.update_idletasks()
        self._dark_titlebar()
        self.bind("<Map>", lambda _e: self._dark_titlebar(), add="+")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(5, weight=1)
        self._build_header()
        self._build_search_bar()
        self._build_controls()
        self._build_strip()
        self._build_results_header()
        self._build_results()

    # --- construction -----------------------------------------------------
    def _build_results(self) -> None:
        """Add the results canvas and its scrollbar."""
        area = tk.Frame(self, bg=BG)
        area.grid(row=5, column=0, sticky="nsew", padx=(28, 12), pady=(0, 24))
        area.grid_columnconfigure(0, weight=1)
        area.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            area, bg=BG, highlightthickness=0, bd=0, yscrollincrement=0
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = _Scrollbar(area, self.canvas.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(6, 0))
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.results: list[dict[str, Any]] = []
        self.arts: list[_Card] = []
        self.sky = _Constellation(self.canvas, self.motion)
        self._chips: dict[int, list[float]] = {}
        self._chip_job: str | None = None
        self.generation = 0
        self.phase = "start"
        self._canvas_w = 0
        self._canvas_h = 0
        self._first_layout = True
        self._redraw_job: str | None = None
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.bind_all("<MouseWheel>", self._on_wheel)
        self.bind_all("<KeyPress-slash>", self._on_shortcut)
        self.bind_all("<Escape>", self._on_escape)
        self._render([])
        self.after(120, self.query.focus_set)

    def _dark_titlebar(self) -> None:
        """Ask Windows to paint the title bar dark so it matches the window."""
        try:
            dwm = ctypes.windll.dwmapi  # type: ignore[attr-defined]
            parent = ctypes.windll.user32.GetParent(self.winfo_id())  # type: ignore[attr-defined]
            value = ctypes.c_int(1)
            for attribute in (20, 19):  # immersive dark mode, pre-21H1 value
                dwm.DwmSetWindowAttribute(
                    parent, attribute, ctypes.byref(value), ctypes.sizeof(value)
                )
            # Windows 11 also lets the colours be set directly; without this the
            # caption text can stay dark on the dark bar.
            live = {
                35: 0x000D0B0A,  # caption colour, #0A0B0D as COLORREF
                36: 0x00FAF7F5,  # text colour, #F5F7FA as COLORREF
            }
            for attribute, colour in live.items():
                ctypes.windll.dwmapi.DwmSetWindowAttribute(  # type: ignore[attr-defined]
                    parent, attribute, ctypes.byref(ctypes.c_int(colour)), 4
                )
        except Exception:  # non-Windows or restricted: keep the system bar
            pass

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
            "title": tkfont.Font(self, family=semibold, size=17),
            "rank": tkfont.Font(self, family=mono, size=13),
            "year": tkfont.Font(self, family=mono, size=12),
            "score": tkfont.Font(self, family=mono, size=14),
            "caption": tkfont.Font(self, family=mono, size=9),
            "label": tkfont.Font(self, family=mono, size=10),
            "body": tkfont.Font(self, family=sans, size=13),
            "hint": tkfont.Font(self, family=sans, size=16),
            "subhint": tkfont.Font(self, family=sans, size=12),
            "meta": tkfont.Font(self, family=mono, size=11),
            "tag": tkfont.Font(self, family=mono, size=10),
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
            readout, text="\u2014", font=self._ctk_font(22, mono=True), text_color=MUTED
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
        self._wire_placeholder()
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
        self.strip = tk.Canvas(
            self, height=44, bg=BG, highlightthickness=0, bd=0
        )
        self.strip.grid(row=3, column=0, sticky="ew", padx=28, pady=(16, 0))
        self._strip_trace = ("", "", "")
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())

    def _draw_strip(self) -> None:
        """Lay the trace out on the strip, truncating it to the available width."""
        canvas = self.strip
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        round_rect(canvas, 0, 0, width, height, 10, fill=SURFACE, outline="")
        label_font, text_font = self.fonts["label"], self.fonts["meta"]
        tokens, stems, expanded = self._strip_trace
        stems = "no content words" if stems in ("", "\u2014") else stems
        middle = height / 2
        x = 16
        canvas.create_text(
            x, middle, text="PIPELINE", anchor="w", font=label_font, fill=ACCENT
        )
        x += measure(label_font, "PIPELINE") + 16

        arrow, dot = "\u2192", "\u00b7"
        gap = 10
        arrow_w = measure(text_font, arrow) + gap * 2
        expanded_text = f"expanded: {expanded}"
        room = width - 16 - x

        if not tokens:
            canvas.create_text(
                x,
                middle,
                text="run a query to see the tokeniser at work",
                anchor="w",
                font=text_font,
                fill=MUTED,
            )
            return

        full_tokens = measure(text_font, tokens)
        full_stems = measure(text_font, stems)
        full_expanded = measure(text_font, expanded_text)

        if full_tokens + arrow_w + full_stems + arrow_w + full_expanded <= room:
            pieces = (
                (tokens, TEXT_2, gap),
                (arrow, MUTED, gap),
                (stems, ACCENT, gap),
                (dot, MUTED, gap),
                (expanded_text, MUTED, 0),
            )
        else:
            # Keep the expansion visible; it is the shortest and the one that
            # proves whether synonyms were applied. Only truncate the two long
            # segments, and drop the expansion only if nothing sensible is left.
            reserve = min(full_expanded, max(0, room // 3))
            space = room - arrow_w * 2 - reserve
            if space < 90:
                reserve, space = 0, room - arrow_w
                tail: tuple[tuple[str, str, int], ...] = ()
            else:
                tail = ((dot, MUTED, gap), (fit_text(expanded_text, text_font, reserve), MUTED, 0))
            shown_tokens = fit_text(tokens, text_font, int(space * 0.55))
            shown_stems = fit_text(
                stems,
                text_font,
                space - measure(text_font, shown_tokens) - gap * 2,
            )
            pieces = (
                (shown_tokens, TEXT_2, gap),
                (arrow, MUTED, gap),
                (shown_stems, ACCENT, gap),
            ) + tail

        for piece, color, extra in pieces:
            canvas.create_text(
                x, middle, text=piece, anchor="w", font=text_font, fill=color
            )
            x += measure(text_font, piece) + extra

    def _build_results_header(self) -> None:
        """Add the results heading and the live result count."""
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=4, column=0, sticky="ew", padx=28, pady=(22, 10))
        row.grid_columnconfigure(0, weight=1)
        self._caption(row, "Ranked results", TEXT_2).grid(row=0, column=0, sticky="w")
        self.count = ctk.CTkLabel(
            row, text="", font=self._ctk_font(11, mono=True), text_color=MUTED
        )
        self.count.grid(row=0, column=1, sticky="e")

    # --- behaviour --------------------------------------------------------
    def _wire_placeholder(self) -> None:
        """Keep the CTkEntry placeholder visible while the field is focused.

        CTkEntry clears the placeholder on focus, so opening the window with the
        field ready to type would show a blank box. This re-shows it and drops it
        on the first keystroke. The attributes involved are private, so every
        call is guarded: if a future CTk release moves them, the placeholder
        behaves the stock way instead of crashing the window.
        """
        try:
            self.query._entry.bind("<FocusIn>", self._keep_placeholder, add="+")
            self.query._entry.bind("<KeyPress>", self._typed_into_placeholder, add="+")
        except AttributeError:
            pass

    def _keep_placeholder(self, _event: Any = None) -> None:
        """Re-show the placeholder after CTk clears it on focus."""
        if self.query.get():
            return
        try:
            self.query._activate_placeholder()
        except AttributeError:
            pass

    def _typed_into_placeholder(self, event: Any) -> None:
        """Drop the placeholder before the first character lands in the entry."""
        if not getattr(self.query, "_placeholder_text_active", False):
            return
        if len(event.char) == 0 and event.keysym not in ("BackSpace", "Delete"):
            return
        try:
            self.query._deactivate_placeholder()
        except AttributeError:
            pass

    def _on_control_change(self, _value: str | None = None) -> None:
        """Re-run the current query when a selector changes."""
        if self.query.get().strip():
            self._on_search()

    def _on_search(self, _event: Any = None) -> str:
        """Search the current query and repaint the strip and result list.

        Args:
            _event: Optional Tk event from the Enter binding.

        Returns:
            ``"break"`` so Enter does not propagate further.
        """
        query = self.query.get().strip()
        if not query:
            self.latency.configure(text="\u2014", text_color=MUTED)
            self.count.configure(text="")
            self.phase = "start"
            self._strip_trace = ("", "", "")
            self._draw_strip()
            self._render([])
            self._keep_placeholder()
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
        self._strip_trace = (tokens, stems, expanded)
        self._draw_strip()
        self.latency.configure(text=f"{elapsed:.1f}", text_color=TEXT)
        note = "" if setup == SETUPS[0] else " \u00b7 setup pending #7/#8"
        self.count.configure(text=f"{len(results)} results{note}" if results else "")
        if not output["query_trace"]["stems"]:
            self.phase = "filler"
        elif results:
            self.phase = "results"
        else:
            self.phase = "nomatch"
        self._render(results)
        return "break"

    def _render(self, results: list[dict[str, Any]], animate: bool = True) -> None:
        """Draw the ranked results onto the canvas and start the reveal.

        Args:
            results: Ranked results to draw; empty shows the placeholder.
            animate: Whether to play the staggered entrance fade.
        """
        self.results = results
        self.canvas.delete("all")
        self._chips.clear()
        self.generation += 1
        generation = self.generation
        self._canvas_w = max(320, self.canvas.winfo_width())
        self._canvas_h = self.canvas.winfo_height()
        width = max(320, self._canvas_w)
        if not results:
            self._draw_placeholder()
            self.sky.start(width, self._canvas_h)
            self.canvas.configure(scrollregion=(0, 0, width, max(1, self._canvas_h)))
            self.canvas.yview_moveto(0)
            self._sync_scroll()
            if animate:
                self._reveal_placeholder()
            return

        self.sky.stop()

        wrap = max(200, width - _Card.X_TEXT - _Card.PAD - _Card.SCORE_COL)
        wrap_full = max(200, width - _Card.X_TEXT - _Card.PAD)

        y = 0
        self.arts = []
        reveal = self.motion and animate
        for index, result in enumerate(results):
            art = _Card(self.canvas, self.fonts, dim=reveal)
            y += art.draw(y, width, index + 1, result, wrap, wrap_full) + CARD_GAP
            self.arts.append(art)
            if reveal:
                self.after(
                    index * STAGGER_MS, lambda a=art, g=generation: self._fade(a, g)
                )
        self.canvas.configure(scrollregion=self.canvas.bbox("all") or (0, 0, width, 1))
        self.canvas.yview_moveto(0)
        self._sync_scroll()

    def _draw_placeholder(self) -> None:
        """Draw the start state, or the no-match state, with example queries."""
        canvas = self.canvas
        width = max(320, self._canvas_w)
        height = max(120, self._canvas_h)
        caption_font = self.fonts["label"]
        hint_font = self.fonts["hint"]
        sub_font = self.fonts["subhint"]
        chip_font = self.fonts["tag"]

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
        caption, headline, subline = copy.get(self.phase, copy["start"])

        rows: list[list[tuple[str, int]]] = []
        row: list[tuple[str, int]] = []
        used = 0
        for text in EXAMPLES:
            chip_w = measure(chip_font, text) + 28
            if row and used + chip_w + 10 > width - 80:
                rows.append(row)
                row, used = [], 0
            row.append((text, chip_w))
            used += chip_w + 10
        if row:
            rows.append(row)

        chip_h, chip_gap = 30, 8
        block = (
            caption_font.metrics("linespace")
            + 10
            + hint_font.metrics("linespace")
            + 6
            + sub_font.metrics("linespace")
            + 22
            + len(rows) * (chip_h + chip_gap)
        )
        y = max(24, (height - block) // 2)
        middle = width / 2

        canvas.create_text(
            middle, y, text=caption, anchor="n", font=caption_font, fill=ACCENT
        )
        y += caption_font.metrics("linespace") + 10
        canvas.create_text(
            middle, y, text=headline, anchor="n", font=hint_font, fill=TEXT_2
        )
        y += hint_font.metrics("linespace") + 6
        canvas.create_text(
            middle, y, text=subline, anchor="n", font=sub_font, fill=MUTED
        )
        y += sub_font.metrics("linespace") + 22

        for index, chips in enumerate(rows):
            row_w = sum(chip_w for _text, chip_w in chips) + 10 * (len(chips) - 1)
            x = (width - row_w) / 2
            for text, chip_w in chips:
                tag = f"example{index}-{text}"
                chip = round_rect(
                    canvas, x, y, x + chip_w, y + chip_h, 8,
                    fill=SURFACE_HI, outline="", tags=(tag,),
                )
                canvas.create_text(
                    x + chip_w / 2,
                    y + chip_h / 2,
                    text=text,
                    font=chip_font,
                    fill=TEXT_2,
                    tags=(tag,),
                )
                canvas.tag_bind(
                    tag, "<Button-1>", lambda _e, t=text: self._run_example(t)
                )
                canvas.tag_bind(
                    tag, "<Enter>", lambda _e, item=chip: self._chip_hover(item, True)
                )
                canvas.tag_bind(
                    tag, "<Leave>", lambda _e, item=chip: self._chip_hover(item, False)
                )
                x += chip_w + 10
            y += chip_h + chip_gap

    def _chip_hover(self, item: int, hovered: bool) -> None:
        """Lerp an example chip's fill at the loader's hover rate."""
        self.canvas.configure(cursor="hand2" if hovered else "")
        value = self._chips.get(item, [0.0])[0]
        self._chips[item] = [value, 1.0 if hovered else 0.0]
        if self._chip_job is None:
            self._chip_job = self.after(FRAME_MS, self._step_chips)

    def _step_chips(self) -> None:
        """Advance every running chip hover one frame."""
        self._chip_job = None
        live: dict[int, list[float]] = {}
        for item, (value, target) in self._chips.items():
            value = lerp_rate(value, target, FRAME_MS / 1000, LERP_RATE)
            try:
                self.canvas.itemconfigure(item, fill=mix(SURFACE_HI, HAIRLINE, value))
            except tk.TclError:  # item went away with a redraw
                continue
            if value != target:
                live[item] = [value, target]
        self._chips = live
        if live:
            self._chip_job = self.after(FRAME_MS, self._step_chips)

    def _run_example(self, text: str) -> None:
        """Put an example query in the entry and run it."""
        self.query.delete(0, "end")
        self.query.insert(0, text)
        self._on_search()

    def _fade(self, art: _Card, generation: int) -> None:
        """Settle one card's text from the page-change opacity to full.

        The loader does not run fixed-duration entrances: it steps opacity with
        ``LerpRate(value, target, dt, 6)``, so this is the same curve rather than
        an eased ramp.

        Args:
            art: Card to animate.
            generation: Render id; a newer render cancels this fade.

        Returns:
            None.
        """
        level = [PAGE_FADE]
        last = [time.perf_counter()]

        def step() -> None:
            if generation != self.generation:
                return
            now = time.perf_counter()
            dt = now - last[0]
            last[0] = now
            level[0] = lerp_rate(level[0], 1.0, dt, LERP_RATE)
            art.step_fade(level[0])
            if level[0] < 1.0:
                self.after(FRAME_MS, step)

        step()

    def _reveal_placeholder(self) -> None:
        """Rise and settle the placeholder the way the loader opens a modal."""
        if not self.motion:
            return
        canvas = self.canvas
        items = [
            item for item in canvas.find_all() if "sky" not in canvas.gettags(item)
        ]
        if not items:
            return
        finals = [(item, canvas.itemcget(item, "fill")) for item in items]
        for item in items:
            canvas.addtag_withtag("ph", item)
        canvas.move("ph", 0, RISE_PX)
        offset = [float(RISE_PX)]
        started = time.perf_counter()

        def step() -> None:
            progress = min(1.0, (time.perf_counter() - started) * 1000 / RISE_MS)
            eased = ease_out(progress)
            target = RISE_PX * (1.0 - eased)
            canvas.move("ph", 0, target - offset[0])
            offset[0] = target
            level = PAGE_FADE + (1.0 - PAGE_FADE) * eased
            for item, final in finals:
                canvas.itemconfigure(item, fill=mix(SURFACE, final, level))
            if progress < 1.0:
                self.after(FRAME_MS, step)

        step()

    def _sync_scroll(self) -> None:
        """Show the scrollbar only when the list is taller than the viewport."""
        first, last = self.canvas.yview()
        if first <= 0.0 and last >= 1.0:
            self.scrollbar.grid_remove()
        else:
            self.scrollbar.grid()

    def _on_canvas_configure(self, event: Any) -> None:
        """Redraw the list at the new width, once the resize settles."""
        self._canvas_h = event.height
        if self._first_layout and event.width > 50:
            # First real geometry: play the launch entrance now rather than at
            # 1 px wide during construction.
            self._first_layout = False
            self._render([], animate=True)
            return
        if event.width == self._canvas_w:
            if not self.results:
                self._draw_placeholder()
                self._sync_scroll()
            return
        self._canvas_w = event.width
        if self._redraw_job is not None:
            self.after_cancel(self._redraw_job)
        self._redraw_job = self.after(80, self._redraw)

    def _redraw(self) -> None:
        """Re-render the current results after a width change."""
        self._redraw_job = None
        self._render(self.results, animate=False)

    def _on_wheel(self, event: Any) -> str | None:
        """Scroll the list when the pointer is over it."""
        if not (
            self.canvas.winfo_rootx()
            <= event.x_root
            < self.canvas.winfo_rootx() + self.canvas.winfo_width()
            and self.canvas.winfo_rooty()
            <= event.y_root
            < self.canvas.winfo_rooty() + self.canvas.winfo_height()
        ):
            return None
        top = self.canvas.bbox("all")
        total = max(1, top[3] - top[1] if top else 1)
        first, _last = self.canvas.yview()
        self.canvas.yview_moveto(
            min(max(first - event.delta / 120 * WHEEL_PX / total, 0.0), 1.0)
        )
        self._sync_scroll()
        return "break"

    def _on_shortcut(self, _event: Any) -> str | None:
        """Focus the query entry when ``/`` is pressed outside a text field."""
        if isinstance(self.focus_get(), (tk.Entry, tk.Text)):
            return None
        self.query.focus_set()
        return "break"

    def _on_escape(self, _event: Any) -> str | None:
        """Clear the query and return to the start state."""
        if not self.query.get():
            return None
        self.query.delete(0, "end")
        self._on_search()
        self._keep_placeholder()
        return "break"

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
