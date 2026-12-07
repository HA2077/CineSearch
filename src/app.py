"""CustomTkinter desktop GUI for the CineSearch retrieval demo.

The window is a thin shell over :class:`src.rankers.SearchEngine`: it renders
the query trace so the NLP pipeline is visible during the live demo and shows
one row per ranked document with its score and per-field hit counts.

Visual language follows the ZingyHook loader: near-black surfaces, hairline
panels, one accent used only for state, mono metadata, and a drifting
constellation behind the empty screen. Motion is the loader's ``LerpRate``
model, not fixed durations.

The result list is drawn as canvas items rather than widgets. Scrolling child
windows on Windows tears: the list bit-blits or moves window surfaces while the
children repaint separately, so rows flash blank mid-scroll. One canvas has one
window, so a scroll is a single atomic repaint.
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

# --- palette (IMDb) -------------------------------------------------------
BG = "#0B0B0D"
SURFACE = "#131316"
SURFACE_HI = "#1B1B20"
HAIRLINE = "#2A2A31"
TEXT = "#FFFFFF"
TEXT_2 = "#CFCFD6"
MUTED = "#8A8A94"
ACCENT = "#F5C518"
INK = "#141414"

# --- motion (ZingyHook loader tokens) -------------------------------------
STAGGER_MS = 26
FRAME_MS = 16
WHEEL_PX = 46
PAGE_FADE = 0.72  # page changes land at 72 % opacity and settle
LERP_RATE = 6.0  # colour, fill and opacity
CARET_RATE = 20.0  # indicators and carets
RISE_PX = 8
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
    reserved for carets and indicators.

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

    Every string measurement is a Tcl round trip; laying out ten rows costs
    hundreds of them, which is the bulk of a render. The same words repeat
    across results, so a small cache pays for itself.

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


def tracked(text: str, font: tkfont.Font, extra: float = 1.1) -> int:
    """Width of ``text`` with ``extra`` pixels added between letters."""
    return sum(measure(font, char) for char in text) + extra * max(0, len(text) - 1)


def draw_tracked(
    canvas: tk.Canvas,
    x: float,
    y: float,
    text: str,
    font: tkfont.Font,
    fill: str,
    tags: tuple[str, ...] = (),
    extra: float = 1.1,
) -> None:
    """Draw letter-spaced text one character at a time."""
    for char in text:
        canvas.create_text(x, y, text=char, anchor="w", font=font, fill=fill, tags=tags)
        x += measure(font, char) + extra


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


class _Row:
    """Draws one ranked result as a hairline row inside the list panel."""

    PAD = 20
    META_W = 78
    SCORE_W = 108
    BADGE_H = 20
    RADIUS = 6

    def __init__(
        self, canvas: tk.Canvas, fonts: dict[str, tkfont.Font], dim: bool = False
    ) -> None:
        """Bind the row to a canvas.

        Args:
            canvas: Canvas that owns the result list.
            fonts: ``tkfont.Font`` objects keyed by role.
            dim: Draw text at the page-change opacity for the entrance fade.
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
        """Draw a text item and register it for the fade."""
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
        """Draw one row at ``top`` and return its height.

        Args:
            top: Y coordinate of the row's top edge.
            width: Row width in pixels.
            rank: 1-based position in the displayed list.
            result: Ranked result from ``SearchEngine.search``.
            wrap: Wrap width for the overview, which stops at the score column.
            wrap_full: Wrap width for the metadata line, which may use it all.

        Returns:
            Height of the drawn row.
        """
        canvas, fonts = self.canvas, self.fonts
        pad = self.PAD
        x_text = pad + self.META_W
        x_right = width - pad
        y = top + pad
        title = result["title"]
        self.tag = f"r{rank}-{top}"

        title = fit_text(
            title, fonts["title"], x_right - self.SCORE_W - x_text
        )
        self._label(x_text, y - 1, title, "nw", fonts["title"], TEXT)

        # Left column: rank above the year, the way the loader stacks row meta.
        self._label(pad, y + 1, f"{rank:02d}", "nw", fonts["rank"], TEXT_2)
        self._label(
            pad,
            y + fonts["rank"].metrics("linespace") + 4,
            str(result["year"]),
            "nw",
            fonts["rank"],
            MUTED,
        )

        score = f"{result['score']:.4f}"
        self._label(x_right, y - 1, score, "ne", fonts["score"], TEXT_2)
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
        badge_y = y + fonts["title"].metrics("linespace") + 7
        badge_x = x_text
        limit = x_right - self.SCORE_W
        for text, color in badges:
            badge_w = measure(fonts["tag"], text) + 18
            if badge_x + badge_w > limit:
                break
            edge = ACCENT if color is ACCENT else HAIRLINE
            round_rect(
                canvas,
                badge_x,
                badge_y,
                badge_x + badge_w,
                badge_y + self.BADGE_H,
                4,
                fill="",
                outline=edge,
            )
            self._label(
                badge_x + 9,
                badge_y + self.BADGE_H / 2,
                text,
                "w",
                fonts["tag"],
                color,
            )
            badge_x += badge_w + 6

        overview_y = badge_y + self.BADGE_H + 10
        overview_h = self._paragraph(
            x_text,
            overview_y,
            snippet(result["overview"]),
            fonts["body"],
            wrap,
            TEXT_2,
            result["matched_terms"],
        )

        meta_y = overview_y + overview_h + 8
        meta = self._label(
            x_text,
            meta_y,
            field_breakdown(result),
            "nw",
            fonts["meta"],
            MUTED,
            width=wrap_full,
        )
        bottom = canvas.bbox(meta)[3] + pad

        canvas.create_line(
            pad, bottom, width - pad, bottom, fill=HAIRLINE
        )
        return bottom - top + 1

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
        one item. A 45-word overview becomes ~6 items instead of 45.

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

    WIDTH = 3

    def __init__(self, parent: Any, command: Any) -> None:
        """Create the track and its thumb."""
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
            0,
            round(self.first * height),
            self.WIDTH,
            round(self.last * height),
        )

    def _jump(self, event: Any) -> None:
        height = max(1, self.winfo_height())
        self.command("moveto", min(max(event.y / height, 0.0), 1.0))


class _Button(tk.Canvas):
    """Loader-style primary button: hairline plate that fills with accent on hover."""

    HEIGHT = 50
    RADIUS = 2
    RATE = LERP_RATE

    def __init__(self, parent: Any, label: str, command: Any, font: tkfont.Font) -> None:
        """Create the button.

        Args:
            parent: Frame that owns the button.
            label: Uppercase label.
            command: Called on click.
            font: Letter-spaced label font.
        """
        super().__init__(
            parent, height=self.HEIGHT, bg=BG, highlightthickness=0, bd=0,
            cursor="hand2",
        )
        self.command = command
        self.label = label
        self.font = font
        self.hover = 0.0
        self.target = 0.0
        self.job: str | None = None
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self._animate(1.0))
        self.bind("<Leave>", lambda _e: self._animate(0.0))
        self.bind("<Button-1>", lambda _e: self.command())

    def _draw(self) -> None:
        canvas = self
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        level = self.hover
        fill = mix(SURFACE_HI, ACCENT, level)
        outline = mix(HAIRLINE, ACCENT, level)
        text = mix(TEXT, INK, level)
        round_rect(
            canvas, 1, 1, width - 1, height - 1, self.RADIUS,
            fill=fill, outline=outline,
        )
        tracked_width = tracked(self.label, self.font)
        draw_tracked(
            canvas,
            (width - tracked_width) / 2,
            height / 2,
            self.label,
            self.font,
            text,
        )

    def _animate(self, target: float) -> None:
        self.target = target
        if self.job is None:
            self.job = self.after(FRAME_MS, self._step)

    def _step(self) -> None:
        self.hover = lerp_rate(self.hover, self.target, FRAME_MS / 1000, self.RATE)
        self._draw()
        if self.hover != self.target:
            self.job = self.after(FRAME_MS, self._step)
        else:
            self.job = None


class _Constellation:
    """The launcher's drifting particle field, drawn under the placeholder."""

    COUNT = 30
    SPEED = 16.0
    LINK = 56.0
    NEAR = 22.0
    DOT_ALPHA = 0.30
    LINE_ALPHA = 0.30
    FRAME_MS = 66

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
        if not self.motion or width < 160 or height < 120:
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
                x - 1.4, y - 1.4, x + 1.4, y + 1.4,
                fill=dot_color, outline="", tags=("sky",),
            )
            for x, y, _dx, _dy in self.parts
        ]
        self.tints = [
            mix(BG, ACCENT, self.LINE_ALPHA * (step / 2))
            for step in range(3)
        ]
        self.lines = [
            self.canvas.create_line(
                0, 0, 0, 0, fill=self.tints[1], tags=("sky",), state="hidden"
            )
            for _ in range(self.COUNT * 2)
        ]
        self.buckets = [-1] * len(self.lines)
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
        radius = 1.4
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
                bucket = 2
            else:
                bucket = int((1.0 - (distance - self.NEAR) / span) * 2)
            if bucket != self.buckets[index]:
                self.canvas.itemconfigure(
                    item, fill=self.tints[bucket], state="normal"
                )
                self.buckets[index] = bucket
        self.job = self.canvas.after(self.FRAME_MS, self._tick)


class CineSearchApp(ctk.CTk):
    """Dark-mode search window: fields, pipeline strip and a result list."""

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
        self.geometry("1200x900")
        self.minsize(1000, 720)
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
        self.after(120, self.query.focus_set)

    # --- construction -----------------------------------------------------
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
            live = {
                35: 0x000D0B0B,  # caption colour, #0B0B0D as COLORREF
                36: 0x00FFFFFF,  # text colour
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
            "display": tkfont.Font(self, family=semibold, size=32),
            "title": tkfont.Font(self, family=semibold, size=18),
            "rank": tkfont.Font(self, family=mono, size=12),
            "score": tkfont.Font(self, family=mono, size=16),
            "caption": tkfont.Font(self, family=mono, size=9),
            "label": tkfont.Font(self, family=mono, size=10),
            "body": tkfont.Font(self, family=sans, size=14),
            "hint": tkfont.Font(self, family=sans, size=17),
            "subhint": tkfont.Font(self, family=sans, size=12),
            "meta": tkfont.Font(self, family=mono, size=11),
            "tag": tkfont.Font(self, family=mono, size=10),
            "button": tkfont.Font(self, family=semibold, size=12),
        }

    @staticmethod
    def _first(available: set[str], *candidates: str) -> str:
        """Return the first installed family from ``candidates``."""
        for family in candidates:
            if family in available:
                return family
        return candidates[-1]

    def _ctk_font(self, size: int, *, mono: bool = False, semibold: bool = False) -> ctk.CTkFont:
        """Build a CTk font for chrome widgets (entries, menus)."""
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
        """Add the wordmark and the latency readout."""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(26, 0))
        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            brand,
            text="CineSearch",
            font=self._ctk_font(32, semibold=True),
            text_color=TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand,
            text="1,999 Hollywood and Egyptian titles",
            font=self._ctk_font(12),
            text_color=MUTED,
        ).pack(anchor="w", pady=(4, 0))

        readout = ctk.CTkFrame(header, fg_color="transparent")
        readout.grid(row=0, column=1, sticky="ne")
        self.latency = ctk.CTkLabel(
            readout, text="\u2014", font=self._ctk_font(24, mono=True), text_color=MUTED
        )
        self.latency.pack(anchor="e")
        self._caption(readout, "Search ms").pack(anchor="e")

    def _build_search_bar(self) -> None:
        """Add the plot entry, Enter binding, focus indicator and launch button."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=32, pady=(26, 0))
        bar.grid_columnconfigure(0, weight=1)

        self.query = ctk.CTkEntry(
            bar,
            height=50,
            corner_radius=4,
            border_width=1,
            border_color=HAIRLINE,
            fg_color=SURFACE,
            text_color=TEXT,
            placeholder_text_color=MUTED,
            font=self._ctk_font(15),
            placeholder_text="Describe a movie or series plot\u2026",
        )
        self.query.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.query.bind("<Return>", self._on_search)
        self.query.bind("<FocusIn>", lambda _e: self._focus_line(True))
        self.query.bind("<FocusOut>", lambda _e: self._focus_line(False))
        self._wire_placeholder()

        self.launch = _Button(
            bar, "SEARCH", self._on_search, self.fonts["button"]
        )
        self.launch.grid(row=0, column=1, sticky="ns", ipady=0)
        self.launch.configure(width=170)

        self.indicator = tk.Canvas(
            bar, height=2, bg=BG, highlightthickness=0, bd=0
        )
        self.indicator.grid(row=1, column=0, sticky="ew", padx=(2, 14), pady=(3, 0))
        self._indicator_level = 0.0
        self._indicator_target = 0.0
        self._indicator_job: str | None = None
        self.indicator.bind("<Configure>", lambda _e: self._draw_indicator())

    def _build_controls(self) -> None:
        """Add the model, experiment-setup and region selectors."""
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=32, pady=(20, 0))
        self.model_var = ctk.StringVar(value="BM25")
        self.setup_var = ctk.StringVar(value=SETUPS[0])
        self.region_var = ctk.StringVar(value=REGIONS[0])
        self.menus: list[Any] = []
        groups = (
            ("Model", self.model_var, list(MODELS), 160),
            ("Experiment setup", self.setup_var, list(SETUPS), 320),
            ("Region", self.region_var, list(REGIONS), 170),
        )
        for index, (label, variable, values, width) in enumerate(groups):
            group = ctk.CTkFrame(controls, fg_color="transparent")
            group.grid(row=0, column=index, sticky="w", padx=(0 if index == 0 else 26, 0))
            self._caption(group, label).pack(anchor="w", pady=(0, 7))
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
                font=self._ctk_font(13),
                dropdown_font=self._ctk_font(13),
                anchor="w",
                command=self._on_control_change,
            )
            menu.pack(anchor="w")
            self._style_dropdown(menu)
            self.menus.append(menu)

    def _style_dropdown(self, menu: Any) -> None:
        """Strip the native white menu border CTk leaves on the dropdown."""
        try:
            popup = menu._dropdown_menu

            def flatten() -> None:
                popup.configure(
                    borderwidth=0, activeborderwidth=0, relief="flat"
                )

            popup._configure_menu_for_platforms = flatten
            flatten()
        except AttributeError:
            pass

    def _build_strip(self) -> None:
        """Add the preprocessing transparency strip."""
        self.strip = tk.Canvas(self, height=44, bg=BG, highlightthickness=0, bd=0)
        self.strip.grid(row=3, column=0, sticky="ew", padx=32, pady=(18, 0))
        self._strip_trace = ("", "", "")
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())

    def _draw_strip(self) -> None:
        """Lay the trace out on the strip, truncating it to the available width."""
        canvas = self.strip
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        round_rect(canvas, 0, 0, width, height, 6, fill=SURFACE, outline=HAIRLINE)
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
            # proves whether synonyms were applied.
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
        row.grid(row=4, column=0, sticky="ew", padx=32, pady=(22, 10))
        row.grid_columnconfigure(0, weight=1)
        self._caption(row, "Ranked results", TEXT_2).grid(row=0, column=0, sticky="w")
        self.count = ctk.CTkLabel(
            row, text="", font=self._ctk_font(11, mono=True), text_color=MUTED
        )
        self.count.grid(row=0, column=1, sticky="e")

    def _build_results(self) -> None:
        """Add the results canvas and its scrollbar."""
        area = tk.Frame(self, bg=BG)
        area.grid(row=5, column=0, sticky="nsew", padx=(32, 14), pady=(0, 26))
        area.grid_columnconfigure(0, weight=1)
        area.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            area, bg=BG, highlightthickness=0, bd=0, yscrollincrement=0
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = _Scrollbar(area, self.canvas.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.results: list[dict[str, Any]] = []
        self.arts: list[_Row] = []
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

    def _focus_line(self, on: bool) -> None:
        """Grow or retract the accent indicator under the field."""
        self.query.configure(border_color=HAIRLINE)
        self._indicator_target = 1.0 if on else 0.0
        if self._indicator_job is None:
            self._indicator_job = self.after(FRAME_MS, self._step_indicator)

    def _step_indicator(self) -> None:
        self._indicator_level = lerp_rate(
            self._indicator_level,
            self._indicator_target,
            FRAME_MS / 1000,
            CARET_RATE,
        )
        self._draw_indicator()
        if self._indicator_level != self._indicator_target:
            self._indicator_job = self.after(FRAME_MS, self._step_indicator)
        else:
            self._indicator_job = None

    def _draw_indicator(self) -> None:
        canvas = self.indicator
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1 or self._indicator_level <= 0.001:
            return
        span = width * self._indicator_level
        x1 = (width - span) / 2
        canvas.create_line(
            x1, height / 2 + 0.5, x1 + span, height / 2 + 0.5, fill=ACCENT, width=2
        )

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
        """Draw the result list onto the canvas and start the reveal."""
        self.results = results
        self.canvas.delete("all")
        self._chips.clear()
        self.generation += 1
        generation = self.generation
        self._canvas_w = max(320, self.canvas.winfo_width())
        self._canvas_h = self.canvas.winfo_height()
        width = max(320, self._canvas_w)
        if not results:
            self._draw_backdrop(width, self._canvas_h)
            self.sky.start(width, self._canvas_h)
            self._draw_placeholder()
            self.canvas.configure(scrollregion=(0, 0, width, max(1, self._canvas_h)))
            self.canvas.yview_moveto(0)
            self._sync_scroll()
            if animate:
                self._reveal_placeholder()
            return

        self.sky.stop()
        panel_top = 0
        wrap = max(200, width - _Row.META_W - _Row.PAD * 2 - _Row.SCORE_W)
        wrap_full = max(200, width - _Row.META_W - _Row.PAD * 2)

        y = 0
        self.arts = []
        reveal = self.motion and animate
        for index, result in enumerate(results):
            art = _Row(self.canvas, self.fonts, dim=reveal)
            y += art.draw(y, width, index + 1, result, wrap, wrap_full)
            self.arts.append(art)
            if reveal:
                self.after(
                    index * STAGGER_MS, lambda a=art, g=generation: self._fade(a, g)
                )
        panel = round_rect(
            self.canvas, 0, panel_top, width, max(y, 8),
            _Row.RADIUS, fill=SURFACE, outline=HAIRLINE,
        )
        self.canvas.tag_lower(panel)
        edge = self.canvas.create_line(
            1, 14, 1, 14, fill=ACCENT, width=2
        )
        self.canvas.coords(edge, 1, 14, 1, min(132, y - 14))
        self.canvas.configure(scrollregion=(0, 0, width, max(y, 1)))
        self.canvas.yview_moveto(0)
        self._sync_scroll()

    def _draw_backdrop(self, width: float, height: float) -> None:
        """Paint the soft fog and light pools the loader has behind its shell.

        Tk has no alpha, so each pool is a stack of concentric filled ovals
        whose colour steps from the background to the tint. Enough steps keep
        the bands under a couple of RGB levels, which reads as a gradient.
        """
        canvas = self.canvas
        glows = (
            (width * 0.68, height * 0.18, 760, "#4A3A0E", 0.55),
            (width * 0.12, height * 0.92, 700, "#101A2A", 0.75),
            (width * 0.52, height * 0.58, 900, "#1A1410", 0.4),
        )
        for cx, cy, radius, tint, strength in glows:
            steps = 56
            for step in range(steps):
                t = step / (steps - 1)
                r = radius * (1 - t)
                colour = mix(BG, tint, strength * (t ** 1.8))
                canvas.create_oval(
                    cx - r, cy - r * 0.7, cx + r, cy + r * 0.7,
                    fill=colour, outline="", tags=("fog",),
                )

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
            chip_w = measure(chip_font, text) + 30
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
            + 24
            + len(rows) * (chip_h + chip_gap)
        )
        y = max(24, (height - block) // 2)
        middle = width / 2

        tracked_width = tracked(caption, caption_font)
        draw_tracked(
            canvas, middle - tracked_width / 2, y + 6, caption, caption_font, ACCENT
        )
        y += caption_font.metrics("linespace") + 10
        canvas.create_text(
            middle, y, text=headline, anchor="n", font=hint_font, fill=TEXT
        )
        y += hint_font.metrics("linespace") + 6
        canvas.create_text(
            middle, y, text=subline, anchor="n", font=sub_font, fill=MUTED
        )
        y += sub_font.metrics("linespace") + 24

        for index, chips in enumerate(rows):
            row_w = sum(chip_w for _text, chip_w in chips) + 10 * (len(chips) - 1)
            x = (width - row_w) / 2
            for text, chip_w in chips:
                tag = f"example{index}-{text}"
                chip = round_rect(
                    canvas, x, y, x + chip_w, y + chip_h, 5,
                    fill="", outline=HAIRLINE, tags=(tag,),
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
        """Lerp an example chip's outline at the loader's hover rate."""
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
                self.canvas.itemconfigure(item, outline=mix(HAIRLINE, ACCENT, value))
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

    def _reveal_placeholder(self) -> None:
        """Rise and settle the placeholder the way the loader opens a modal."""
        if not self.motion:
            return
        canvas = self.canvas
        items = [
            item
            for item in canvas.find_all()
            if "sky" not in canvas.gettags(item) and "fog" not in canvas.gettags(item)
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
            for item, final in faded:
                canvas.itemconfigure(item, fill=mix(SURFACE, final, level))
            if progress < 1.0:
                self.after(FRAME_MS, step)

        faded = [(item, final) for item, final in finals if final]
        step()

    def _fade(self, art: _Row, generation: int) -> None:
        """Settle one row from the page-change opacity to full.

        The loader does not run fixed-duration entrances: it steps opacity with
        ``LerpRate(value, target, dt, 6)``, so this is the same curve rather than
        an eased ramp.

        Args:
            art: Row to animate.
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
            if not self.results and self._redraw_job is None:
                self._redraw_job = self.after(80, self._redraw)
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
