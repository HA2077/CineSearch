"""CustomTkinter desktop GUI for the CineSearch retrieval demo.

The window is a thin shell over :class:`src.rankers.SearchEngine`: it renders
the query trace so the NLP pipeline is visible during the live demo and shows
one row per ranked document with its score and per-field hit counts.

Visual language follows the ZingyHook loader: near-black surfaces, hairline
panels, one accent used only for state, mono metadata, and the drifting
constellation behind the empty screen. Motion is the loader's ``LerpRate``
model, not fixed durations.

The result list and the text field are canvas items rather than widgets, for
two reasons: scrolling child windows on Windows tears, and a canvas field can
animate its caret the way the loader does.
"""

from __future__ import annotations

import ctypes
import os
import string
import tempfile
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
TEXT_2 = "#D8D8DE"
MUTED = "#8A8A94"
ACCENT = "#F5C518"
INK = "#141414"

# --- motion (ZingyHook loader tokens) -------------------------------------
FRAME_MS = 16
WHEEL_PX = 46
LERP_RATE = 6.0  # colour, fill and opacity
CARET_RATE = 20.0  # carets and indicators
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
SNIPPET_CHARS = 300


# --- helpers --------------------------------------------------------------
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


def mix(start: str, end: str, t: float) -> str:
    """Blend two ``#rrggbb`` colours by ``t`` in ``[0, 1]``."""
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
    for colour and fill, 10 for page changes and 20 for carets.
    """
    if dt <= 0:
        return value
    value += (target - value) * min(1.0, dt * rate)
    return target if abs(target - value) < 0.0005 else value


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
    smooth: bool = True,
    **kw: Any,
) -> int:
    """Draw a rounded rectangle as one polygon item.

    ``smooth=True`` rounds the corners with a spline, but on tall shapes Tk then
    drops parts of a 1 px outline along the near-vertical edges. Tall plates
    pass ``smooth=False`` so their border draws as a clean chamfer.
    """
    return canvas.create_polygon(
        rect_points(x1, y1, x2, y2, radius), smooth=smooth, **kw
    )


_MEASURED: dict[tuple[str, str], int] = {}
_STEMMED: dict[str, str] = {}


def stems_of(words: list[str]) -> list[str]:
    """Stem a word list, reusing the stem of words seen in earlier rows."""
    missing = [word for word in dict.fromkeys(words) if word not in _STEMMED]
    if missing:
        _STEMMED.update(zip(missing, stem_tokens(missing)))
    return [_STEMMED[word] for word in words]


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


def tracked(text: str, font: tkfont.Font, extra: float = 1.2) -> int:
    """Width of ``text`` with ``extra`` pixels added between letters."""
    return sum(measure(font, char) for char in text) + extra * max(0, len(text) - 1)


def draw_tracked(
    canvas: tk.Canvas,
    x: float,
    y: float,
    text: str,
    font: tkfont.Font,
    fill: str,
    tags: tuple[str, ...] = ("content",),
    extra: float = 1.2,
) -> None:
    """Draw letter-spaced text one character at a time."""
    for char in text:
        canvas.create_text(x, y, text=char, anchor="w", font=font, fill=fill, tags=tags)
        x += measure(font, char) + extra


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
    except Exception:  # non-Windows or restricted: assume motion is fine
        return False


class _Row:
    """Draws one ranked result as a hairline row inside the list panel."""

    PAD = 22
    META_W = 92
    SCORE_W = 128
    BADGE_H = 22
    RADIUS = 8

    def __init__(self, canvas: tk.Canvas, fonts: dict[str, tkfont.Font]) -> None:
        """Bind the row to a canvas."""
        self.canvas = canvas
        self.fonts = fonts
        self.tag = ""

    def _label(
        self,
        x: float,
        y: float,
        text: str,
        anchor: str,
        font: tkfont.Font,
        final: str,
        width: int = 0,
    ) -> int:
        """Draw a text item at its final colour."""
        options: dict[str, Any] = {}
        if width:
            options["width"] = width
        item = self.canvas.create_text(
            x,
            y,
            text=text,
            anchor=anchor,
            font=font,
            fill=final,
            tags=("content", f"{self.tag}-t"),
            **options,
        )
        return item

    def draw(
        self,
        top: int,
        width: int,
        rank: int,
        result: dict[str, Any],
        wrap: int,
        wrap_full: int,
        best: float,
    ) -> int:
        """Draw one row at ``top`` and return its height."""
        canvas, fonts = self.canvas, self.fonts
        pad = self.PAD
        x_text = pad + self.META_W
        x_right = width - pad
        y = top + pad
        self.tag = f"r{rank}-{top}"

        # Left gutter: a large rank numeral over the year.
        self._label(pad - 2, y - 6, f"{rank:02d}", "nw", fonts["rank"], TEXT_2)
        self._label(
            pad,
            y + fonts["rank"].metrics("linespace") - 4,
            str(result["year"]),
            "nw",
            fonts["meta"],
            MUTED,
        )

        title = fit_text(
            result["title"], fonts["title"], x_right - self.SCORE_W - x_text
        )
        self._label(x_text, y - 2, title, "nw", fonts["title"], TEXT)

        score = f"{result['score']:.4f}"
        self._label(x_right, y - 4, score, "ne", fonts["score"], TEXT_2)
        # A meter under the score makes the ranking visible at a glance.
        meter_w = 68
        ratio = result["score"] / best if best else 0.0
        meter_y = y + fonts["score"].metrics("linespace") + 2
        canvas.create_line(
            x_right - meter_w, meter_y, x_right, meter_y,
            fill=HAIRLINE, width=3, tags=("content",),
        )
        if ratio > 0:
            canvas.create_line(
                x_right - meter_w, meter_y, x_right - meter_w + meter_w * ratio, meter_y,
                fill=ACCENT if rank == 1 else TEXT_2, width=3, tags=("content",),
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
        badge_x = x_text
        limit = x_right - self.SCORE_W
        for text, color in badges:
            badge_w = measure(fonts["tag"], text) + 20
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
                tags=("content",),
            )
            self._label(
                badge_x + 10,
                badge_y + self.BADGE_H / 2,
                text,
                "w",
                fonts["tag"],
                color,
            )
            badge_x += badge_w + 7

        overview_y = badge_y + self.BADGE_H + 12
        overview_h = self._paragraph(
            x_text,
            overview_y,
            snippet(result["overview"]),
            fonts["body"],
            wrap,
            TEXT_2,
            result["matched_terms"],
        )

        meta_y = overview_y + overview_h + 10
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
            pad, bottom, width - pad, bottom,
            fill=HAIRLINE, tags=("content",),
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
        """Draw wrapped text with query terms in the accent colour."""
        words = text.split()
        stems = stems_of(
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
            fill=color,
            tags=("content", match_tag if matched else plain_tag),
        )


class _Field(tk.Canvas):
    """Text field with the loader's animated caret and border."""

    HEIGHT = 54
    RADIUS = 4
    PAD_X = 16

    def __init__(
        self,
        parent: Any,
        font: tkfont.Font,
        placeholder: str,
        command: Any,
    ) -> None:
        """Create the field.

        Args:
            parent: Frame that owns it.
            font: Entry font.
            placeholder: Shown while the field is empty and unfocused.
            command: Called on Return.
        """
        super().__init__(
            parent, height=self.HEIGHT, bg=BG, highlightthickness=0, bd=0,
            takefocus=1, cursor="xterm",
        )
        self.font = font
        self.placeholder = placeholder
        self.command = command
        self.text = ""
        self.caret = 0
        self.focus_level = 0.0
        self.caret_x = 0.0
        self.caret_target = 0.0
        self._job: str | None = None
        self._blink_on = True
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<FocusIn>", self._focus_in)
        self.bind("<FocusOut>", self._focus_out)
        self.bind("<Button-1>", self._clicked)
        self.bind("<Key>", self._key)
        self.bind("<Control-a>", lambda _e: self._select_all())
        self.bind("<Control-v>", lambda _e: self._paste())
        self.bind("<Control-c>", lambda _e: self._copy())
        self.bind("<Control-x>", lambda _e: self._cut())
        self.after(120, self.focus_set)

    # --- public ----------------------------------------------------------
    def get(self) -> str:
        """Return the typed text."""
        return self.text

    def set_text(self, text: str) -> None:
        """Replace the text and put the caret at the end."""
        self.text = text
        self.caret = len(text)
        self._caret_to_caret()
        self.caret_x = self.caret_target
        self._draw()

    def clear(self) -> None:
        """Empty the field."""
        self.text = ""
        self.caret = 0
        self._caret_to_caret()
        self._draw()

    # --- focus and caret -------------------------------------------------
    def _focus_in(self, _event: Any = None) -> None:
        self._blink_on = True
        self._start()

    def _focus_out(self, _event: Any = None) -> None:
        self._start()

    def _px(self, index: int) -> float:
        return self.PAD_X + measure(self.font, self.text[:index])

    def _caret_to_caret(self) -> None:
        self.caret_target = self._px(self.caret)

    def _clicked(self, event: Any) -> None:
        self.focus_set()
        offset = event.x - self.PAD_X
        index = 0
        while index < len(self.text) and measure(self.font, self.text[: index + 1]) <= offset:
            index += 1
        self.caret = index
        self._caret_to_caret()
        self._draw()

    def _start(self) -> None:
        if self._job is None:
            self._last = time.perf_counter()
            self._job = self.after(FRAME_MS, self._tick)

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        changed = False
        if self.caret_x != self.caret_target:
            self.caret_x = lerp_rate(self.caret_x, self.caret_target, dt, CARET_RATE)
            changed = True
        target_focus = 1.0 if self.focus_get() == self else 0.0
        if self.focus_level != target_focus:
            self.focus_level = lerp_rate(self.focus_level, target_focus, dt, LERP_RATE)
            changed = True
        blink = (now % 1.2) < 0.8
        if blink != self._blink_on:
            self._blink_on = blink
            changed = True
        if changed:
            self._draw()
        settled = (
            self.caret_x == self.caret_target and self.focus_level == target_focus
        )
        if self.focus_get() == self or not settled:
            self._job = self.after(33, self._tick)
        else:
            self._job = None

    # --- editing ---------------------------------------------------------
    def _key(self, event: Any) -> str:
        key = event.keysym
        if key in ("Return", "KP_Enter"):
            self.command()
            return "break"
        if key == "BackSpace":
            if self.caret:
                self.text = self.text[: self.caret - 1] + self.text[self.caret :]
                self.caret -= 1
        elif key == "Delete":
            self.text = self.text[: self.caret] + self.text[self.caret + 1 :]
        elif key == "Left":
            self.caret = max(0, self.caret - 1)
        elif key == "Right":
            self.caret = min(len(self.text), self.caret + 1)
        elif key == "Home":
            self.caret = 0
        elif key == "End":
            self.caret = len(self.text)
        elif event.char and event.char.isprintable():
            self.text = self.text[: self.caret] + event.char + self.text[self.caret :]
            self.caret += len(event.char)
        else:
            return ""
        self._caret_to_caret()
        self._blink_on = True
        self._draw()
        return "break"

    def _paste(self) -> str:
        try:
            clip = self.clipboard_get()
        except tk.TclError:
            return "break"
        self.text = self.text[: self.caret] + clip + self.text[self.caret :]
        self.caret += len(clip)
        self._caret_to_caret()
        self._draw()
        return "break"

    def _copy(self) -> str:
        return "break"

    def _cut(self) -> str:
        return "break"

    def _select_all(self) -> str:
        self.caret = len(self.text)
        self._caret_to_caret()
        self._draw()
        return "break"

    # --- drawing ---------------------------------------------------------
    def _draw(self) -> None:
        canvas = self
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        canvas.delete("all")
        border = mix(HAIRLINE, ACCENT, self.focus_level)
        round_rect(
            canvas, 0.5, 0.5, width - 0.5, height - 0.5, self.RADIUS,
            smooth=False, fill=SURFACE, outline=border,
        )
        middle = height / 2
        focused = self.focus_get() == self
        if self.text:
            offset = max(0.0, self.caret_x - (width - self.PAD_X * 2))
            canvas.create_text(
                self.PAD_X - offset, middle, text=self.text, anchor="w",
                font=self.font, fill=TEXT,
            )
            caret_x = self.caret_x - offset
        else:
            caret_x = self.PAD_X
            canvas.create_text(
                self.PAD_X, middle, text=self.placeholder, anchor="w",
                font=self.font, fill=MUTED,
            )
        if self.text and focused and self._blink_on:
            canvas.create_line(
                caret_x + 0.5, middle - self.font.metrics("linespace") / 2,
                caret_x + 0.5, middle + self.font.metrics("linespace") / 2,
                fill=TEXT, width=1,
            )


class _Button(tk.Canvas):
    """Loader-style primary button: hairline plate that fills with accent on hover."""

    HEIGHT = 54
    RADIUS = 2
    RATE = LERP_RATE

    def __init__(self, parent: Any, label: str, command: Any, font: tkfont.Font) -> None:
        """Create the button."""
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
        round_rect(
            canvas, 1, 1, width - 1, height - 1, self.RADIUS,
            smooth=False, fill=mix(SURFACE_HI, ACCENT, level),
            outline=mix(HAIRLINE, ACCENT, level),
        )
        draw_tracked(
            canvas,
            (width - tracked(self.label, self.font)) / 2,
            height / 2,
            self.label,
            self.font,
            mix(TEXT, INK, level),
            tags=(),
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


class _Constellation:
    """The launcher's drifting particle field, drawn behind the placeholder.

    Two layers. A static star map is drawn once per size: the loader's
    background is a dense web, and moving that many items would tie the canvas
    to the frame clock. On top of it, a few dozen particles drift and relink,
    which is the part that actually needs a tick.
    """

    COUNT = 32
    SPEED = 16.0
    LINK = 64.0
    NEAR = 26.0
    DOT_ALPHA = 0.34
    LINE_ALPHA = 0.38
    FRAME_MS = 110
    STARS = 110
    WEBS = 130
    WEB_LINK = 96.0

    def __init__(self, canvas: tk.Canvas, motion: bool) -> None:
        """Create the field owner without drawing anything yet."""
        self.canvas = canvas
        self.motion = motion
        self.job: str | None = None
        self.size = (0, 0)
        self.parts: list[list[float]] = []
        self.dots: list[int] = []
        self.lines: list[int] = []
        self.buckets: list[int] = []
        self.last = 0.0

    def start(self, width: float, height: float) -> None:
        """Draw the star map, then start drifting if motion is allowed."""
        if self.job is not None and self.size == (width, height):
            return
        if self.size == (width, height) and self.canvas.find_withtag("sky"):
            return
        self.stop()
        self.canvas.delete("sky")
        self.size = (width, height)
        if width < 160 or height < 120:
            return
        self._star_map(width, height)
        if not self.motion:
            return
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
        dot_color = mix(BG, TEXT_2, self.DOT_ALPHA)
        self.dots = [
            self.canvas.create_oval(
                x - 1.5, y - 1.5, x + 1.5, y + 1.5,
                fill=dot_color, outline="", tags=("sky",),
            )
            for x, y, _dx, _dy in self.parts
        ]
        self.tints = [mix(BG, TEXT_2, self.LINE_ALPHA * step / 3) for step in range(4)]
        self.lines = [
            self.canvas.create_line(
                0, 0, 0, 0, fill=self.tints[1], tags=("sky",), state="hidden"
            )
            for _ in range(self.COUNT + 10)
        ]
        self.buckets = [-1] * len(self.lines)
        self.last = time.perf_counter()
        self.job = self.canvas.after(self.FRAME_MS, self._tick)

    def _star_map(self, width: float, height: float) -> None:
        """Rasterise the fixed layer into one image item.

        Tk repaints every canvas item that overlaps a moved item's old and new
        boxes, and a drifting dot dirties most of the canvas. A dense web as
        separate items therefore costs more than the animation itself, so the
        fixed layer is rasterised once and drawn as a single image.
        """
        w, h = int(width), int(height)
        state = 0x51A7F00D

        def rnd() -> int:
            nonlocal state
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            return state & 0xFFFF

        def rgb(colour: str) -> bytes:
            return bytes.fromhex(colour[1:])

        points = [(rnd() / 65535 * width, rnd() / 65535 * height) for _ in range(self.STARS)]
        # Keep the middle clear so the star web never strikes through the copy.
        half_w = min(480.0, width * 0.42)
        cx, cy = width / 2, height / 2
        left, right, top, bottom = cx - half_w, cx + half_w, cy - 120, cy + 120

        def clear(x: float, y: float) -> bool:
            return not (left < x < right and top < y < bottom)

        points = [point for point in points if clear(*point)]
        pixels = bytearray(rgb(BG) * (w * h))
        node, link, ring = rgb(mix(BG, TEXT_2, 0.22)), rgb(mix(BG, TEXT_2, 0.13)), rgb(
            mix(BG, TEXT_2, 0.3)
        )

        def put(x: float, y: float, colour: bytes) -> None:
            if 0 <= x < w and 0 <= y < h:
                start = (int(y) * w + int(x)) * 3
                pixels[start : start + 3] = colour

        def line(x0: float, y0: float, x1: float, y1: float, colour: bytes) -> None:
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            dx, dy = abs(x1 - x0), -abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx + dy
            while True:
                put(x0, y0, colour)
                if x0 == x1 and y0 == y1:
                    return
                double = 2 * err
                if double >= dy:
                    err += dy
                    x0 += sx
                if double <= dx:
                    err += dx
                    y0 += sy

        for x, y in points:
            put(x, y, node)
        drawn = 0
        for index, (x, y) in enumerate(points):
            if drawn >= self.WEBS:
                break
            near = sorted(
                (
                    ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5,
                    ox,
                    oy,
                )
                for ox, oy in points[index + 1 :]
                if abs(ox - x) < self.WEB_LINK and abs(oy - y) < self.WEB_LINK
            )[:2]
            for distance, ox, oy in near:
                if distance > self.WEB_LINK or not clear(
                    (x + ox) / 2, (y + oy) / 2
                ):
                    continue
                line(x, y, ox, oy, link)
                drawn += 1
                if drawn >= self.WEBS:
                    break
        ring_points = (
            (4, 0), (3, 2), (2, 3), (0, 4), (-2, 3), (-3, 2),
            (-4, 0), (-3, -2), (-2, -3), (0, -4), (2, -3), (3, -2),
        )
        for x, y in points[:: max(1, len(points) // 6)][:6]:
            for dx, dy in ring_points:
                put(x + dx, y + dy, ring)

        path = os.path.join(tempfile.gettempdir(), f"cinesearch-sky-{os.getpid()}.ppm")
        with open(path, "wb") as handle:
            handle.write(b"P6\n%d %d\n255\n" % (w, h))
            handle.write(pixels)
        try:
            self.image = tk.PhotoImage(file=path)
        finally:
            os.remove(path)
        self.canvas.create_image(0, 0, anchor="nw", image=self.image, tags=("sky",))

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
        radius = 1.5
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
            bucket = 3 if distance <= self.NEAR else int((1.0 - (distance - self.NEAR) / span) * 3)
            if bucket != self.buckets[index]:
                self.canvas.itemconfigure(
                    item, fill=self.tints[bucket], state="normal"
                )
                self.buckets[index] = bucket
        self.job = self.canvas.after(self.FRAME_MS, self._tick)


class CineSearchApp(ctk.CTk):
    """Dark-mode search window: fields, pipeline strip and a result list."""

    def __init__(self, engine: SearchEngine | None = None) -> None:
        """Build the window and load the index."""
        super().__init__(fg_color=BG)
        self.engine = engine or SearchEngine()
        self.motion = not reduced_motion()
        self._resolve_fonts()
        self._window_fade_in()

        self.title("CineSearch")
        self.geometry("1240x900")
        self.minsize(1040, 740)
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
            for attribute, colour in {35: 0x000D0B0B, 36: 0x00FFFFFF}.items():
                dwm.DwmSetWindowAttribute(
                    parent, attribute, ctypes.byref(ctypes.c_int(colour)), 4
                )
        except Exception:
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
            "display": tkfont.Font(self, family=semibold, size=34),
            "title": tkfont.Font(self, family=semibold, size=21),
            "rank": tkfont.Font(self, family=mono, size=24),
            "score": tkfont.Font(self, family=mono, size=18),
            "caption": tkfont.Font(self, family=mono, size=9),
            "label": tkfont.Font(self, family=mono, size=11),
            "body": tkfont.Font(self, family=sans, size=15),
            "hint": tkfont.Font(self, family=sans, size=19),
            "subhint": tkfont.Font(self, family=sans, size=13),
            "meta": tkfont.Font(self, family=mono, size=12),
            "tag": tkfont.Font(self, family=mono, size=10),
            "chip": tkfont.Font(self, family=mono, size=12),
            "button": tkfont.Font(self, family=semibold, size=13),
            "field": tkfont.Font(self, family=sans, size=16),
        }

    @staticmethod
    def _first(available: set[str], *candidates: str) -> str:
        """Return the first installed family from ``candidates``."""
        for family in candidates:
            if family in available:
                return family
        return candidates[-1]

    def _ctk_font(self, size: int, *, mono: bool = False, semibold: bool = False) -> ctk.CTkFont:
        """Build a CTk font for chrome widgets."""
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
        header.grid(row=0, column=0, sticky="ew", padx=36, pady=(28, 0))
        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            brand,
            text="CineSearch",
            font=self._ctk_font(34, semibold=True),
            text_color=TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand,
            text="1,999 Hollywood and Egyptian titles",
            font=self._ctk_font(13),
            text_color=MUTED,
        ).pack(anchor="w", pady=(4, 0))

        readout = ctk.CTkFrame(header, fg_color="transparent")
        readout.grid(row=0, column=1, sticky="ne")
        self.latency = ctk.CTkLabel(
            readout, text="\u2014", font=self._ctk_font(26, mono=True), text_color=MUTED
        )
        self.latency.pack(anchor="e")
        self._caption(readout, "Search ms").pack(anchor="e")

    def _build_search_bar(self) -> None:
        """Add the plot field and the launch button."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=36, pady=(28, 0))
        bar.grid_columnconfigure(0, weight=1)

        self.query = _Field(
            bar, self.fonts["field"], "Describe a movie or series plot\u2026",
            self._on_search,
        )
        self.query.grid(row=0, column=0, sticky="ew", padx=(0, 14))

        self.launch = _Button(bar, "SEARCH", self._on_search, self.fonts["button"])
        self.launch.configure(width=180)
        self.launch.grid(row=0, column=1, sticky="ns")

    def _build_controls(self) -> None:
        """Add the model, experiment-setup and region selectors."""
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=36, pady=(22, 0))
        self.model_var = ctk.StringVar(value="BM25")
        self.setup_var = ctk.StringVar(value=SETUPS[0])
        self.region_var = ctk.StringVar(value=REGIONS[0])
        self.menus: list[Any] = []
        groups = (
            ("Model", self.model_var, list(MODELS), 170),
            ("Experiment setup", self.setup_var, list(SETUPS), 340),
            ("Region", self.region_var, list(REGIONS), 180),
        )
        for index, (label, variable, values, width) in enumerate(groups):
            group = ctk.CTkFrame(controls, fg_color="transparent")
            group.grid(row=0, column=index, sticky="w", padx=(0 if index == 0 else 28, 0))
            self._caption(group, label).pack(anchor="w", pady=(0, 8))
            menu = ctk.CTkOptionMenu(
                group,
                variable=variable,
                values=values,
                width=width,
                height=38,
                corner_radius=4,
                fg_color=SURFACE,
                button_color=SURFACE_HI,
                button_hover_color=HAIRLINE,
                text_color=TEXT,
                dropdown_fg_color=SURFACE,
                dropdown_hover_color=SURFACE_HI,
                dropdown_text_color=TEXT,
                font=self._ctk_font(14),
                dropdown_font=self._ctk_font(14),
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
                popup.configure(borderwidth=0, activeborderwidth=0, relief="flat")

            popup._configure_menu_for_platforms = flatten
            flatten()
        except AttributeError:
            pass

    def _build_strip(self) -> None:
        """Add the preprocessing transparency strip."""
        self.strip = tk.Canvas(self, height=46, bg=BG, highlightthickness=0, bd=0)
        self.strip.grid(row=3, column=0, sticky="ew", padx=36, pady=(20, 0))
        self._strip_trace = ("", "", "")
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())

    def _draw_strip(self) -> None:
        """Lay the trace out on the strip, truncating it to the available width."""
        canvas = self.strip
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1:
            return
        round_rect(
            canvas, 0, 0, width, height, 6,
            smooth=False, fill=SURFACE, outline=HAIRLINE,
        )
        label_font, text_font = self.fonts["label"], self.fonts["meta"]
        tokens, stems, expanded = self._strip_trace
        stems = "no content words" if stems in ("", "\u2014") else stems
        middle = height / 2
        x = 18
        canvas.create_text(
            x, middle, text="PIPELINE", anchor="w", font=label_font, fill=ACCENT
        )
        x += measure(label_font, "PIPELINE") + 18

        arrow, dot = "\u2192", "\u00b7"
        gap = 10
        arrow_w = measure(text_font, arrow) + gap * 2
        expanded_text = f"expanded: {expanded}"
        room = width - 18 - x

        if not tokens:
            canvas.create_text(
                x, middle,
                text="run a query to see the tokeniser at work",
                anchor="w", font=text_font, fill=MUTED,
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
        row.grid(row=4, column=0, sticky="ew", padx=36, pady=(24, 10))
        row.grid_columnconfigure(0, weight=1)
        self._caption(row, "Ranked results", TEXT_2).grid(row=0, column=0, sticky="w")
        self.count = ctk.CTkLabel(
            row, text="", font=self._ctk_font(12, mono=True), text_color=MUTED
        )
        self.count.grid(row=0, column=1, sticky="e")

    def _build_results(self) -> None:
        """Add the results canvas and its scrollbar."""
        area = tk.Frame(self, bg=BG)
        area.grid(row=5, column=0, sticky="nsew", padx=(36, 16), pady=(0, 28))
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
        self.sky = _Constellation(self.canvas, self.motion)
        self._chips: dict[int, list[float]] = {}
        self._chip_job: str | None = None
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
    def _on_control_change(self, _value: str | None = None) -> None:
        """Re-run the current query when a selector changes."""
        if self.query.get().strip():
            self._on_search()

    def _on_search(self, _event: Any = None) -> str:
        """Search the current query and repaint the strip and result list."""
        query = self.query.get().strip()
        if not query:
            self.latency.configure(text="\u2014", text_color=MUTED)
            self.count.configure(text="")
            self.phase = "start"
            self._strip_trace = ("", "", "")
            self._draw_strip()
            self._render([])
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
        """Draw the result list, or the placeholder when there are none."""
        self.results = results
        self.canvas.delete("content")
        self._chips.clear()
        self._canvas_w = max(320, self.canvas.winfo_width())
        self._canvas_h = self.canvas.winfo_height()
        width = max(320, self._canvas_w)
        if not results:
            self.sky.start(width, self._canvas_h)
            self._draw_placeholder(width, self._canvas_h)
            self.canvas.configure(scrollregion=(0, 0, width, max(1, self._canvas_h)))
            self.canvas.yview_moveto(0)
            self._sync_scroll()
            if animate:
                self._reveal_placeholder()
            return

        self.sky.stop()
        self.canvas.delete("sky")
        wrap = max(200, width - _Row.META_W - _Row.PAD * 2 - _Row.SCORE_W)
        wrap_full = max(200, width - _Row.META_W - _Row.PAD * 2)

        y = 0
        best = max((result["score"] for result in results), default=0.0)
        for index, result in enumerate(results):
            art = _Row(self.canvas, self.fonts)
            y += art.draw(y, width, index + 1, result, wrap, wrap_full, best)
        panel = round_rect(
            self.canvas, 0, 0, width, max(y, 8),
            _Row.RADIUS, smooth=False, fill=SURFACE, outline=HAIRLINE,
            tags=("content",),
        )
        self.canvas.tag_lower(panel)
        self.canvas.create_line(
            1, 16, 1, min(148, y - 16), fill=ACCENT, width=2, tags=("content",)
        )
        self.canvas.configure(scrollregion=(0, 0, width, max(y, 1)))
        self.canvas.yview_moveto(0)
        self._sync_scroll()

    def _draw_placeholder(self, width: float, height: float) -> None:
        """Draw the start state, or the no-match state, with example queries."""
        canvas = self.canvas
        height = max(120, height)
        caption_font = self.fonts["label"]
        hint_font = self.fonts["hint"]
        sub_font = self.fonts["subhint"]
        chip_font = self.fonts["chip"]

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
            chip_w = measure(chip_font, text) + 34
            if row and used + chip_w + 12 > width - 80:
                rows.append(row)
                row, used = [], 0
            row.append((text, chip_w))
            used += chip_w + 12
        if row:
            rows.append(row)

        chip_h, chip_gap = 34, 10
        block = (
            caption_font.metrics("linespace")
            + 12
            + hint_font.metrics("linespace")
            + 8
            + sub_font.metrics("linespace")
            + 28
            + len(rows) * (chip_h + chip_gap)
        )
        y = max(24, (height - block) // 2)
        middle = width / 2

        draw_tracked(
            canvas, middle - tracked(caption, caption_font) / 2, y + 6,
            caption, caption_font, ACCENT, tags=("content", "ph"),
        )
        y += caption_font.metrics("linespace") + 12
        canvas.create_text(
            middle, y, text=headline, anchor="n", font=hint_font, fill=TEXT,
            tags=("content", "ph"),
        )
        y += hint_font.metrics("linespace") + 8
        canvas.create_text(
            middle, y, text=subline, anchor="n", font=sub_font, fill=MUTED,
            tags=("content", "ph"),
        )
        y += sub_font.metrics("linespace") + 28

        for index, chips in enumerate(rows):
            row_w = sum(chip_w for _text, chip_w in chips) + 12 * (len(chips) - 1)
            x = (width - row_w) / 2
            for text, chip_w in chips:
                tag = f"example{index}-{text}"
                chip = round_rect(
                    canvas, x, y, x + chip_w, y + chip_h, 5,
                    smooth=False, fill="", outline=HAIRLINE,
                    tags=("content", "ph", tag),
                )
                canvas.create_text(
                    x + chip_w / 2, y + chip_h / 2, text=text, font=chip_font,
                    fill=TEXT_2, tags=("content", "ph", tag),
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
                x += chip_w + 12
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
            except tk.TclError:
                continue
            if value != target:
                live[item] = [value, target]
        self._chips = live
        if live:
            self._chip_job = self.after(FRAME_MS, self._step_chips)

    def _run_example(self, text: str) -> None:
        """Put an example query in the field and run it."""
        self.query.set_text(text)
        self.query.focus_set()
        self._on_search()

    def _reveal_placeholder(self) -> None:
        """Rise and settle the placeholder the way the loader opens a modal."""
        if not self.motion:
            return
        canvas = self.canvas
        canvas.move("ph", 0, RISE_PX)
        offset = [float(RISE_PX)]
        started = time.perf_counter()

        def step() -> None:
            progress = min(1.0, (time.perf_counter() - started) * 1000 / RISE_MS)
            eased = ease_out(progress)
            target = RISE_PX * (1.0 - eased)
            canvas.move("ph", 0, target - offset[0])
            offset[0] = target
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
        """Focus the query field when ``/`` is pressed outside a text field."""
        if isinstance(self.focus_get(), (_Field, tk.Entry, tk.Text)):
            return None
        self.query.focus_set()
        return "break"

    def _on_escape(self, _event: Any) -> str | None:
        """Clear the query and return to the start state."""
        if not self.query.get():
            return None
        self.query.clear()
        self._on_search()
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
