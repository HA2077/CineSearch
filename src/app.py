"""CustomTkinter desktop GUI for the CineSearch retrieval demo.

The window is a thin shell over :class:`src.rankers.SearchEngine`: it renders
the query trace so the NLP pipeline is visible during the live demo and shows
one card per ranked document with its score and per-field hit counts.
"""

from __future__ import annotations

import time
from typing import Any

import customtkinter as ctk

from src.rankers import SearchEngine

MODELS: dict[str, str] = {"BM25": "bm25", "TF-IDF Cosine": "tfidf"}
SETUPS = (
    "Setup 1: Baseline",
    "Setup 2: Synonym Expansion",
    "Setup 3: Field Weighting + Expansion",
)
REGIONS = ("All", "International", "Egyptian")
TOP_K = 10
SNIPPET_CHARS = 240
WRAP_WIDTH = 680  # keeps a card inside the window at its 820px minimum width


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and truncate an overview to a card-sized snippet.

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


def trace_summary(trace: dict[str, Any]) -> str:
    """Render the preprocessing strip from a query trace.

    Args:
        trace: ``query_trace`` mapping returned by ``SearchEngine.search``.

    Returns:
        One-line summary of tokens, stems and expanded terms.
    """
    tokens = " ".join(trace["tokens"][:10]) or "\u2014"
    stems = ", ".join(dict.fromkeys(trace["stems"])) or "\u2014"
    expanded = ", ".join(trace["expanded_terms"]) or "none"
    return f"Tokens: {tokens}    \u2192    Stems: {stems}    \u00b7    Expanded: {expanded}"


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
    return f"Matched: {matched}    |    Fields: {counts}"


class CineSearchApp(ctk.CTk):
    """Dark-mode search window: control bar, trace strip and result cards."""

    def __init__(self, engine: SearchEngine | None = None) -> None:
        """Build the window and load the index.

        Args:
            engine: Prebuilt engine for tests; loaded from disk when omitted.

        Returns:
            None.
        """
        super().__init__()
        self.engine = engine or SearchEngine()
        self.title("CineSearch")
        self.geometry("1000x780")
        self.minsize(820, 560)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)
        self._build_header()
        self._build_search_bar()
        self._build_controls()
        self._build_strip()
        self.results_frame = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.results_frame.grid(
            row=4, column=0, sticky="nsew", padx=16, pady=(0, 16)
        )
        self.results_frame.grid_columnconfigure(0, weight=1)

    def _build_header(self) -> None:
        """Add the product title and the live status line."""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="CineSearch",
            font=ctk.CTkFont(size=24, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.status = ctk.CTkLabel(
            header, text="Ready", text_color="#8f939b", anchor="e"
        )
        self.status.grid(row=0, column=1, sticky="e")

    def _build_search_bar(self) -> None:
        """Add the plot entry box, Enter binding and Search button."""
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        bar.grid_columnconfigure(0, weight=1)
        self.query = ctk.CTkEntry(
            bar,
            height=40,
            placeholder_text="Describe a movie or series plot\u2026",
        )
        self.query.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.query.bind("<Return>", self._on_search)
        ctk.CTkButton(
            bar, text="Search", width=110, height=40, command=self._on_search
        ).grid(row=0, column=1)

    def _build_controls(self) -> None:
        """Add the model, experiment-setup and region selectors."""
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=16, pady=4)
        self.model_var = ctk.StringVar(value="BM25")
        self.setup_var = ctk.StringVar(value=SETUPS[0])
        self.region_var = ctk.StringVar(value=REGIONS[0])
        selectors = (
            ("Model", self.model_var, list(MODELS), 160),
            ("Experiment setup", self.setup_var, list(SETUPS), 290),
            ("Region", self.region_var, list(REGIONS), 150),
        )
        for column, (label, variable, values, width) in enumerate(selectors):
            ctk.CTkLabel(controls, text=label, text_color="#8f939b").grid(
                row=0, column=column * 2, sticky="w", padx=(0 if column == 0 else 16, 6)
            )
            ctk.CTkOptionMenu(
                controls,
                variable=variable,
                values=values,
                width=width,
                command=self._on_control_change,
            ).grid(row=0, column=column * 2 + 1, sticky="w")

    def _build_strip(self) -> None:
        """Add the preprocessing transparency strip."""
        self.strip = ctk.CTkLabel(
            self,
            text="Tokens: \u2014    \u2192    Stems: \u2014    \u00b7    Expanded: none",
            fg_color="#1b1d21",
            corner_radius=8,
            anchor="w",
            justify="left",
            wraplength=900,
            font=ctk.CTkFont(size=12),
            text_color="#a8adb7",
        )
        self.strip.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 10), ipady=6)

    def _on_control_change(self, _value: str | None = None) -> None:
        """Re-run the current query when a selector changes."""
        if self.query.get().strip():
            self._on_search()

    def _on_search(self, _event: Any = None) -> str:
        """Search the current query and repaint the strip and result cards.

        Args:
            _event: Optional Tk event from the Enter binding.

        Returns:
            ``"break"`` so Enter does not also insert a newline.
        """
        query = self.query.get().strip()
        if not query:
            self.status.configure(text="Type a plot description to search.")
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

        self.strip.configure(text=trace_summary(output["query_trace"]))
        note = (
            ""
            if setup == SETUPS[0]
            else f" \u00b7 {setup.split(':')[0]} pending #7/#8, baseline used"
        )
        self.status.configure(
            text=f"{len(results)} results \u00b7 {elapsed:.1f} ms{note}"
        )
        self._render(results)
        return "break"

    def _render(self, results: list[dict[str, Any]]) -> None:
        """Replace the scrollable frame contents with one card per result."""
        for child in self.results_frame.winfo_children():
            child.destroy()
        if not results:
            ctk.CTkLabel(
                self.results_frame,
                text="No titles matched that plot.",
                text_color="#8f939b",
            ).grid(row=0, column=0, pady=24)
            return
        for rank, result in enumerate(results, start=1):
            self._card(rank, result).grid(
                row=rank - 1, column=0, sticky="ew", pady=(0, 10)
            )

    def _card(self, rank: int, result: dict[str, Any]) -> ctk.CTkFrame:
        """Build one result card.

        Args:
            rank: 1-based position in the displayed list.
            result: Ranked result from ``SearchEngine.search``.

        Returns:
            Card frame, not yet gridded.
        """
        card = ctk.CTkFrame(self.results_frame, fg_color="#232529", corner_radius=10)
        card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            card,
            text=f"#{rank}",
            width=44,
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#5aa9e6",
        ).grid(row=0, column=0, padx=(14, 4), pady=(12, 0), sticky="nw")
        ctk.CTkLabel(
            card,
            text=f"{result['title']} ({result['year']})",
            anchor="w",
            justify="left",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=0, column=1, pady=(12, 0), sticky="w")
        ctk.CTkLabel(
            card,
            text=f"Score {result['score']:.4f}",
            text_color="#8f939b",
        ).grid(row=0, column=2, padx=(8, 14), pady=(12, 0), sticky="e")

        badges = ctk.CTkFrame(card, fg_color="transparent")
        badges.grid(row=1, column=1, columnspan=2, sticky="w", pady=(6, 0))
        for text, color in self._badges(result):
            ctk.CTkLabel(
                badges,
                text=text,
                fg_color=color,
                corner_radius=6,
                height=20,
                width=max(38, len(text) * 7 + 16),
                font=ctk.CTkFont(size=11),
            ).pack(side="left", padx=(0, 6))

        ctk.CTkLabel(
            card,
            text=snippet(result["overview"]),
            anchor="w",
            justify="left",
            wraplength=WRAP_WIDTH,
            text_color="#c9cdd4",
            font=ctk.CTkFont(size=13),
        ).grid(row=2, column=1, columnspan=2, padx=(0, 14), pady=(8, 0), sticky="w")
        ctk.CTkLabel(
            card,
            text=field_breakdown(result),
            anchor="w",
            justify="left",
            wraplength=WRAP_WIDTH,
            text_color="#8f939b",
            font=ctk.CTkFont(size=11),
        ).grid(
            row=3, column=1, columnspan=2, padx=(0, 14), pady=(6, 12), sticky="w"
        )
        return card

    def _badges(self, result: dict[str, Any]) -> list[tuple[str, str]]:
        """Return ``(text, colour)`` badge pairs for type, region and genres."""
        region_color = "#6b4a2f" if result["region"] == "Egyptian" else "#33506b"
        badges = [(result["type"], "#33506b"), (result["region"], region_color)]
        badges.extend((genre, "#34373e") for genre in result["genres"][:3])
        return badges


def main() -> None:
    """Launch the desktop GUI."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    CineSearchApp().mainloop()


if __name__ == "__main__":
    main()
