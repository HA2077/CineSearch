# CineSearch: Sequential Project & Implementation Plan

**Milestone 1 (50% Check-in):** December 8, 2026  
**Milestone 2 (Final Submission):** December 15, 2026

## 1. Project Architecture & Tech Stack Decisions

To showcase core Information Retrieval (IR) concepts clearly while delivering a polished standalone `.exe`, CineSearch uses a clean separation between **offline dataset/index building** and **online desktop retrieval**:

* **Catalog Scale & Mix (~1,000 Entries):**
  * **~750–800 Hollywood / International Blockbusters & Iconic Series** (e.g., *Breaking Bad*, *Inception*, *The Dark Knight*) sourced from Kaggle TMDB CSV dumps (`original_language == 'en'`, sorted by `vote_count`).
  * **~200–250 Classic & Modern Egyptian Movies & TV Series** (e.g., *El-Feel El-Azraq*, *El-Kabeer Awi*, *Sabe' Gar*, *Bab El-Hadid*, *Kira & El Gin*) filtered from Kaggle TMDB dumps via `original_language == 'ar'` + `origin_country == 'EG'` (or production country Egypt) using their **English titles and English overviews**.

* **Modern Desktop GUI (`CustomTkinter`):**
  * Replaces legacy `tkinter` with **CustomTkinter** for a clean dark-mode, card-based cinema search interface that compiles cleanly with PyInstaller (`--onefile`) without heavy Chromium bloat.
  * **UI Controls for the Doctor/Evaluator:**
    * Live query search box + top-$K$ selector.
    * **Ranking Model Toggle:** `TF-IDF + Cosine Similarity` vs. `BM25 / BM25F`.
    * **Experiment Mode Selector:** `1. Baseline` | `2. Synonym Expansion` | `3. Field Weighting + Expansion`.
    * **Explainability Drawer / Score Breakdown:** Displays matched stemmed tokens, per-field hits (`Title`, `Keywords`, `Genres`, `Overview`), and exact numeric score for every result card so the retrieval math is transparent during live demos.

* **Dual Retrieval Modes (Lecture Alignment):**
  * **Vector Space Model (TF-IDF + Cosine Similarity):** Sublinear TF weighting ($1 + \log(\text{tf})$) $\times$ IDF ($\log(N / \text{df})$), normalized via document L2 vector length.
  * **Probabilistic Model (Okapi BM25 / BM25F):** Field-weighted term frequency aggregation prior to non-linear saturation ($k_1 = 1.5, b = 0.75$).

## 2. Repository Structure

```text
CineSearch/
├── data/
│   ├── raw/                     # Raw Kaggle CSV dumps (ignored via .gitignore)
│   ├── catalog.json             # Final cleaned 1,000-entry JSON dataset
│   ├── synonyms.json            # Domain & cultural plot-synonym dictionary
│   └── qrels.json               # 25–30 test queries + binary ground-truth labels
├── notebooks/
│   └── build_catalog.ipynb      # Jupyter pipeline to merge, clean & export catalog.json
├── src/
│   ├── preprocessing.py         # Tokenization, static stopwords, Snowball stemming
│   ├── indexer.py               # Inverted index builder & serializer (index.pkl)
│   ├── expander.py              # Query synonym expansion with decay weights
│   ├── rankers.py               # TF-IDF Cosine & BM25/BM25F scoring engines
│   ├── evaluate.py              # Precision, Recall, and P@5 benchmark runner
│   └── app.py                   # CustomTkinter desktop GUI
├── index.pkl                    # Pre-built serialized inverted index
├── requirements.txt             # Pinned Python dependencies
├── CineSearch.spec              # PyInstaller build configuration
├── .gitignore                   # Excludes data/raw/, build/, dist/, __pycache__/
├── AGENTS.md                    # AI coding agent instructions, conventions & commands
├── issues.md                    # Sequential agent-ready task tickets
└── PLAN.md                      # This sequential execution plan
```

## 3. Milestone Checklist Summary

| Date | Milestone | Required Deliverables |
| :--- | :--- | :--- |
| **Dec 8, 2026** | **50% Check-in** | `catalog.json` (~1,000 Hollywood + Egyptian titles), `preprocessing.py`, `indexer.py` (`index.pkl`), and working `CustomTkinter` GUI with baseline search |
| **Dec 15, 2026** | **Final Submission** | Packaged `CineSearch.exe`, full source code, `qrels.json`, evaluation tables (Precision, Recall, P@5 across 3 setups $\times$ 2 models), and final report |