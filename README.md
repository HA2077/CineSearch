# CineSearch

CineSearch is an offline desktop information retrieval engine built to find movies and TV series from plain-English plot descriptions.

## 50% Check-in Status (December 8, 2026)

Delivered:

- `data/catalog.json`: cleaned movie/series catalog with sequential ids.
- `src/preprocessing.py`: deterministic offline tokenization, stopwords and Snowball stemming.
- `src/indexer.py` + `index.pkl`: field-aware inverted index with document frequencies, both IDF variants, field lengths and L2 document norms.
- `src/rankers.py`: baseline BM25 and TF-IDF cosine search through `SearchEngine`.
- `src/resources.py`: shared `get_resource_path` for source runs and PyInstaller bundles.
- `src/app.py`: CustomTkinter desktop GUI, see [Desktop GUI](#desktop-gui).

## Desktop GUI

```bash
.venv/bin/python -m src.app
```

A plot box, three selectors, the preprocessing strip and the ranked list. The strip shows what the tokeniser did with the query (tokens, stems, expanded terms), which is the part worth having on screen during the demo. Changing the model, the setup or the region reruns the last query.

Type a plot and press Enter or hit Search. `/` jumps to the box, Escape clears it. The three setups run what they say: 1 is the baseline, 2 adds thesaurus expansion, 3 adds expansion plus the field multipliers. The GUI targets CustomTkinter 6.0; its single-file Windows build relies on PyInstaller 6.22+ collecting CTk theme and font assets, with all data files loaded through `get_resource_path` from the `_MEIPASS` unpack directory.

## Dataset

- 1,999 entries, ids 1–1999: 1,000 movies / 999 series; 1,450 International / 549 Egyptian.
- Fields: `id`, `tmdb_id` (kept for provenance, unused by retrieval), `title`, `type`, `region`, `year`, `genres`, `keywords`, `overview`.
- 1,118 entries have empty `keywords` (every series and 119 Egyptian movies); 47 have empty `genres`. The indexer handles empty fields without error.
- All `year` values are integers. Two null years were inferred from overview text, one undated record was removed, and the last 16 ids were renumbered to keep ids sequential.

## Setup and Commands

```bash
pip install -r requirements.txt
.venv/bin/python -m src.indexer
.venv/bin/python -m pytest -q
```

## Retrieval

- Setups: `baseline` (no expansion, equal weights), `expansion` (thesaurus synonyms from `data/synonyms.json` at weight 0.45), `weighted_expansion` (expansion plus the field multipliers: BM25F under BM25, weighted cosine under TF-IDF).

- Indexed fields: `title`, `keywords`, `genres`, `overview`. Setup 1 uses equal field weights; Setup 3 uses 2.5 / 2.0 / 1.5 / 1.0.
- BM25 uses `k1 = 1.5`, `b = 0.75`. TF-IDF uses sublinear TF `1 + log(tf)`, IDF `log(N/df)`, and cosine normalization by precomputed L2 norms.
- Equal scores break by ascending `doc_id`; reported scores are rounded to four decimals.
- Field-length averages include only documents where that field has tokens. Baseline BM25 therefore uses `avgdl = 51.86` (sum of per-field averages) versus the corpus mean total length of `40.37`. This is inflated but consistent with the per-field normalization BM25F uses in Setup 3.

## Usage

```python
from src.rankers import SearchEngine

engine = SearchEngine()
output = engine.search("chemistry teacher cooks illegal drugs", model="bm25")
for result in output["results"][:5]:
    print(result["doc_id"], result["title"], result["score"])
```

Each result contains `doc_id`, `score`, `matched_terms`, `field_hits` and the full catalog metadata. `query_trace` exposes raw text, tokens, filtered terms, stems and query weights.

## Remaining Work (December 15)

#9 (benchmark qrels), #10 (evaluation harness), #11 (Windows packaging), #12 (final report).
