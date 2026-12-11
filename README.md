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

Type a plot and press Enter or hit Search. `/` jumps to the box, Escape clears it. The three setups run what they say: 1 is the baseline, 2 adds thesaurus expansion, 3 adds expansion plus the field multipliers. The GUI targets CustomTkinter 6.0; its single-file Windows build is described under [Windows executable](#windows-executable), and every data file is loaded through `get_resource_path` from the `_MEIPASS` unpack directory.

## Windows executable

The single-file build is driven by `CineSearch.spec`, so one command works on every platform:

```bash
pip install -r requirements-build.txt
pyinstaller --noconfirm CineSearch.spec
```

`requirements-build.txt` pins the runtime, packaging and test dependencies the build needs, and its pins match `requirements.txt`.

That writes `dist/CineSearch.exe` on Windows and `dist/CineSearch` on Linux and macOS. The spec adds `index.pkl`, `data/catalog.json` and `data/synonyms.json` at the paths `src/resources.py` resolves from `sys._MEIPASS`, and `packaging/hooks/hook-customtkinter.py` adds CustomTkinter's theme, font and icon assets.

`.github/workflows/windows-exe.yml` builds the executable on `windows-latest` for pushes to `main` and for pull requests, runs it outside the project tree, and uploads the `.exe` with the JSON report its own `--self-check` wrote. That run is the Windows verification. A build made on Linux proves the spec, the bundled data and the search engine, but it cannot open the window.

Check a build by hand:

```bash
dist/CineSearch.exe --self-check --self-check-out selfcheck.json
python packaging/verify_bundle.py selfcheck.json
```

`--self-check` loads the index, the catalog and the thesaurus exactly as the window does, runs one query through both models and all three setups, and writes the result. It needs no display, so it also works on a headless machine.

The `--add-data` command line from issue #11 still works if you prefer it; on Windows it is:

```bash
pyinstaller --noconfirm --onefile --windowed --name CineSearch \
  --collect-all customtkinter \
  --add-data "index.pkl;." \
  --add-data "data/catalog.json;data" \
  --add-data "data/synonyms.json;data" \
  src/app.py
```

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
