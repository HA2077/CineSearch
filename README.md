<p align="center">
  <h1 align="center">CineSearch</h1>
  <p align="center"><b>Find movies and series from a plain-English plot description completely offline.</b></p>
  <p align="center">
    <a href="https://github.com/HA2077/CineSearch/releases/download/v1.0/CineSearch.exe">
      <img alt="Download CineSearch.exe" src="https://img.shields.io/badge/Download-CineSearch.exe-F5C518?style=for-the-badge&logo=windows&logoColor=black">
    </a>
  </p>
  <p align="center">
    <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
    <img alt="License" src="https://img.shields.io/badge/License-GPLv3-blue.svg">
    <img alt="Offline" src="https://img.shields.io/badge/100%25-Offline-brightgreen">
    <img alt="Tests" src="https://img.shields.io/badge/tests-118%20passing-success">
    <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows-blue">
  </p>
  <p align="center">
    <a href="#download">Download</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#evaluation">Evaluation</a> ·
    <a href="#contributors">Contributors</a> ·
    <a href="#license">License</a>
  </p>
</p>

CineSearch is an offline desktop information retrieval engine that finds movies and TV series from plain-English plot descriptions. It combines a curated Hollywood/Egyptian catalog, deterministic NLP preprocessing, a field-aware inverted index and two ranking families with three experiment setups.

## Download

The final Windows build is published on GitHub:

- [CineSearch.exe (v1.0)](https://github.com/HA2077/CineSearch/releases/download/v1.0/CineSearch.exe)
- [Release notes](https://github.com/HA2077/CineSearch/releases/tag/v1.0)

It is a single-file executable built by [`CineSearch.spec`](CineSearch.spec); no Python installation is required. Windows may warn about an unsigned PyInstaller binary. The build pins live in [`requirements-build.txt`](requirements-build.txt), and CI builds and smoke-tests the file with [`.github/workflows/windows-exe.yml`](.github/workflows/windows-exe.yml).

## Features

- **100% offline** — no network calls, no runtime downloads, embedded stopwords and a bundled Snowball stemmer in [`preprocessing.py`](src/preprocessing.py).
- **Two retrieval families** — TF-IDF cosine and Okapi BM25/BM25F in [`rankers.py`](src/rankers.py).
- **Three setups** — baseline, synonym expansion via [`expander.py`](src/expander.py), and expansion plus field weighting.
- **Field-aware index** — title, keywords, genres and overview with per-field term frequencies and L2 norms, built by [`indexer.py`](src/indexer.py).
- **CustomTkinter 6.0 GUI** — dark-mode layout, preprocessing strip, selectors, ranked cards and selectable titles in [`app.py`](src/app.py).
- **Egyptian and International catalog** — 1,999 titles in [`data/catalog.json`](data/catalog.json).
- **Benchmark harness** — a 25-query qrels suite and six-configuration evaluation in [`docs/evaluation_results.md`](docs/evaluation_results.md).

## Quick Start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.indexer
.venv/bin/python -m src.app
.venv/bin/python -m pytest -q
```

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of the `bin` paths. Runtime pins are in [`requirements.txt`](requirements.txt); tests live in [`tests/`](tests).

## Desktop GUI

The GUI in [`app.py`](src/app.py) has one plot field, three selectors (model, setup, region), a live preprocessing strip, and a scrollable ranked list.

- `Model`: BM25 or TF-IDF Cosine.
- `Setup 1`: baseline with equal field weights and no expansion.
- `Setup 2`: query expansion from [`data/synonyms.json`](data/synonyms.json), synonyms weighted 0.45.
- `Setup 3`: expansion plus field multipliers (title 2.5, keywords 2.0, genres 1.5, overview 1.0) and BM25F/weighted cosine.
- `Region`: All, International or Egyptian.

Type a plot and press **Enter**, or use the **Search** button. `/` focuses the field and **Escape** clears the current query. The strip shows tokens, stems and expanded terms; result cards show matched terms and per-field hit counts. Movie titles are read-only selectable text, so a title can be highlighted and copied. The packaged app can run the headless check in [`selfcheck.py`](src/selfcheck.py).

## Retrieval

- Indexed fields: `title`, `keywords`, `genres`, `overview`, built in [`indexer.py`](src/indexer.py).
- BM25 uses `k1 = 1.5`, `b = 0.75`; BM25F aggregates weighted, length-normalized field frequencies before saturation in [`rankers.py`](src/rankers.py).
- TF-IDF uses sublinear TF `1 + log(tf)` and IDF `log(N/df)`, normalized by precomputed document L2 norms.
- Query expansion uses the cinema thesaurus in [`data/synonyms.json`](data/synonyms.json) through [`expander.py`](src/expander.py): originals weight 1.0, up to three synonyms at 0.45.
- Equal scores break by ascending `doc_id`; displayed scores are rounded to four decimals.
- Field-length averages are computed only over documents where that field has tokens. Baseline BM25 therefore uses `avgdl = 51.86` (sum of per-field averages) versus the corpus mean total length of `40.37`; this is inflated but consistent with Setup 3's per-field normalization.

Python API:

```python
from src.rankers import SearchEngine

engine = SearchEngine()
output = engine.search("chemistry teacher cooks illegal drugs", model="bm25", mode="baseline")
for result in output["results"][:5]:
    print(result["doc_id"], result["title"], result["score"])
```

Each result carries `doc_id`, `score`, `matched_terms`, `field_hits` and the full catalog metadata. `query_trace` exposes the raw text, tokens, filtered terms, stems, expanded terms and query weights.

## Dataset

- 1,999 entries, ids `1–1999`: 1,000 movies / 999 series; 1,450 International / 549 Egyptian in [`data/catalog.json`](data/catalog.json).
- Fields: `id`, `tmdb_id` (provenance only), `title`, `type`, `region`, `year`, `genres`, `keywords`, `overview`.
- 1,118 entries have empty `keywords` (every series and 119 Egyptian movies); 47 have empty `genres`. The [indexer](src/indexer.py) handles empty fields without error.
- All `year` values are integers. Two null years were inferred from overview text, one undated record was removed, and the trailing ids were renumbered to stay sequential.
- [`data/qrels.json`](data/qrels.json) holds 25 benchmark queries: 10 direct, 10 mismatch and 5 Egyptian, each with one primary relevant document.
- [`data/synonyms.json`](data/synonyms.json) is the domain/cultural plot thesaurus used by Setup 2 and 3.

## Evaluation

[`docs/evaluation_results.md`](docs/evaluation_results.md) is the committed benchmark snapshot. It compares all six configurations (2 models × 3 setups) with Precision@10, Recall@10 and Precision@5, per-category breakdowns, improvement candidates, failure cases and per-query metrics. The judgments are in [`data/qrels.json`](data/qrels.json), the harness is [`src/evaluate.py`](src/evaluate.py), and its tests are [`tests/test_evaluate.py`](tests/test_evaluate.py).

| Model | Setup | P@10 | R@10 | P@5 |
| :--- | :--- | ---: | ---: | ---: |
| BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 3: Field Weighting + Expansion | 0.0960 | 0.9600 | 0.1920 |

The deliberately clean, single-relevant queries create a ceiling effect: most configurations are perfect, no Setup 1→3 gains appear, and the only top-five miss is `Q12` (Inception mismatch) under TF-IDF Setup 3. Regenerate the metrics with:

```bash
.venv/bin/python -m src.evaluate
```

## Windows Executable

The committed [`CineSearch.spec`](CineSearch.spec) builds the single-file application. Install the build pins and run:

```bash
pip install -r requirements-build.txt
pyinstaller --noconfirm CineSearch.spec
```

That produces `dist/CineSearch.exe` on Windows (and `dist/CineSearch` on Linux/macOS). The spec adds `index.pkl`, `data/catalog.json` and `data/synonyms.json` at the paths `get_resource_path` resolves from `sys._MEIPASS`; [`packaging/hooks/hook-customtkinter.py`](packaging/hooks/hook-customtkinter.py) collects CustomTkinter's theme, font and icon assets.

Check a build without opening the window:

```bash
dist/CineSearch.exe --self-check --self-check-out selfcheck.json
python packaging/verify_bundle.py selfcheck.json
```

The self-check lives in [`src/selfcheck.py`](src/selfcheck.py), the verifier in [`packaging/verify_bundle.py`](packaging/verify_bundle.py), and CI in [`.github/workflows/windows-exe.yml`](.github/workflows/windows-exe.yml). A Linux build validates the spec, bundled data and search engine but cannot open the Windows window.

## Repository Map

| Area | Key files | Purpose |
| :--- | :--- | :--- |
| Application | [`src/app.py`](src/app.py), [`src/selfcheck.py`](src/selfcheck.py) | Desktop GUI and headless bundle check |
| Retrieval | [`src/preprocessing.py`](src/preprocessing.py), [`src/indexer.py`](src/indexer.py), [`src/expander.py`](src/expander.py), [`src/rankers.py`](src/rankers.py), [`src/evaluate.py`](src/evaluate.py) | NLP pipeline, index, expansion, scoring and evaluation |
| Data | [`data/catalog.json`](data/catalog.json), [`data/synonyms.json`](data/synonyms.json), [`data/qrels.json`](data/qrels.json), [`index.pkl`](index.pkl) | Catalog, thesaurus, judgments and prebuilt index |
| Tests | [`tests/`](tests) | Unit, GUI, evaluation and packaging tests |
| Docs | [`docs/evaluation_results.md`](docs/evaluation_results.md), [`docs/PLAN.md`](docs/PLAN.md) | Evaluation snapshot and project plan; final report workspace |
| Packaging | [`CineSearch.spec`](CineSearch.spec), [`packaging/hooks/hook-customtkinter.py`](packaging/hooks/hook-customtkinter.py), [`packaging/verify_bundle.py`](packaging/verify_bundle.py), [`.github/workflows/windows-exe.yml`](.github/workflows/windows-exe.yml) | Single-file build, CTk assets and bundle verification |
| Project rules | [`AGENTS.md`](AGENTS.md), [`requirements.txt`](requirements.txt), [`requirements-build.txt`](requirements-build.txt), [`pytest.ini`](pytest.ini) | Architecture contracts, pins and test configuration |

`docs/` is reserved for the final technical report and the evaluation evidence.

## Limitations & Future Work

- 1,118 entries in [`data/catalog.json`](data/catalog.json) have no keywords and 47 have no genres, so the Setup 3 field multipliers cannot help those documents.
- The thesaurus in [`data/synonyms.json`](data/synonyms.json) is static and English-focused; Arabic-script queries and dense semantic embeddings are out of scope.
- The benchmark in [`data/qrels.json`](data/qrels.json) uses 25 hand-authored queries with one relevant document each; metrics are directional rather than statistically robust.
- Baseline BM25's field-average `avgdl` is inflated relative to the corpus mean; this is documented above and consistent with BM25F's per-field normalization.

## Contributors

<p align="center">
  <a href="https://github.com/bodysale5678az-svg">
    <img src="https://github.com/bodysale5678az-svg.png?size=100" width="80" alt="bodysale5678az-svg"><br>
    <sub><b>bodysale5678az-svg</b></sub>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/HA2077">
    <img src="https://github.com/HA2077.png?size=100" width="80" alt="HA2077"><br>
    <sub><b>HA2077</b></sub>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/Sabeha1337">
    <img src="https://github.com/Sabeha1337.png?size=100" width="80" alt="Sabeha1337"><br>
    <sub><b>Sabeha1337</b></sub>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/karimkokokapo12344321-sudo">
    <img src="https://github.com/karimkokokapo12344321-sudo.png?size=100" width="80" alt="karimkokokapo12344321-sudo"><br>
    <sub><b>karimkokokapo12344321-sudo</b></sub>
  </a>
</p>

<p align="center"><a href="https://github.com/HA2077/CineSearch/graphs/contributors">See the full contributor graph on GitHub</a></p>

## License

CineSearch is released under the **GNU General Public License v3.0**. See [`LICENSE`](LICENSE) for the full text.
