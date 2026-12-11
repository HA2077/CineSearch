# AGENTS.md

This file defines repository rules, architecture contracts, schemas, and commands for AI coding agents and developers working on **CineSearch**.

## 1. Project Overview & Milestones
- **Goal:** Offline desktop Information Retrieval (IR) search engine over ~2,000 Hollywood and Egyptian movies/series using plain-English plot descriptions.
- **Task Reference:** See `PLAN.md` for architecture overview

## 2. Repository Structure
```text
CineSearch/
├── data/
│   ├── raw/                     # Raw Kaggle CSV dumps (IGNORED via .gitignore)
│   ├── catalog.json             # Cleaned ~2,000-entry Hollywood + Egyptian dataset
│   ├── synonyms.json            # Domain & cultural plot-synonym thesaurus
│   └── qrels.json               # 25–30 test queries + ground-truth relevant doc_ids
├── notebooks/
│   └── build_catalog.ipynb      # Offline data curation & normalization pipeline
├── src/
│   ├── preprocessing.py         # Tokenization, static stopwords, Snowball stemming
│   ├── indexer.py               # Field-aware inverted index builder -> index.pkl
│   ├── expander.py              # Query synonym expansion with decay weights
│   ├── rankers.py               # TF-IDF Cosine & BM25 / BM25F scoring engines
│   ├── evaluate.py              # Precision@10, Recall@10, P@5 benchmark runner
│   └── app.py                   # CustomTkinter desktop GUI
├── index.pkl                    # Pre-built serialized inverted index
├── requirements.txt             # Pinned Python dependencies
├── CineSearch.spec              # PyInstaller build spec
├── .gitignore                   # Excludes data/raw/, build/, dist/, __pycache__/
├── PLAN.md                      # Concise project architecture & milestones
└── AGENTS.md                    # This file
```

## 3. Non-Negotiable Engineering Rules
1. **100% Offline Execution:** Never make network requests or call `nltk.download()` at runtime. Use `snowballstemmer` and an embedded Python `frozenset` for English stopwords.
2. **PyInstaller Path Resolution:** Every runtime file load (`index.pkl`, `data/catalog.json`, `data/synonyms.json`) **must** resolve via:
   ```python
   def get_resource_path(relative_path: str) -> str:
       base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
       return os.path.join(base_path, relative_path)
   ```
3. **Deterministic Tie-Breaking:** Always break equal relevance scores by ascending `doc_id`.
4. **Never Commit Raw Data:** Keep raw Kaggle CSV files strictly inside `data/raw/` (ignored by `.gitignore`).

## 4. Data Contracts

### `data/catalog.json`
```json
[
  {
    "id": 1,
    "title": "Breaking Bad",
    "type": "Series",
    "region": "International",
    "year": 2008,
    "genres": ["Crime", "Drama", "Thriller"],
    "keywords": ["chemistry teacher", "drug lord", "cartel", "cancer", "methamphetamine"],
    "overview": "A chemistry teacher diagnosed with inoperable lung cancer turns to manufacturing and selling methamphetamine with a former student..."
  }
]
```
- `type`: `"Movie"` or `"Series"`
- `region`: `"International"` or `"Egyptian"`
- `keywords` and `genres` may be empty lists (all series and 119 Egyptian movies have no keywords); indexers must handle empty fields without error.

### `data/synonyms.json`
```json
{
  "meth": ["methamphetamine", "drug", "cartel"],
  "driver": ["getaway", "chase", "car"],
  "criminal": ["heist", "robbery", "thief"]
}
```
- Original query stems receive weight `1.0`; expanded synonyms receive decayed weight `0.45` (capped at 3 synonyms per term).
- Keep every expansion discriminating: a synonym that appears in more than a fifth of the catalog cannot separate films, so it does not belong in the thesaurus (`tests/test_expander.py` enforces the ceiling).

### `data/qrels.json`
```json
[
  {
    "query_id": "Q01",
    "category": "mismatch",
    "query": "high school science teacher cooks illegal drugs to pay medical bills",
    "relevant_doc_ids": [1]
  }
]
```

## 5. Retrieval & Scoring Specifications
- **Indexed Fields & Setup 3 Multipliers:** `title` (`2.5`), `keywords` (`2.0`), `genres` (`1.5`), `overview` (`1.0`). Setup 1 & 2 use `1.0` across all fields.
- **TF-IDF + Cosine Similarity:** Sublinear TF ($1 + \log(\text{tf})$) $\times$ IDF ($\log(N / \text{df})$), normalized by precomputed document L2 norms.
- **Okapi BM25 / BM25F:** Parameters $k_1 = 1.5$, $b = 0.75$. In BM25F (Setup 3), aggregate field-weighted, length-normalized term frequencies *before* applying non-linear $k_1$ saturation.
- **Field Length Averages:** Compute `avg_field_lengths` per field over documents where that field has tokens, floored at `1.0`; averaging in empty-field documents penalizes keyword-rich documents.

## 6. Standard Commands
```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Rebuild the field-aware inverted index (index.pkl) from data/catalog.json
python -m src.indexer

# 3. Launch the CustomTkinter desktop GUI
python -m src.app

# 4. Run evaluation across Setups 1–3 for TF-IDF Cosine and BM25/BM25F
python -m src.evaluate

# 5. Run the test suite from the pinned virtualenv
.venv/bin/python -m pytest -q

# 6. Build standalone single-file Windows executable
pyinstaller --noconfirm --onefile --windowed --name CineSearch \
  --collect-all customtkinter \
  --add-data "index.pkl;." \
  --add-data "data/catalog.json;data" \
  --add-data "data/synonyms.json;data" \
  src/app.py
```

CustomTkinter 6.0 with PyInstaller 6.22+ bundles CTk theme and font files through its hook; `--collect-all customtkinter` stays as a fallback. Runtime resources must load through `get_resource_path` so `--onefile` finds them under `sys._MEIPASS`; build on Windows for a Windows `.exe`.
