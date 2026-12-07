"""Field-aware inverted index builder for the CineSearch catalog."""

from __future__ import annotations

import json
import math
import pickle
import time
from collections import Counter
from typing import Any

from src.preprocessing import preprocess_text
from src.resources import get_resource_path

FIELDS = ("title", "keywords", "genres", "overview")
WEIGHTED_FIELDS = {"title": 2.5, "keywords": 2.0, "genres": 1.5, "overview": 1.0}
NORM_FLOOR = 1e-12


def build_index(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a field-aware inverted index from catalog documents.

    Args:
        documents: Catalog records with an integer ``id`` and all four fields.

    Returns:
        Dictionary holding postings, document frequencies, both IDF variants,
        field lengths, field averages and precomputed L2 document norms.
    """
    num_docs = len(documents)
    postings: dict[str, dict[int, dict[str, int]]] = {}
    field_lengths: dict[int, dict[str, int]] = {}

    for document in documents:
        doc_id = document["id"]
        texts = {
            "title": document["title"],
            "keywords": " ".join(document["keywords"]),
            "genres": " ".join(document["genres"]),
            "overview": document["overview"],
        }
        lengths: dict[str, int] = {}
        for field in FIELDS:
            counts = Counter(preprocess_text(texts[field]))
            lengths[field] = sum(counts.values())
            for term, tf in counts.items():
                entry = postings.setdefault(term, {}).setdefault(
                    doc_id, dict.fromkeys(FIELDS, 0)
                )
                entry[field] = tf
        field_lengths[doc_id] = lengths

    df = {term: len(doc_map) for term, doc_map in postings.items()}
    idf = {
        term: math.log((num_docs - count + 0.5) / (count + 0.5) + 1)
        for term, count in df.items()
    }
    idf_tfidf = {
        term: math.log(num_docs / count) for term, count in df.items()
    }

    avg_field_lengths: dict[str, float] = {}
    for field in FIELDS:
        lengths = [entry[field] for entry in field_lengths.values() if entry[field]]
        avg_field_lengths[field] = (
            max(sum(lengths) / len(lengths), 1.0) if lengths else 1.0
        )

    equal_norms = dict.fromkeys(field_lengths, 0.0)
    weighted_norms = dict.fromkeys(field_lengths, 0.0)
    for term, doc_map in postings.items():
        cosine_idf = idf_tfidf[term]
        for doc_id, per_field in doc_map.items():
            equal_tf = sum(per_field.values())
            weighted_tf = sum(
                WEIGHTED_FIELDS[field] * per_field[field] for field in FIELDS
            )
            equal_norms[doc_id] += (
                cosine_idf * (1 + math.log(equal_tf))
            ) ** 2
            weighted_norms[doc_id] += (
                cosine_idf * (1 + math.log(weighted_tf))
            ) ** 2
    doc_norms = {
        "equal": {
            doc_id: max(math.sqrt(norm), NORM_FLOOR)
            for doc_id, norm in equal_norms.items()
        },
        "weighted": {
            doc_id: max(math.sqrt(norm), NORM_FLOOR)
            for doc_id, norm in weighted_norms.items()
        },
    }

    return {
        "num_docs": num_docs,
        "postings": postings,
        "df": df,
        "idf": idf,
        "idf_tfidf": idf_tfidf,
        "field_lengths": field_lengths,
        "avg_field_lengths": avg_field_lengths,
        "doc_norms": doc_norms,
    }


def main() -> None:
    """Build the index from the catalog and write it to index.pkl.

    Args:
        None.

    Returns:
        None.
    """
    started = time.perf_counter()
    with open(get_resource_path("data/catalog.json"), encoding="utf-8") as handle:
        documents = json.load(handle)
    index = build_index(documents)
    with open(get_resource_path("index.pkl"), "wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    elapsed = time.perf_counter() - started
    print(
        f"Indexed {index['num_docs']} documents, "
        f"{len(index['postings'])} terms in {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
