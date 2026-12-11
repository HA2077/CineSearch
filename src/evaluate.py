"""Benchmark the six CineSearch retrieval configurations against the qrels."""

from __future__ import annotations

import csv
import json
from typing import Any

from src.rankers import MODELS, MODES, SearchEngine
from src.resources import get_resource_path

K = 10
P5_K = 5
CATEGORIES = ("direct", "mismatch", "egyptian")
MODEL_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF"}
SETUP_LABELS = {
    "baseline": "Setup 1: Baseline",
    "expansion": "Setup 2: Synonym Expansion",
    "weighted_expansion": "Setup 3: Field Weighting + Expansion",
}


def load_qrels(path: str | None = None) -> list[dict[str, Any]]:
    """Load the benchmark judgments from disk.

    Args:
        path: Optional override; ``data/qrels.json`` is used otherwise.

    Returns:
        List of query judgment dictionaries.
    """
    resolved = path if path is not None else get_resource_path("data/qrels.json")
    with open(resolved, encoding="utf-8") as handle:
        return json.load(handle)


def validate_qrels(
    qrels: list[dict[str, Any]], documents: dict[int, dict[str, Any]]
) -> None:
    """Reject malformed or out-of-range ground truth.

    Args:
        qrels: Query judgments to validate.
        documents: Catalog keyed by document id.

    Returns:
        None.

    Raises:
        ValueError: If a judgment breaks the qrels contract.
    """
    if not 25 <= len(qrels) <= 30:
        raise ValueError(f"qrels must hold 25-30 queries, got {len(qrels)}")
    seen: set[str] = set()
    for entry in qrels:
        query_id = entry.get("query_id")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError("every query needs a non-empty query_id")
        if query_id in seen:
            raise ValueError(f"duplicate query_id: {query_id}")
        seen.add(query_id)
        if entry.get("category") not in CATEGORIES:
            raise ValueError(f"{query_id}: unknown category {entry.get('category')!r}")
        if not isinstance(entry.get("query"), str) or not entry["query"].strip():
            raise ValueError(f"{query_id}: query text is empty")
        ids = entry.get("relevant_doc_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{query_id}: needs at least one relevant doc id")
        for doc_id in ids:
            if doc_id not in documents:
                raise ValueError(f"{query_id}: doc id {doc_id} is not in the catalog")


def _hits(retrieved: list[int], relevant: set[int], k: int) -> int:
    """Count relevant documents inside the first ``k`` retrieved ids.

    Args:
        retrieved: Ranked document ids.
        relevant: Ground-truth ids.
        k: Cutoff.

    Returns:
        Number of relevant documents in the cutoff.
    """
    return len(set(retrieved[:k]) & relevant)


def precision_at_10(retrieved: list[int], relevant: set[int]) -> float:
    """Return Precision@10 with the issue's fixed denominator of ten.

    Args:
        retrieved: Ranked document ids.
        relevant: Ground-truth ids.

    Returns:
        Relevant hits in the top ten divided by ten.
    """
    return _hits(retrieved, relevant, K) / K


def recall_at_10(retrieved: list[int], relevant: set[int]) -> float:
    """Return Recall@10, guarding against an empty relevance set.

    Args:
        retrieved: Ranked document ids.
        relevant: Ground-truth ids.

    Returns:
        Relevant hits in the top ten divided by the number of relevant docs.
    """
    return _hits(retrieved, relevant, K) / len(relevant) if relevant else 0.0


def p_at_5(retrieved: list[int], relevant: set[int]) -> float:
    """Return Precision@5 with a fixed denominator of five.

    Args:
        retrieved: Ranked document ids.
        relevant: Ground-truth ids.

    Returns:
        Relevant hits in the top five divided by five.
    """
    return _hits(retrieved, relevant, P5_K) / P5_K


def evaluate(engine: SearchEngine, qrels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run every model/setup combination over every benchmark query.

    Args:
        engine: Loaded search engine.
        qrels: Query judgments.

    Returns:
        One row per configuration and query with metrics and retrieved ids.
    """
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for mode in MODES:
            for entry in qrels:
                output = engine.search(
                    entry["query"], model=model, mode=mode, top_k=K
                )
                retrieved = [result["doc_id"] for result in output["results"]]
                relevant = set(entry["relevant_doc_ids"])
                rows.append(
                    {
                        "query_id": entry["query_id"],
                        "category": entry["category"],
                        "model": model,
                        "setup": mode,
                        "precision_at_10": precision_at_10(retrieved, relevant),
                        "recall_at_10": recall_at_10(retrieved, relevant),
                        "p_at_5": p_at_5(retrieved, relevant),
                        "retrieved": retrieved,
                    }
                )
    return rows


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    """Average one numeric field across rows.

    Args:
        rows: Rows that share a configuration.
        key: Field to average.

    Returns:
        Arithmetic mean, or zero for an empty group.
    """
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate macro-averaged metrics for each configuration.

    Args:
        rows: Per-query evaluation rows.

    Returns:
        Six configuration rows in model/setup order.
    """
    summary: list[dict[str, Any]] = []
    for model in MODELS:
        for mode in MODES:
            group = [
                row
                for row in rows
                if row["model"] == model and row["setup"] == mode
            ]
            summary.append(
                {
                    "model": model,
                    "setup": mode,
                    "precision_at_10": _mean(group, "precision_at_10"),
                    "recall_at_10": _mean(group, "recall_at_10"),
                    "p_at_5": _mean(group, "p_at_5"),
                }
            )
    return summary


def category_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate Precision@10 per query category and configuration.

    Args:
        rows: Per-query evaluation rows.

    Returns:
        Six rows holding the direct, mismatch and Egyptian averages.
    """
    categories: list[dict[str, Any]] = []
    for model in MODELS:
        for mode in MODES:
            group = [
                row
                for row in rows
                if row["model"] == model and row["setup"] == mode
            ]
            categories.append(
                {
                    "model": model,
                    "setup": mode,
                    **{
                        category: _mean(
                            [row for row in group if row["category"] == category],
                            "precision_at_10",
                        )
                        for category in CATEGORIES
                    },
                }
            )
    return categories


def improvement_rows(
    rows: list[dict[str, Any]], limit: int = 5
) -> list[dict[str, Any]]:
    """Find the largest Setup 1 to Setup 3 Precision@10 gains.

    Args:
        rows: Per-query evaluation rows.
        limit: Maximum number of improvements to return.

    Returns:
        Improvements with a positive delta, largest first.
    """
    by_key = {
        (row["model"], row["setup"], row["query_id"]): row for row in rows
    }
    improvements: list[dict[str, Any]] = []
    for model in MODELS:
        for entry in {row["query_id"] for row in rows}:
            baseline = by_key.get((model, "baseline", entry))
            weighted = by_key.get((model, "weighted_expansion", entry))
            if baseline is None or weighted is None:
                continue
            delta = weighted["precision_at_10"] - baseline["precision_at_10"]
            improvements.append(
                {
                    "query_id": entry,
                    "category": baseline["category"],
                    "model": model,
                    "baseline": baseline["precision_at_10"],
                    "weighted": weighted["precision_at_10"],
                    "delta": delta,
                }
            )
    improvements = [row for row in improvements if row["delta"] > 0]
    improvements.sort(key=lambda row: (-row["delta"], row["model"], row["query_id"]))
    return improvements[:limit]


def failure_rows(
    rows: list[dict[str, Any]], limit: int = 10
) -> list[dict[str, Any]]:
    """Find configurations with no relevant document in the top five.

    Args:
        rows: Per-query evaluation rows.
        limit: Maximum number of failure rows to return.

    Returns:
        Failure rows in deterministic model/setup/query order.
    """
    failures = [
        {
            "query_id": row["query_id"],
            "category": row["category"],
            "model": row["model"],
            "setup": row["setup"],
            "top5": row["retrieved"][:P5_K],
        }
        for row in rows
        if row["p_at_5"] == 0.0
    ]
    failures.sort(key=lambda row: (row["model"], row["setup"], row["query_id"]))
    return failures[:limit]


def _number(value: float) -> str:
    """Format a metric to four decimal places for the report files.

    Args:
        value: Metric value.

    Returns:
        Fixed-precision string.
    """
    return f"{value:.4f}"


def write_csv(summary: list[dict[str, Any]], path: str) -> None:
    """Write the macro-averaged comparison table as CSV.

    Args:
        summary: Output of :func:`summary_rows`.
        path: Destination path.

    Returns:
        None.
    """
    fields = ("model", "setup", "precision_at_10", "recall_at_10", "p_at_5")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow(
                {
                    "model": MODEL_LABELS[row["model"]],
                    "setup": SETUP_LABELS[row["setup"]],
                    "precision_at_10": _number(row["precision_at_10"]),
                    "recall_at_10": _number(row["recall_at_10"]),
                    "p_at_5": _number(row["p_at_5"]),
                }
            )


def render_markdown(
    qrels: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    categories: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    document_count: int,
) -> str:
    """Render the full evaluation report as Markdown.

    Args:
        qrels: Query judgments.
        summary: Macro-averaged configuration rows.
        categories: Per-category Precision@10 rows.
        improvements: Setup 1 to Setup 3 gains.
        failures: Configurations with no top-five hit.
        rows: Per-query evaluation rows.
        document_count: Catalog size.

    Returns:
        Markdown report text.
    """
    query_text = {entry["query_id"]: entry["query"] for entry in qrels}
    counts = {
        category: sum(1 for entry in qrels if entry["category"] == category)
        for category in CATEGORIES
    }
    lines = [
        "# CineSearch Evaluation Results",
        "",
        f"- Catalog: {document_count} documents",
        f"- Queries: {len(qrels)} "
        f"({counts['direct']} direct, {counts['mismatch']} mismatch, "
        f"{counts['egyptian']} Egyptian)",
        "- Judgments: one primary relevant document per query",
        "- Cutoffs: Precision@10, Recall@10 and Precision@5",
        "",
        "## Macro-averaged results",
        "",
        "| Model | Setup | P@10 | R@10 | P@5 |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {SETUP_LABELS[row['setup']]} "
            f"| {_number(row['precision_at_10'])} | {_number(row['recall_at_10'])} "
            f"| {_number(row['p_at_5'])} |"
        )

    lines += [
        "",
        "## Per-category Precision@10",
        "",
        "| Model | Setup | Direct | Mismatch | Egyptian |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in categories:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {SETUP_LABELS[row['setup']]} "
            f"| {_number(row['direct'])} | {_number(row['mismatch'])} "
            f"| {_number(row['egyptian'])} |"
        )

    lines += [
        "",
        "## Top improvements (Setup 1 to Setup 3)",
        "",
        "| Query | Category | Model | Baseline P@10 | Setup 3 P@10 | Delta |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    if improvements:
        for row in improvements:
            lines.append(
                f"| {row['query_id']} | {row['category']} | "
                f"{MODEL_LABELS[row['model']]} | {_number(row['baseline'])} "
                f"| {_number(row['weighted'])} | {_number(row['delta'])} |"
            )
    else:
        lines.append("| _none_ | | | | | |")

    lines += [
        "",
        "## Failure cases (no relevant document in the top 5)",
        "",
        "| Query | Category | Model | Setup | Top 5 retrieved |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    if failures:
        for row in failures:
            top5 = ", ".join(str(doc_id) for doc_id in row["top5"])
            lines.append(
                f"| {row['query_id']} | {row['category']} | "
                f"{MODEL_LABELS[row['model']]} | {SETUP_LABELS[row['setup']]} "
                f"| {top5} |"
            )
    else:
        lines.append("| _none_ | | | | |")

    lines += [
        "",
        "## Per-query metrics",
        "",
        "| Query | Text | Category | Model | Setup | P@10 | R@10 | P@5 |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['query_id']} | {query_text[row['query_id']]} "
            f"| {row['category']} | {MODEL_LABELS[row['model']]} "
            f"| {SETUP_LABELS[row['setup']]} | {_number(row['precision_at_10'])} "
            f"| {_number(row['recall_at_10'])} | {_number(row['p_at_5'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_markdown(text: str, path: str) -> None:
    """Write the rendered report to disk.

    Args:
        text: Markdown report.
        path: Destination path.

    Returns:
        None.
    """
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main() -> None:
    """Run all configurations and write the CSV and Markdown reports.

    Args:
        None.

    Returns:
        None.
    """
    qrels = load_qrels()
    engine = SearchEngine()
    validate_qrels(qrels, engine.documents)
    rows = evaluate(engine, qrels)
    summary = summary_rows(rows)
    categories = category_rows(rows)
    improvements = improvement_rows(rows)
    failures = failure_rows(rows)

    write_csv(summary, get_resource_path("evaluation_results.csv"))
    write_markdown(
        render_markdown(
            qrels,
            summary,
            categories,
            improvements,
            failures,
            rows,
            len(engine.documents),
        ),
        get_resource_path("evaluation_results.md"),
    )

    print(f"Evaluated {len(qrels)} queries across {len(summary)} configurations")
    print(f"{'Model':<8} {'Setup':<40} {'P@10':>7} {'R@10':>7} {'P@5':>7}")
    for row in summary:
        print(
            f"{MODEL_LABELS[row['model']]:<8} {SETUP_LABELS[row['setup']]:<40} "
            f"{row['precision_at_10']:>7.4f} {row['recall_at_10']:>7.4f} "
            f"{row['p_at_5']:>7.4f}"
        )


if __name__ == "__main__":
    main()
