"""Headless self-check for a packaged CineSearch build.

The window is the only entry point a user touches, so a broken bundle shows up
as a traceback the moment it starts. This module proves the same things without
a display: that ``index.pkl``, ``data/catalog.json`` and ``data/synonyms.json``
resolve through :func:`src.resources.get_resource_path`, and that the ranking
engine answers a query in every model and setup.

A frozen build runs it with ``CineSearch --self-check``. Add
``--self-check-out report.json`` to write the report to a file as well, because
a windowed build has no console to print to.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from src.expander import SYNONYMS_PATH, load_thesaurus
from src.indexer import FIELDS
from src.rankers import MODELS, MODES, SearchEngine
from src.resources import get_resource_path

#: Files the packaged build has to ship, spelled as the code looks them up.
RESOURCES = ("index.pkl", "data/catalog.json", SYNONYMS_PATH)

#: One query exercises the whole pipeline: preprocessing, expansion, ranking.
SMOKE_QUERY = "chemistry teacher cooks illegal drugs to pay medical bills"

#: Results requested per query; enough to show the list is not empty or a stub.
TOP_K = 3

EXIT_OK = 0
EXIT_FAILED = 1


def _describe_resource(relative_path: str) -> dict[str, Any]:
    """Report where a bundled resource resolved and whether it is there.

    Args:
        relative_path: Path as passed to :func:`get_resource_path`.

    Returns:
        Mapping with the relative path, the resolved path, whether it exists
        and its size in bytes.
    """
    resolved = get_resource_path(relative_path)
    exists = os.path.isfile(resolved)
    return {
        "relative_path": relative_path,
        "resolved_path": resolved,
        "exists": exists,
        "bytes": os.path.getsize(resolved) if exists else 0,
    }


def _describe_results(output: dict[str, Any]) -> list[dict[str, Any]]:
    """Reduce a search result list to the fields a build log needs.

    Args:
        output: Value returned by :meth:`src.rankers.SearchEngine.search`.

    Returns:
        One mapping per result with ``doc_id``, ``title`` and ``score``.
    """
    return [
        {
            "doc_id": result["doc_id"],
            "title": result.get("title", ""),
            "score": result["score"],
        }
        for result in output["results"]
    ]


def run_self_check() -> dict[str, Any]:
    """Load the bundled resources and answer the smoke query in every setup.

    Args:
        None.

    Returns:
        Report mapping. ``ok`` is true only when every resource resolved, the
        index matches the catalog, the thesaurus loaded and all six model and
        setup combinations returned results.
    """
    report: dict[str, Any] = {
        "ok": False,
        "frozen": bool(getattr(sys, "frozen", False)),
        "meipass": getattr(sys, "_MEIPASS", None),
        "cwd": os.getcwd(),
        "python": sys.version.split()[0],
        "resources": [_describe_resource(path) for path in RESOURCES],
        "index": {},
        "thesaurus": {},
        "queries": [],
        "problems": [],
    }
    problems: list[str] = report["problems"]

    missing = [item["relative_path"] for item in report["resources"] if not item["exists"]]
    if missing:
        problems.append(f"missing resources: {', '.join(missing)}")
        return report

    engine = SearchEngine()
    report["index"] = {
        "documents": len(engine.documents),
        "indexed_documents": engine.index["num_docs"],
        "terms": len(engine.index["postings"]),
        "fields": list(FIELDS),
    }
    if report["index"]["documents"] != report["index"]["indexed_documents"]:
        problems.append(
            "index.pkl does not match data/catalog.json: "
            f"{report['index']['indexed_documents']} indexed, "
            f"{report['index']['documents']} in the catalog"
        )
    if report["index"]["documents"] == 0:
        problems.append("the catalog is empty")

    report["thesaurus"] = {"entries": len(load_thesaurus())}
    if report["thesaurus"]["entries"] == 0:
        problems.append("data/synonyms.json loaded no usable entries")

    for model in MODELS:
        for mode in MODES:
            started = time.perf_counter()
            output = engine.search(SMOKE_QUERY, model=model, mode=mode, top_k=TOP_K)
            elapsed_ms = (time.perf_counter() - started) * 1000
            results = _describe_results(output)
            report["queries"].append(
                {
                    "query": SMOKE_QUERY,
                    "model": model,
                    "mode": mode,
                    "milliseconds": round(elapsed_ms, 2),
                    "results": results,
                }
            )
            if len(results) < TOP_K:
                problems.append(
                    f"{model}/{mode} returned {len(results)} results, expected {TOP_K}"
                )

    report["ok"] = not problems
    return report


def _emit(text: str) -> None:
    """Print when the build has a stdout, and stay quiet when it has none.

    Args:
        text: Line to print.

    Returns:
        None.
    """
    stream = sys.stdout
    if stream is None:
        return
    try:
        print(text, file=stream)
    except (OSError, ValueError):
        pass


def main(argv: list[str] | None = None) -> int:
    """Run the self-check, write the report and return a process exit code.

    Args:
        argv: Command-line arguments after the script name. ``--self-check-out``
            takes the path of the JSON report to write.

    Returns:
        :data:`EXIT_OK` when the check passed, :data:`EXIT_FAILED` otherwise.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    out_path = None
    if "--self-check-out" in args:
        position = args.index("--self-check-out")
        if position + 1 < len(args):
            out_path = args[position + 1]

    report = run_self_check()
    payload = json.dumps(report, indent=2)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        _emit(f"self-check report written to {out_path}")
    _emit(payload)

    if report["ok"]:
        _emit(
            "self-check passed: "
            f"{report['index']['documents']} documents, "
            f"{len(report['queries'])} model/setup queries"
        )
        return EXIT_OK
    for problem in report["problems"]:
        _emit(f"self-check failed: {problem}")
    return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
