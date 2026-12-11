"""Check the report a packaged CineSearch build writes for ``--self-check``.

Usage:

    python packaging/verify_bundle.py selfcheck.json

Exits 0 when the build resolved every bundled resource and answered the query
in both models and all three setups, and 1 otherwise. CI runs this on the
Windows executable, where the GUI itself can also be opened by hand.
"""

from __future__ import annotations

import json
import sys
from typing import Any

#: Model and setup combinations ``src/selfcheck.py`` runs, for a sanity count.
EXPECTED_QUERIES = 6

EXIT_OK = 0
EXIT_FAILED = 1


def check_report(report: dict[str, Any]) -> list[str]:
    """Return every reason the report does not prove a working build.

    Args:
        report: Parsed JSON written by ``CineSearch --self-check``.

    Returns:
        List of problems; empty when the build passed its own check.
    """
    problems: list[str] = []

    if not report.get("ok"):
        problems.append("the build reported itself as failing")
    problems.extend(f"build reported: {item}" for item in report.get("problems", []))

    resources = report.get("resources", [])
    if len(resources) != 3:
        problems.append(f"expected 3 bundled resources, found {len(resources)}")
    for resource in resources:
        if not resource.get("exists"):
            problems.append(f"{resource.get('relative_path')} did not resolve")
        elif not resource.get("bytes"):
            problems.append(f"{resource.get('relative_path')} is empty")

    index = report.get("index", {})
    if not index.get("documents"):
        problems.append("the index loaded no documents")
    elif index.get("documents") != index.get("indexed_documents"):
        problems.append("index.pkl does not match data/catalog.json")

    if not report.get("thesaurus", {}).get("entries"):
        problems.append("the thesaurus loaded no entries")

    queries = report.get("queries", [])
    if len(queries) != EXPECTED_QUERIES:
        problems.append(f"expected {EXPECTED_QUERIES} queries, found {len(queries)}")
    for query in queries:
        label = f"{query.get('model')}/{query.get('mode')}"
        results = query.get("results", [])
        if len(results) < 3:
            problems.append(f"{label} returned {len(results)} results")
        for result in results:
            if not result.get("title") or result.get("doc_id") is None:
                problems.append(f"{label} returned an incomplete result")

    return problems


def main(argv: list[str] | None = None) -> int:
    """Check the report file named on the command line.

    Args:
        argv: Arguments after the script name; the first is the report path.

    Returns:
        :data:`EXIT_OK` when the report proves a working build.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python packaging/verify_bundle.py selfcheck.json")
        return EXIT_FAILED

    with open(args[0], encoding="utf-8") as handle:
        report = json.load(handle)

    problems = check_report(report)
    if problems:
        for problem in problems:
            print(f"FAILED: {problem}")
        return EXIT_FAILED

    index = report["index"]
    print(
        "bundle verified: "
        f"{index['documents']} documents, {index['terms']} terms, "
        f"{len(report['queries'])} model/setup queries, "
        f"frozen={report.get('frozen')}"
    )
    for query in report["queries"]:
        top = query["results"][0]
        print(f"  {query['model']}/{query['mode']}: {top['title']} ({top['score']})")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
