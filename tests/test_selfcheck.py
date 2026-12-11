"""Tests for the packaged-build self-check and its report verifier."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest
from typing import Any

from src import selfcheck

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_verifier() -> Any:
    """Import packaging/verify_bundle.py, which is a script rather than a module."""
    path = ROOT / "packaging" / "verify_bundle.py"
    spec = importlib.util.spec_from_file_location("verify_bundle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SelfCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """Run the self-check once; every test reads the same report."""
        cls.report = selfcheck.run_self_check()

    def test_every_bundled_resource_resolves(self) -> None:
        """Verify each runtime file resolves and is not empty."""
        for resource in self.report["resources"]:
            self.assertTrue(resource["exists"], resource["relative_path"])
            self.assertGreater(resource["bytes"], 0, resource["relative_path"])

    def test_report_covers_every_model_and_setup(self) -> None:
        """Verify both models and all three setups are exercised."""
        combinations = {(query["model"], query["mode"]) for query in self.report["queries"]}
        self.assertEqual(len(combinations), 6)

    def test_known_query_still_finds_the_show(self) -> None:
        """Verify the shipped index answers a known query the same way."""
        baseline = next(
            query
            for query in self.report["queries"]
            if query["model"] == "bm25" and query["mode"] == "baseline"
        )
        self.assertEqual(baseline["results"][0]["title"], "Breaking Bad")

    def test_report_passes_the_bundle_verifier(self) -> None:
        """Verify the verifier accepts a healthy report."""
        verifier = _load_verifier()
        self.assertEqual(verifier.check_report(self.report), [])

    def test_verifier_rejects_a_missing_resource(self) -> None:
        """Verify a bundle that lost a data file fails the verifier."""
        verifier = _load_verifier()
        broken = json.loads(json.dumps(self.report))
        broken["resources"][0]["exists"] = False
        self.assertTrue(verifier.check_report(broken))

    def test_verifier_rejects_an_incomplete_query_list(self) -> None:
        """Verify a build that skipped a setup fails the verifier."""
        verifier = _load_verifier()
        broken = json.loads(json.dumps(self.report))
        broken["queries"] = broken["queries"][:1]
        self.assertTrue(verifier.check_report(broken))

    def test_cli_writes_the_report_and_exits_zero(self) -> None:
        """Verify the frozen build's entry point writes its report file."""
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / "selfcheck.json"
            code = selfcheck.main(["--self-check-out", str(out)])
            self.assertEqual(code, 0)
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(written["ok"])


if __name__ == "__main__":
    unittest.main()
