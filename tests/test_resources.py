"""Tests for bundled resource path resolution."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src import resources


class ResourcePathTests(unittest.TestCase):
    def test_meipass_bundle_path(self) -> None:
        """Verify a frozen app reads resources from the unpack directory."""
        with patch.object(
            resources.sys, "_MEIPASS", "/tmp/bundle", create=True
        ), patch.object(resources.os.path, "abspath", return_value="/dev/work"):
            self.assertEqual(
                resources.get_resource_path("index.pkl"),
                os.path.join("/tmp/bundle", "index.pkl"),
            )

    def test_source_fallback_uses_working_directory(self) -> None:
        """Verify source runs resolve against the current directory."""
        with patch.object(resources, "sys", SimpleNamespace()), patch.object(
            resources.os.path, "abspath", return_value="/dev/work"
        ):
            self.assertEqual(
                resources.get_resource_path("data/catalog.json"),
                os.path.join("/dev/work", "data/catalog.json"),
            )


if __name__ == "__main__":
    unittest.main()
