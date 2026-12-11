"""Static guards for the one-file packaging contract."""

from __future__ import annotations

import ast
import inspect
import pathlib
import re
import unittest

from src import resources

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


class PackagingTests(unittest.TestCase):
    def test_runtime_modules_import_resource_helper(self) -> None:
        """Verify every file-reading module can resolve bundled paths."""
        for name in ("expander.py", "indexer.py", "rankers.py"):
            tree = ast.parse((SRC / name).read_text(encoding="utf-8"))
            imports = {
                node.module
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
            }
            self.assertIn("src.resources", imports, name)

    def test_no_literal_paths_in_open_calls(self) -> None:
        """Verify no source module opens a hardcoded relative path."""
        for path in SRC.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "open"
                ):
                    first = node.args[0] if node.args else None
                    self.assertFalse(
                        isinstance(first, ast.Constant)
                        and isinstance(first.value, str),
                        f"{path.name}:{node.lineno}",
                    )

    def test_resource_helper_uses_meipass(self) -> None:
        """Verify the helper honours PyInstaller's unpack directory."""
        self.assertIn("_MEIPASS", inspect.getsource(resources.get_resource_path))

    def test_requirements_pin_hook_capable_versions(self) -> None:
        """Verify CTk 6 and a PyInstaller version with the CTk hook."""
        text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertRegex(text, r"customtkinter==6\.")
        match = re.search(r"pyinstaller==(\d+)\.(\d+)", text)
        self.assertIsNotNone(match)
        self.assertGreaterEqual((int(match[1]), int(match[2])), (6, 22))


if __name__ == "__main__":
    unittest.main()
