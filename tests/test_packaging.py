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


SPEC = ROOT / "CineSearch.spec"
WORKFLOW = ROOT / ".github" / "workflows" / "windows-exe.yml"
BUILD_REQUIREMENTS = ROOT / "requirements-build.txt"
RUNTIME_RESOURCES = ("index.pkl", "data/catalog.json", "data/synonyms.json")


def _pins(text: str) -> dict[str, str]:
    """Return ``{package: version}`` for every pinned requirement in ``text``."""
    pins: dict[str, str] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


class SpecFileTests(unittest.TestCase):
    def test_spec_is_source_not_an_ignored_build_artifact(self) -> None:
        """Verify the spec exists and .gitignore cannot swallow it again."""
        self.assertTrue(SPEC.is_file(), "CineSearch.spec is missing")
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("!CineSearch.spec", ignored)

    def test_spec_ships_every_runtime_resource(self) -> None:
        """Verify the bundle carries each file the code opens at runtime."""
        text = SPEC.read_text(encoding="utf-8")
        for resource in RUNTIME_RESOURCES:
            self.assertIn(pathlib.PurePosixPath(resource).name, text, resource)

    def test_spec_builds_one_windowed_file_from_the_gui(self) -> None:
        """Verify a single windowed executable, not a folder of files."""
        text = SPEC.read_text(encoding="utf-8")
        self.assertIn('"app.py"', text)
        self.assertIn("console=False", text)
        self.assertNotIn("COLLECT(", text)

    def test_spec_uses_the_repository_hook_directory(self) -> None:
        """Verify the CTk assets come from the repo hook, not an import."""
        text = SPEC.read_text(encoding="utf-8")
        self.assertIn('"hooks"', text)
        hook = ROOT / "packaging" / "hooks" / "hook-customtkinter.py"
        self.assertTrue(hook.is_file())
        hook_text = hook.read_text(encoding="utf-8")
        self.assertNotIn("collect_data_files(", hook_text)
        self.assertIn('".ttf"', hook_text)

    def test_gui_entry_point_checks_itself_before_importing_tk(self) -> None:
        """Verify --self-check runs before the toolkit import can fail."""
        text = (SRC / "app.py").read_text(encoding="utf-8")
        self.assertLess(text.index('"--self-check"'), text.index("import tkinter"))


class BuildRequirementsTests(unittest.TestCase):
    def test_build_requirements_match_the_runtime_pins(self) -> None:
        """Verify the build pins cannot drift from requirements.txt."""
        runtime = _pins((ROOT / "requirements.txt").read_text(encoding="utf-8"))
        build = _pins(BUILD_REQUIREMENTS.read_text(encoding="utf-8"))
        for package in ("snowballstemmer", "customtkinter", "pyinstaller", "pytest"):
            self.assertIn(package, build, package)
            self.assertEqual(build[package], runtime[package], package)


class WorkflowTests(unittest.TestCase):
    def test_workflow_builds_the_spec_on_windows(self) -> None:
        """Verify CI produces the .exe on a real Windows runner."""
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("runs-on: windows-latest", text)
        self.assertIn("pyinstaller --noconfirm CineSearch.spec", text)
        self.assertIn("requirements-build.txt", text)
        self.assertIn("actions/upload-artifact", text)

    def test_workflow_runs_the_packaged_self_check(self) -> None:
        """Verify the uploaded .exe is exercised, not just built."""
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("--self-check", text)
        self.assertIn("--self-check-out", text)
        self.assertIn("packaging/verify_bundle.py", text)

    def test_workflow_only_reads_the_repository(self) -> None:
        """Verify the build cannot publish, tag or push anything."""
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("contents: read", text)
        self.assertNotIn("contents: write", text)


class DocumentationTests(unittest.TestCase):
    def test_docs_document_the_spec_build_and_the_self_check(self) -> None:
        """Verify the documented build command is the one CI runs."""
        for name in ("README.md", "AGENTS.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("pyinstaller --noconfirm CineSearch.spec", text, name)
            self.assertIn("requirements-build.txt", text, name)
            self.assertIn("--self-check", text, name)
            self.assertIn("packaging/verify_bundle.py", text, name)


if __name__ == "__main__":
    unittest.main()
