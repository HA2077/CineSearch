# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec for the single-file CineSearch executable.

    pyinstaller --noconfirm CineSearch.spec

Writes ``dist/CineSearch.exe`` on Windows and ``dist/CineSearch`` on Linux and
macOS. One file, no console window: the GUI is the whole product, so a console
would only flash behind it. ``--self-check`` therefore reports through a file
when there is no stdout (see ``src/selfcheck.py``).

The three runtime data files are added at the exact relative paths
``src/resources.py`` asks for, so ``get_resource_path`` finds them under
``sys._MEIPASS``. CustomTkinter's theme, font and icon assets are collected by
``packaging/hooks/hook-customtkinter.py``, which walks the installed package
instead of importing it, so the build also runs where Tk bindings are absent.
"""

from pathlib import Path

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "index.pkl"), "."),
    (str(ROOT / "data" / "catalog.json"), "data"),
    (str(ROOT / "data" / "synonyms.json"), "data"),
]

a = Analysis(
    [str(ROOT / "src" / "app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[str(ROOT / "packaging" / "hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pandas", "jupyter", "notebook", "IPython", "matplotlib", "pytest"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="CineSearch",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
