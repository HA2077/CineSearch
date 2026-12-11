"""Ship CustomTkinter's theme, font and icon assets with the frozen build.

The hooks-contrib helper that collects package data imports the package to find
its directory, and the package imports ``tkinter`` as soon as it is imported,
so that helper only works on a machine with Tk bindings installed. Walking the
installed directory finds the same files without importing anything, which
keeps the build reproducible and lets it run on a headless build machine.
"""

from pathlib import Path

from PyInstaller.utils.hooks import get_module_file_attribute

PACKAGE = "customtkinter"

#: Assets CustomTkinter loads at runtime: themes, bundled fonts and the icon.
ASSET_SUFFIXES = {".json", ".ttf", ".otf", ".ico", ".png"}

package_dir = Path(get_module_file_attribute(PACKAGE)).parent

datas = [
    (str(path), str(path.parent.relative_to(package_dir.parent)))
    for path in sorted(package_dir.rglob("*"))
    if path.is_file() and path.suffix.lower() in ASSET_SUFFIXES
]
