"""Runtime resource paths for source runs and PyInstaller bundles."""

from __future__ import annotations

import os
import sys


def get_resource_path(relative_path: str) -> str:
    """Resolve a resource path inside a bundle or the working directory.

    Args:
        relative_path: Path relative to the bundle root or working directory.

    Returns:
        Path usable for file reads and writes in both environments.
    """
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)
