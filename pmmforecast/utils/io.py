"""Filesystem helpers."""

from __future__ import annotations

import shutil
from pathlib import Path


def set_dir(repo: str | Path, sub: str, destroy: bool = False) -> str:
    """Return ``repo / sub`` as a string, creating the directory if needed.

    When ``destroy`` is True the directory is removed first.
    """
    directory = Path(repo) / sub
    if destroy and directory.exists():
        shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory)
