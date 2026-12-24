"""CellSift v5 checkpoint weight resolution (no bundled checkpoints).

Resolution priority:

1. explicit ``path`` argument passed by the caller (file or directory);
2. ``MOMIA3_CELLSIFT_WEIGHTS`` environment variable (file or directory);
3. ``~/.momia3/models/cellsift_v5_trained.pth``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_WEIGHTS_FILENAME = "cellsift_v5_trained.pth"
ENV_VAR = "MOMIA3_CELLSIFT_WEIGHTS"
_MIN_VALID_BYTES = 1_000_000  # Reject truncated / empty files (~130 MB expected)

__all__ = [
    "DEFAULT_WEIGHTS_FILENAME",
    "ENV_VAR",
    "default_cellsift_weights_dir",
    "inspect_cellsift_weights",
    "resolve_cellsift_weights",
]


def default_cellsift_weights_dir() -> Path:
    """Default local cache directory for CellSift checkpoints."""
    return Path.home() / ".momia3" / "models"


def _candidate_paths(filename: str = DEFAULT_WEIGHTS_FILENAME) -> list[Path]:
    cands: list[Path] = []
    env_path = os.environ.get(ENV_VAR, "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        cands.append(p / filename if p.is_dir() else p)
    cands.append(default_cellsift_weights_dir() / filename)
    return cands


def resolve_cellsift_weights(
    path: str | Path | None = None,
    *,
    filename: str = DEFAULT_WEIGHTS_FILENAME,
) -> str:
    """Resolve a local CellSift v5 checkpoint file path.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Explicit checkpoint file path (or directory containing ``filename``).
    filename : str, default "cellsift_v5_trained.pth"
        Default checkpoint filename used when a directory or cache lookup is resolved.

    Returns
    -------
    str
        Resolved filesystem path to the checkpoint file.

    Raises
    ------
    FileNotFoundError
        If no checkpoint file can be located at the explicit path, via
        ``MOMIA3_CELLSIFT_WEIGHTS``, or in ``~/.momia3/models/``.
    """
    if path is not None and str(path).strip():
        candidate = Path(path).expanduser()
        if candidate.is_dir():
            candidate = candidate / filename
        if candidate.is_file():
            return str(candidate.resolve())
        raise FileNotFoundError(f"CellSift weights not found: {candidate}")

    for candidate in _candidate_paths(filename):
        if candidate.is_file():
            return str(candidate.resolve())

    checked = ", ".join(str(c) for c in _candidate_paths(filename))
    raise FileNotFoundError(
        f"CellSift weights {filename!r} not found (checked: {checked}). "
        f"Pass weights_path=..., set {ENV_VAR}=/path/to/{filename}, "
        f"or place the checkpoint at {default_cellsift_weights_dir() / filename}."
    )


def inspect_cellsift_weights(
    path: str | Path | None = None,
    *,
    filename: str = DEFAULT_WEIGHTS_FILENAME,
) -> dict[str, Any]:
    """Return non-loading availability status for CellSift v5 weights."""
    try:
        resolved = Path(resolve_cellsift_weights(path, filename=filename))
        size = int(resolved.stat().st_size)
        return {
            "installed": True,
            "path": str(resolved),
            "size_bytes": size,
            "valid_size": size >= _MIN_VALID_BYTES,
        }
    except FileNotFoundError as exc:
        return {
            "installed": False,
            "path": None,
            "size_bytes": 0,
            "valid_size": False,
            "message": str(exc),
        }
