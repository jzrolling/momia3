"""Omnipose weight resolution and automatic downloading.

The repository never bundles Omnipose checkpoints. Resolution order:

1. explicit ``path`` passed by the caller;
2. ``MOMIA3_OMNIPOSE_WEIGHTS`` environment variable;
3. ``~/.momia3/models/<model>``;
4. ``~/.cellpose/models/<model>`` (shared Omnipose/Cellpose download cache);
5. ``~/.omnipose/models/<model>``.

When ``auto_download=True`` (or ``MOMIA3_OMNIPOSE_AUTO_DOWNLOAD=1``) and no
local file is found, :func:`download_omnipose_weights` fetches the checkpoint
atomically from the official mirrors (or a custom mirror set via
``MOMIA3_OMNIPOSE_BASE_URL``) into ``~/.cellpose/models/``.
"""

from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "bact_phase_omnitorch_0"
ENV_VAR = "MOMIA3_OMNIPOSE_WEIGHTS"
BASE_URL_ENV = "MOMIA3_OMNIPOSE_BASE_URL"
AUTO_DOWNLOAD_ENV = "MOMIA3_OMNIPOSE_AUTO_DOWNLOAD"

# Friendly aliases -> canonical Omnipose checkpoint filenames
OMNIPOSE_MODEL_ALIASES: dict[str, str] = {
    "bact_phase_omni": "bact_phase_omnitorch_0",
    "bact_phase": "bact_phase_omnitorch_0",
    "bact_fluor_omni": "bact_fluor_omnitorch_0",
    "bact_fluor": "bact_fluor_omnitorch_0",
    "cyto2_omni": "cyto2_omnitorch_0",
    "worm_omni": "worm_omnitorch_0",
    "plant_omni": "plant_omnitorch_0",
}

OMNIPOSE_MODEL_CATALOG: dict[str, str] = {
    "bact_phase_omnitorch_0": "Bacterial phase-contrast (default Omnipose model, ~25 MB)",
    "bact_fluor_omnitorch_0": "Bacterial fluorescence microscopy (~25 MB)",
    "cyto2_omnitorch_0": "General eukaryotic cytoplasm (cyto2_omni, ~25 MB)",
    "worm_omnitorch_0": "C. elegans / elongated worms (worm_omni, ~25 MB)",
    "plant_omnitorch_0": "Plant cell microscopy (plant_omni, ~25 MB)",
}

_DEFAULT_MIRROR_BASES: tuple[str, ...] = (
    "https://www.cellpose.org/models",
    "https://raw.githubusercontent.com/kevinjohncutler/omnipose-models/main",
)

# Minimum valid checkpoint size (1 MB) to reject HTML 404/error pages
_MIN_VALID_BYTES = 1_000_000

ProgressCallback = Callable[[int, int | None], None]

__all__ = [
    "AUTO_DOWNLOAD_ENV",
    "BASE_URL_ENV",
    "DEFAULT_MODEL",
    "ENV_VAR",
    "OMNIPOSE_MODEL_ALIASES",
    "OMNIPOSE_MODEL_CATALOG",
    "canonical_model_name",
    "default_weights_dir",
    "download_omnipose_weights",
    "list_omnipose_models",
    "resolve_omnipose_weights",
]


def canonical_model_name(model: str) -> str:
    """Resolve friendly aliases (e.g. ``bact_phase_omni``) to canonical filenames."""
    name = (model or DEFAULT_MODEL).strip()
    return OMNIPOSE_MODEL_ALIASES.get(name, name)


def default_weights_dir() -> Path:
    """Default local cache directory (shared with Cellpose/Omnipose)."""
    return Path.home() / ".cellpose" / "models"


def _candidate_paths(model_name: str) -> list[Path]:
    cands: list[Path] = []
    env_path = os.environ.get(ENV_VAR)
    if env_path:
        p = Path(env_path).expanduser()
        cands.append(p / model_name if p.is_dir() else p)
    cands.extend(
        [
            Path.home() / ".momia3" / "models" / model_name,
            Path.home() / ".cellpose" / "models" / model_name,
            Path.home() / ".omnipose" / "models" / model_name,
        ]
    )
    return cands


def _candidate_urls(model_name: str, custom_urls: Sequence[str] | None = None) -> list[str]:
    if custom_urls:
        return [u.strip() for u in custom_urls if u and u.strip()]
    urls: list[str] = []
    env_base = os.environ.get(BASE_URL_ENV, "").strip().rstrip("/")
    if env_base:
        urls.append(f"{env_base}/{model_name}")
    for base in _DEFAULT_MIRROR_BASES:
        urls.append(f"{base.rstrip('/')}/{model_name}")
    return urls


def list_omnipose_models() -> list[dict[str, str | bool | None]]:
    """Return catalog of known Omnipose models and whether each is cached locally."""
    rows: list[dict[str, str | bool | None]] = []
    for name, desc in OMNIPOSE_MODEL_CATALOG.items():
        found: str | None = None
        for cand in _candidate_paths(name):
            if cand.is_file():
                found = str(cand)
                break
        rows.append(
            {
                "model": name,
                "description": desc,
                "installed": found is not None,
                "path": found,
            }
        )
    return rows


def download_omnipose_weights(
    model: str = DEFAULT_MODEL,
    *,
    dest_dir: str | Path | None = None,
    urls: Sequence[str] | None = None,
    force: bool = False,
    timeout_s: float = 120.0,
    min_bytes: int = _MIN_VALID_BYTES,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Download an Omnipose checkpoint atomically into ``dest_dir``.

    Parameters
    ----------
    model : str
        Canonical model filename or alias (e.g. ``"bact_phase_omnitorch_0"`` or
        ``"bact_phase_omni"``).
    dest_dir : path-like, optional
        Target directory (defaults to ``~/.cellpose/models``).
    urls : sequence of str, optional
        Explicit mirror URLs to try in order.
    force : bool
        Re-download even if the destination file already exists.
    timeout_s : float
        Socket timeout per mirror attempt.
    min_bytes : int
        Minimum byte size required to accept a downloaded file (guards against
        HTML error pages).
    progress_cb : callable, optional
        Called periodically as ``progress_cb(bytes_downloaded, total_bytes_or_None)``.
    """
    canon = canonical_model_name(model)
    target_dir = Path(dest_dir).expanduser() if dest_dir is not None else default_weights_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / canon

    if dest.is_file() and not force and dest.stat().st_size >= min_bytes:
        return dest

    mirror_urls = _candidate_urls(canon, urls)
    part = dest.with_name(dest.name + ".part")
    errors: list[str] = []

    for url in mirror_urls:
        try:
            logger.info("Downloading Omnipose weights %s from %s", canon, url)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "momia3-omnipose-downloader/0.1"},
            )
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if (total_hdr and total_hdr.isdigit()) else None
                downloaded = 0
                with part.open("wb") as fh:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded, total_bytes)

            if downloaded < int(min_bytes):
                part.unlink(missing_ok=True)
                errors.append(
                    f"{url}: downloaded only {downloaded} bytes (< {min_bytes} min_bytes)"
                )
                continue

            os.replace(part, dest)
            logger.info("Saved Omnipose weights to %s (%d bytes)", dest, downloaded)
            return dest
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
            part.unlink(missing_ok=True)
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        f"Failed to download Omnipose weights {canon!r} from all mirrors:\n  - "
        + "\n  - ".join(errors)
        + f"\nYou can set {BASE_URL_ENV}=<mirror_base_url> or pass --url manually."
    )


def resolve_omnipose_weights(
    path: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    *,
    auto_download: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> str:
    """Return a local Omnipose checkpoint path, optionally downloading if missing."""
    if path is not None:
        candidate = Path(path).expanduser()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Omnipose weights not found: {candidate}")

    canon = canonical_model_name(model)
    for candidate in _candidate_paths(canon):
        if candidate.is_file():
            return str(candidate)

    env_auto = os.environ.get(AUTO_DOWNLOAD_ENV, "").strip().lower() in ("1", "true", "yes")
    if auto_download or env_auto:
        downloaded = download_omnipose_weights(canon, progress_cb=progress_cb)
        return str(downloaded)

    raise FileNotFoundError(
        f"Omnipose weights {canon!r} not found. Run "
        f"`momia3 models download {canon}`, pass auto_download=True, "
        f"or set {ENV_VAR}=/path/to/{canon}."
    )
