"""momia3.Project — unified experiment project container.

A :class:`Project` is the single logical handle for a microscopy experiment
(from a handful of images up to thousands of multi-position FOVs across plates
and batches). Raw image files remain untouched and read-only on disk; the
project directory holds lightweight metadata, fitted calibration models,
Zstd-compressed instance labels, partitioned Arrow/Parquet tables, saved
pipelines, and project-local plugins::

    my_experiment.momia3/
    ├── manifest.json            # roots, channels, calibration index, provenance
    ├── calibrations/
    │   ├── basic/               # per-batch flatfield/darkfield (.npz + .json)
    │   ├── picasso/             # per-batch spectral unmixing matrix (.npy + .json)
    │   └── alignment/           # channel/timelapse drift & tile layout (.parquet)
    ├── derived.zarr/            # ExperimentStore: Zstd-5 labels & derived stacks
    ├── tables/
    │   ├── fovs.parquet         # canonical FOV registry + experimental metadata
    │   ├── cells/               # partitioned cells parquet shards
    │   ├── edges/               # partitioned lineage edges shards
    │   ├── tracks/              # partitioned track summary shards
    │   └── custom/              # named downstream analysis tables
    ├── pipelines/               # saved JSON DAG workflows
    ├── plugins/                 # project-local external/plugin operators
    └── .momia3_cache/           # evictable content-addressed cache
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl
import pyarrow as pa
from scipy import ndimage as ndi

from momia3 import io as _io
from momia3 import schema as _schema
from momia3.storage import tables as _tables
from momia3.storage.zarr_store import (
    CHANNEL_ROLES,
    LABEL_ZSTD_LEVEL,
    ExperimentStore,
)

logger = logging.getLogger(__name__)

PROJECT_SCHEMA_VERSION: str = "1"
MANIFEST_FILENAME: str = "manifest.json"
_URI_ROOT_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}(?:/(.*))?$")

__all__ = [
    "MANIFEST_FILENAME",
    "PROJECT_SCHEMA_VERSION",
    "Project",
    "ProjectError",
]


class ProjectError(RuntimeError):
    """Raised when a Project is invalid, missing, or violates an invariant."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=str(path.parent)
    )
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def _safe_id(value: str, label: str = "identifier") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"invalid {label}: {value!r}")
    return cleaned


def _axes_str(axes: str | Sequence[str]) -> str:
    if isinstance(axes, str):
        return axes.upper()
    return "".join(str(a) for a in axes).upper()


def _extract_2d_frame(arr: Any, axes: str | Sequence[str], t: int = 0) -> np.ndarray:
    """Slice a single 2D ``(Y, X)`` plane from a channel array lazily."""
    data = arr
    ax = _axes_str(axes).replace("C", "")
    # Reduce leading non-spatial axes (T, Z, S, etc.)
    while getattr(data, "ndim", 0) > 2:
        if ax and ax[0] == "T":
            idx = int(t)
            if not 0 <= idx < data.shape[0]:
                raise IndexError(f"t={idx} out of range for axis length {data.shape[0]}")
            data = data[idx]
        else:
            data = data[0]
        ax = ax[1:] if len(ax) > 1 else ""
    return np.asarray(data)


def _infer_frame_count(arr: Any, axes: str | Sequence[str]) -> int:
    ax = _axes_str(axes).replace("C", "")
    shape = getattr(arr, "shape", ())
    if "T" in ax:
        pos = ax.index("T")
        if pos < len(shape):
            return int(shape[pos])
    return 1


class Project:
    """Unified handle on one ``momia3`` experiment project directory.

    Use :meth:`create` or :meth:`open` rather than instantiating directly.
    """

    def __init__(
        self,
        root: Path,
        manifest: dict[str, Any],
        *,
        raw_root_overrides: Mapping[str, str | Path] | None = None,
        read_only: bool = False,
    ) -> None:
        self._root = Path(root).expanduser().resolve()
        self._manifest = manifest
        self._raw_root_overrides: dict[str, Path] = {
            str(k): Path(v).expanduser().resolve()
            for k, v in (raw_root_overrides or {}).items()
        }
        self._read_only = bool(read_only)
        self._store: ExperimentStore | None = None

    # ------------------------------------------------------------------
    # constructors & discovery
    # ------------------------------------------------------------------
    @classmethod
    def is_project(cls, path: str | Path) -> bool:
        """Return True if ``path`` is an initialized momia3 Project directory."""
        p = Path(path).expanduser()
        return p.is_dir() and (p / MANIFEST_FILENAME).is_file()

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        pixel_microns: float = 0.065,
        channels: Sequence[str] = (),
        channel_roles: Mapping[str, str] | None = None,
        time_interval_s: float | None = None,
        raw_roots: Mapping[str, str | Path] | None = None,
        provenance: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> Project:
        """Create a new Project directory on disk.

        Parameters
        ----------
        path : str or pathlib.Path
            Target project directory (e.g. ``my_assay.momia3``).
        name : str, optional
            Human-readable project name (defaults to directory stem).
        pixel_microns : float, default 0.065
            Default physical pixel size in microns.
        channels : sequence of str, optional
            Initial registered channel names.
        channel_roles : mapping of str to str, optional
            Semantic roles per channel (see :data:`CHANNEL_ROLES`).
        time_interval_s : float, optional
            Default frame interval in seconds.
        raw_roots : mapping of str to path, optional
            Named root paths for relocatable raw image URIs (e.g.
            ``{"RAW_ROOT": "/Volumes/NAS/2026_screen"}``).
        provenance : mapping, optional
            Free-form project provenance metadata.
        overwrite : bool, default False
            If True, removes an existing directory at ``path`` before creating.
        """
        root = Path(path).expanduser().resolve()
        if root.exists():
            if not overwrite:
                if (root / MANIFEST_FILENAME).exists():
                    raise FileExistsError(
                        f"project already exists at {root}; pass overwrite=True or use Project.open()"
                    )
            else:
                shutil.rmtree(root)

        root.mkdir(parents=True, exist_ok=True)
        for sub in (
            "calibrations/basic",
            "calibrations/picasso",
            "calibrations/alignment",
            "tables/cells",
            "tables/edges",
            "tables/tracks",
            "tables/colonies",
            "tables/colony_edges",
            "tables/custom",
            "pipelines",
            "plugins",
            ".momia3_cache",
        ):
            (root / sub).mkdir(parents=True, exist_ok=True)

        norm_channels = [str(c) for c in channels]
        norm_roles: dict[str, str] = {}
        if channel_roles:
            for ch, role in channel_roles.items():
                if role not in CHANNEL_ROLES:
                    raise ValueError(
                        f"invalid channel role {role!r}; expected one of {CHANNEL_ROLES}"
                    )
                if ch not in norm_channels:
                    norm_channels.append(str(ch))
                norm_roles[str(ch)] = str(role)

        norm_roots = {
            str(k): str(Path(v).expanduser().resolve())
            for k, v in (raw_roots or {}).items()
        }

        now = _utc_now()
        manifest: dict[str, Any] = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "name": str(name or root.stem),
            "created_at": now,
            "updated_at": now,
            "pixel_microns": float(pixel_microns),
            "time_interval_s": (
                None if time_interval_s is None else float(time_interval_s)
            ),
            "channels": norm_channels,
            "channel_roles": norm_roles,
            "raw_roots": norm_roots,
            "calibrations": {"basic": {}, "picasso": {}, "alignment": {}},
            "provenance": dict(provenance or {}),
        }

        # Initialize managed ExperimentStore for derived labels / arrays.
        store = ExperimentStore.create(
            root / "derived.zarr",
            pixel_microns=float(pixel_microns),
            channels=norm_channels,
            time_interval_s=time_interval_s,
            provenance={"project": manifest["name"]},
        )
        for ch, role in norm_roles.items():
            store.set_channel_role(ch, role)

        # Initialize empty FOV registry table.
        _tables.write_fovs(_schema.empty_fovs_table(), root / "tables" / "fovs.parquet")
        _atomic_write_json(root / MANIFEST_FILENAME, manifest)
        logger.info("created momia3 Project %r at %s", manifest["name"], root)
        proj = cls(root, manifest, read_only=False)
        proj._store = store
        return proj

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        raw_roots: Mapping[str, str | Path] | None = None,
        read_only: bool = False,
    ) -> Project:
        """Open an existing Project directory.

        Parameters
        ----------
        path : str or pathlib.Path
            Existing project directory containing ``manifest.json``.
        raw_roots : mapping of str to path, optional
            Runtime overrides for named raw roots (e.g. when re-mounting a
            project on another machine/server without editing ``manifest.json``).
        read_only : bool, default False
            Open the project and underlying derived Zarr store in read-only mode.
        """
        root = Path(path).expanduser().resolve()
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ProjectError(f"not a momia3 Project (missing {MANIFEST_FILENAME}): {root}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(f"cannot read project manifest {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict) or "schema_version" not in manifest:
            raise ProjectError(f"invalid project manifest at {manifest_path}")
        return cls(
            root,
            manifest,
            raw_root_overrides=raw_roots,
            read_only=read_only,
        )

    # ------------------------------------------------------------------
    # properties & paths
    # ------------------------------------------------------------------
    def _ensure_writable(self) -> None:
        if self._read_only:
            raise ProjectError(f"Project at {self._root} is opened read-only")

    def _save_manifest(self) -> None:
        self._ensure_writable()
        self._manifest["updated_at"] = _utc_now()
        _atomic_write_json(self._root / MANIFEST_FILENAME, self._manifest)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def name(self) -> str:
        return str(self._manifest.get("name", self._root.stem))

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @property
    def pixel_microns(self) -> float:
        return float(self._manifest["pixel_microns"])

    @property
    def time_interval_s(self) -> float | None:
        v = self._manifest.get("time_interval_s")
        return None if v is None else float(v)

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self._manifest.get("channels", ()))

    @property
    def channel_roles(self) -> dict[str, str]:
        return dict(self._manifest.get("channel_roles", {}))

    @property
    def derived_zarr_path(self) -> Path:
        return self._root / "derived.zarr"

    @property
    def calibrations_dir(self) -> Path:
        return self._root / "calibrations"

    @property
    def tables_dir(self) -> Path:
        return self._root / "tables"

    @property
    def pipelines_dir(self) -> Path:
        return self._root / "pipelines"

    @property
    def plugins_dir(self) -> Path:
        return self._root / "plugins"

    @property
    def cache_dir(self) -> Path:
        return self._root / ".momia3_cache"

    @property
    def fovs_path(self) -> Path:
        return self.tables_dir / "fovs.parquet"

    @property
    def store(self) -> ExperimentStore:
        """Managed :class:`ExperimentStore` backing ``derived.zarr``."""
        if self._store is None:
            mode = "r" if self._read_only else "a"
            if self.derived_zarr_path.exists():
                self._store = ExperimentStore.open(self.derived_zarr_path, mode=mode)
            else:
                if self._read_only:
                    raise ProjectError(
                        f"derived.zarr does not exist in read-only project {self._root}"
                    )
                self._store = ExperimentStore.create(
                    self.derived_zarr_path,
                    pixel_microns=self.pixel_microns,
                    channels=self.channels,
                    time_interval_s=self.time_interval_s,
                )
        return self._store

    def set_channel_role(self, channel: str, role: str | None) -> None:
        """Assign or clear the semantic role of a registered channel."""
        self._ensure_writable()
        channels = list(self.channels)
        if channel not in channels:
            channels.append(str(channel))
            self._manifest["channels"] = channels
        roles = dict(self._manifest.get("channel_roles", {}))
        if role is None:
            roles.pop(channel, None)
        else:
            if role not in CHANNEL_ROLES:
                raise ValueError(
                    f"invalid channel role {role!r}; expected one of {CHANNEL_ROLES}"
                )
            roles[str(channel)] = str(role)
        self._manifest["channel_roles"] = roles
        self._save_manifest()
        if channel in self.store.channels:
            self.store.set_channel_role(channel, role)

    # ------------------------------------------------------------------
    # raw roots & relocatable URIs
    # ------------------------------------------------------------------
    @property
    def raw_roots(self) -> dict[str, Path]:
        """Effective raw root mapping (runtime overrides take precedence)."""
        roots = {
            str(k): Path(v).expanduser().resolve()
            for k, v in self._manifest.get("raw_roots", {}).items()
        }
        roots.update(self._raw_root_overrides)
        return roots

    def register_raw_root(self, name: str, path: str | Path) -> Path:
        """Register or update a named raw data root in ``manifest.json``."""
        self._ensure_writable()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)):
            raise ValueError(
                f"raw root name must be an identifier (e.g. 'RAW_ROOT'), got {name!r}"
            )
        resolved = Path(path).expanduser().resolve()
        roots = dict(self._manifest.get("raw_roots", {}))
        roots[str(name)] = str(resolved)
        self._manifest["raw_roots"] = roots
        self._save_manifest()
        return resolved

    def encode_source_uri(self, path: str | Path) -> str:
        """Convert a filesystem path into a relocatable URI when under a raw root."""
        resolved = Path(path).expanduser().resolve()
        # Pick the longest matching root prefix for specificity.
        best_match: tuple[int, str, Path] | None = None
        for root_name, root_path in self.raw_roots.items():
            try:
                rel = resolved.relative_to(root_path)
            except ValueError:
                continue
            depth = len(root_path.parts)
            if best_match is None or depth > best_match[0]:
                best_match = (depth, root_name, rel)
        if best_match is not None:
            _, root_name, rel = best_match
            rel_posix = rel.as_posix()
            return f"${{{root_name}}}/{rel_posix}" if rel_posix != "." else f"${{{root_name}}}"
        try:
            rel_proj = resolved.relative_to(self._root)
            return rel_proj.as_posix()
        except ValueError:
            return resolved.as_posix()

    def resolve_source_uri(self, uri: str) -> Path:
        """Resolve a stored ``source_uri`` back to a local :class:`pathlib.Path`."""
        m = _URI_ROOT_RE.match(str(uri))
        if m is not None:
            root_name, rel = m.group(1), m.group(2)
            roots = self.raw_roots
            if root_name not in roots:
                raise ProjectError(
                    f"unknown raw root ${{{root_name}}} in URI {uri!r}; "
                    f"pass raw_roots={{{root_name!r}: ...}} to Project.open()"
                )
            base = roots[root_name]
            return (base / rel).resolve() if rel else base
        p = Path(uri)
        if p.is_absolute():
            return p
        return (self._root / p).resolve()

    # ------------------------------------------------------------------
    # FOV registry & metadata management
    # ------------------------------------------------------------------
    @property
    def fovs(self) -> pl.DataFrame:
        """Return the canonical ``fovs.parquet`` table."""
        if not self.fovs_path.exists():
            return pl.from_arrow(_schema.empty_fovs_table())
        return _tables.read_fovs(self.fovs_path)

    def _collect_input_files(
        self, paths: str | Path | Sequence[str | Path]
    ) -> list[Path]:
        if isinstance(paths, (str, Path)):
            items: Sequence[str | Path] = [paths]
        else:
            items = list(paths)
        found: list[Path] = []
        for item in items:
            p = Path(item).expanduser().resolve()
            if p.is_dir():
                if _io.is_supported(p):
                    found.append(p)
                else:
                    for child in sorted(p.rglob("*")):
                        if child.name.startswith(".") or child.name.startswith("._"):
                            continue
                        if _io.is_supported(child):
                            found.append(child)
            elif p.is_file():
                if not p.name.startswith("._") and _io.is_supported(p):
                    found.append(p)
            else:
                raise FileNotFoundError(f"input path does not exist: {p}")
        return sorted(set(found))

    def register_fovs(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        root_name: str | None = "RAW_ROOT",
        batch_id: str | None = None,
        pixel_microns: float | None = None,
        inspect_containers: bool = True,
        metadata_fn: Callable[[Path, _io.SceneMeta | None], Mapping[str, Any]] | None = None,
    ) -> pl.DataFrame:
        """Index raw microscopy files into ``fovs.parquet`` without copying pixels.

        Multi-scene containers (e.g. multi-position ``.ome.tif`` or ``.nd2``)
        expand into one row per scene. Re-registering already-indexed
        ``(source_uri, scene_index)`` pairs is idempotent and skips duplicates.

        Parameters
        ----------
        paths : path or sequence of paths
            Raw image file(s) or directories to scan recursively.
        root_name : str or None, default "RAW_ROOT"
            If provided and not yet registered in ``manifest.json``, auto-registers
            the common parent directory under ``root_name`` so stored URIs are
            relocatable. Pass ``None`` to skip auto-registration.
        batch_id : str, optional
            Default ``batch_id`` assigned to newly registered FOVs.
        pixel_microns : float, optional
            Override pixel size; defaults to image metadata or project default.
        inspect_containers : bool, default True
            When True, lazily opens each container via :func:`momia3.io.open_image`
            to record shape, frame count, channels, pixel size, and scene metadata.
        metadata_fn : callable, optional
            Optional callback ``(path, scene_meta) -> dict`` returning extra
            metadata columns (e.g. ``{"well": "A01", "compound": "RIF"}``).

        Returns
        -------
        polars.DataFrame
            Updated ``fovs`` table.
        """
        self._ensure_writable()
        files = self._collect_input_files(paths)
        if not files:
            return self.fovs

        # Auto-register a relocatable root if requested and not yet set.
        if root_name and root_name not in self.raw_roots:
            if isinstance(paths, (str, Path)) and Path(paths).expanduser().is_dir():
                root_candidate = Path(paths).expanduser().resolve()
            else:
                common = os.path.commonpath([str(f.parent) for f in files])
                root_candidate = Path(common)
            self.register_raw_root(root_name, root_candidate)

        existing = self.fovs
        seen_pairs: set[tuple[str, int]] = set()
        next_fov_id = 0
        if existing.height > 0:
            for row in existing.select(["source_uri", "scene_index"]).iter_rows():
                seen_pairs.add((str(row[0]), int(row[1])))
            next_fov_id = int(existing["fov_id"].max()) + 1

        new_rows: list[dict[str, Any]] = []
        discovered_channels: list[str] = list(self.channels)

        for file_path in files:
            uri = self.encode_source_uri(file_path)
            fsize = file_path.stat().st_size if file_path.is_file() else None
            if inspect_containers:
                loaded = _io.open_image(file_path, scene=0)
                n_scenes = max(1, len(loaded.scenes), len(loaded.scene_metas))
                scene_metas: list[_io.SceneMeta] = (
                    list(loaded.scene_metas)
                    if loaded.scene_metas
                    else [
                        _io.SceneMeta(
                            index=i,
                            name=(
                                loaded.scenes[i]
                                if i < len(loaded.scenes)
                                else f"scene_{i}"
                            ),
                        )
                        for i in range(n_scenes)
                    ]
                )
                first_ch = loaded.channels[0].data if loaded.channels else None
                h = int(first_ch.shape[-2]) if first_ch is not None and first_ch.ndim >= 2 else 0
                w = int(first_ch.shape[-1]) if first_ch is not None and first_ch.ndim >= 2 else 0
                n_frames = (
                    _infer_frame_count(first_ch, loaded.axes)
                    if first_ch is not None
                    else 1
                )
                px = float(
                    pixel_microns
                    if pixel_microns is not None
                    else (
                        loaded.pixel_microns
                        if loaded.pixel_microns is not None
                        else self.pixel_microns
                    )
                )
                dt = (
                    float(loaded.time_interval_s)
                    if loaded.time_interval_s is not None
                    else self.time_interval_s
                )
                for ch in loaded.channels:
                    if ch.name not in discovered_channels:
                        discovered_channels.append(ch.name)
            else:
                scene_metas = [_io.SceneMeta(index=0, name=file_path.stem)]
                h, w, n_frames = 0, 0, 1
                px = float(pixel_microns if pixel_microns is not None else self.pixel_microns)
                dt = self.time_interval_s

            for sm in scene_metas:
                pair = (uri, int(sm.index))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                row: dict[str, Any] = {
                    "fov_id": next_fov_id,
                    "source_uri": uri,
                    "scene_index": int(sm.index),
                    "scene_name": str(sm.name or file_path.stem),
                    "pixel_microns": px,
                    "time_interval_s": dt,
                    "n_frames": int(n_frames),
                    "height": int(h),
                    "width": int(w),
                    "batch_id": None if batch_id is None else str(batch_id),
                    "well": sm.well,
                    "stage_x_um": sm.x_um,
                    "stage_y_um": sm.y_um,
                    "stage_z_um": sm.z_um,
                    "file_size": fsize,
                    "include": True,
                }
                if metadata_fn is not None:
                    extra = metadata_fn(file_path, sm)
                    if extra:
                        for k, v in extra.items():
                            if k not in ("fov_id", "source_uri", "scene_index"):
                                row[str(k)] = v
                new_rows.append(row)
                next_fov_id += 1

        if discovered_channels != list(self.channels):
            self._manifest["channels"] = discovered_channels
            self._save_manifest()

        if not new_rows:
            return existing

        new_df = pl.from_dicts(new_rows, infer_schema_length=len(new_rows))
        if existing.height > 0:
            merged = pl.concat([existing, new_df], how="diagonal_relaxed")
        else:
            merged = new_df
        _tables.write_fovs(merged, self.fovs_path)
        return self.fovs

    def attach_metadata(
        self,
        metadata: pl.DataFrame | str | Path,
        *,
        on: str | Sequence[str],
        how: str = "left",
    ) -> pl.DataFrame:
        """Join an external metadata table (DataFrame / CSV / Parquet / Excel) onto ``fovs``."""
        self._ensure_writable()
        if isinstance(metadata, (str, Path)):
            mpath = Path(metadata).expanduser().resolve()
            suffix = mpath.suffix.lower()
            if suffix == ".csv":
                meta_df = pl.read_csv(mpath)
            elif suffix == ".tsv":
                meta_df = pl.read_csv(mpath, separator="\t")
            elif suffix == ".parquet":
                meta_df = pl.read_parquet(mpath)
            elif suffix in {".xlsx", ".xls"}:
                try:
                    meta_df = pl.read_excel(mpath)
                except Exception:
                    import pandas as pd

                    meta_df = pl.from_pandas(pd.read_excel(mpath))
            else:
                raise ValueError(f"unsupported metadata file format: {mpath.suffix}")
        elif isinstance(metadata, pl.DataFrame):
            meta_df = metadata
        else:
            raise TypeError(
                f"metadata must be polars.DataFrame or file path, got {type(metadata).__name__}"
            )

        keys = [on] if isinstance(on, str) else list(on)
        current = self.fovs
        # Drop overlapping non-key columns from current so new metadata cleanly updates them.
        drop_cols = [
            c
            for c in meta_df.columns
            if c in current.columns and c not in keys and c not in _schema.fovs_schema().names
        ]
        if drop_cols:
            current = current.drop(drop_cols)
        joined = current.join(meta_df, on=keys, how=how, coalesce=True)
        _tables.write_fovs(joined, self.fovs_path)
        return self.fovs

    def attach_plate_map(
        self,
        plate_source: Any,
        *,
        filename_rule: Any | None = None,
        layout: str = "auto",
        well_col: str | None = None,
        row_col: str | None = None,
        col_col: str | None = None,
        matrix_value_name: str = "condition",
        sheet_name: str | int | None = None,
        join_on: Sequence[str] | None = None,
    ) -> tuple[pl.DataFrame, dict[str, Any]]:
        """Parse FOV filenames with a custom/preset rule and join a 96/384-well plate map onto ``fovs``.

        Supports tidy CSV/XLSX/Parquet tables, 2D plate matrices, dicts, and
        declarative row/column range rules via :mod:`momia3.analytics.plate_map`.
        Returns ``(updated_fovs, match_report)``.
        """
        from momia3.analytics.plate_map import (
            FilenameRule,
            load_plate_map,
            map_fovs_to_plate,
        )

        self._ensure_writable()
        rule = (
            filename_rule
            if isinstance(filename_rule, FilenameRule)
            else (FilenameRule.model_validate(filename_rule) if isinstance(filename_rule, Mapping) else None)
        )
        pm = load_plate_map(
            plate_source,
            layout=layout,  # type: ignore[arg-type]
            well_col=well_col,
            row_col=row_col,
            col_col=col_col,
            matrix_value_name=matrix_value_name,
            sheet_name=sheet_name,
        )
        path_col = "source_uri" if "source_uri" in self.fovs.columns else "rel_path"
        joined, report = map_fovs_to_plate(
            self.fovs,
            pm,
            filename_rule=rule,
            path_col=path_col,
            join_on=join_on,
        )
        _tables.write_fovs(joined, self.fovs_path)
        return self.fovs, report

    def verify_raw_sources(self) -> dict[str, Any]:
        """Verify that every registered FOV's raw source exists and matches file size."""
        df = self.fovs
        missing: list[dict[str, Any]] = []
        size_mismatch: list[dict[str, Any]] = []
        ok = 0
        for row in df.select(["fov_id", "source_uri", "file_size"]).iter_rows(named=True):
            try:
                resolved = self.resolve_source_uri(row["source_uri"])
            except ProjectError as exc:
                missing.append({"fov_id": int(row["fov_id"]), "uri": row["source_uri"], "error": str(exc)})
                continue
            if not resolved.exists():
                missing.append({"fov_id": int(row["fov_id"]), "uri": row["source_uri"], "path": str(resolved)})
                continue
            expected_size = row["file_size"]
            if expected_size is not None and resolved.is_file():
                actual_size = resolved.stat().st_size
                if int(actual_size) != int(expected_size):
                    size_mismatch.append(
                        {
                            "fov_id": int(row["fov_id"]),
                            "uri": row["source_uri"],
                            "expected": int(expected_size),
                            "actual": int(actual_size),
                        }
                    )
                    continue
            ok += 1
        return {
            "total": int(df.height),
            "ok": ok,
            "missing": missing,
            "size_mismatch": size_mismatch,
        }

    # ------------------------------------------------------------------
    # lazy raw & on-the-fly calibrated image reads
    # ------------------------------------------------------------------
    def _fov_row(self, fov_id: int) -> dict[str, Any]:
        df = self.fovs.filter(pl.col("fov_id") == int(fov_id))
        if df.height == 0:
            raise KeyError(f"fov_id={fov_id} not registered in project {self.name!r}")
        return df.row(0, named=True)

    def open_raw_fov(self, fov_id: int) -> _io.LoadedImage:
        """Lazily open the untouched raw image container for ``fov_id``."""
        row = self._fov_row(fov_id)
        path = self.resolve_source_uri(row["source_uri"])
        return _io.open_image(path, scene=int(row["scene_index"]))

    def _resolve_channel_index(
        self, loaded: _io.LoadedImage, channel: str | int
    ) -> tuple[int, str]:
        if isinstance(channel, int):
            if not 0 <= channel < len(loaded.channels):
                raise IndexError(
                    f"channel index {channel} out of range for {len(loaded.channels)} channels"
                )
            return channel, loaded.channels[channel].name
        for idx, ch in enumerate(loaded.channels):
            if ch.name == channel:
                return idx, ch.name
        raise KeyError(
            f"channel {channel!r} not found; available: {[c.name for c in loaded.channels]}"
        )

    def get_raw_frame(self, fov_id: int, channel: str | int, t: int = 0) -> np.ndarray:
        """Read one 2D raw frame ``(Y, X)`` lazily without copying raw files."""
        loaded = self.open_raw_fov(fov_id)
        idx, _ = self._resolve_channel_index(loaded, channel)
        return _extract_2d_frame(loaded.channels[idx].data, loaded.axes, t=t)

    def get_calibrated_frame(
        self,
        fov_id: int,
        channel: str | int,
        t: int = 0,
        *,
        apply_basic: bool = True,
        apply_drift: bool = True,
        apply_picasso: bool = False,
        drift_scope: str = "channel_drift",
    ) -> np.ndarray:
        """Deterministically replay a calibrated 2D float32 frame from untouched raw data.

        Applies available project-level calibrations on the fly in physical order:
        ``BaSiC (flatfield/darkfield) -> subpixel drift shift -> PICASSO unmixing``.
        """
        row = self._fov_row(fov_id)
        batch_id = row.get("batch_id")
        loaded = self.open_raw_fov(fov_id)
        ch_idx, ch_name = self._resolve_channel_index(loaded, channel)

        basic_key = batch_id or "default"
        basic_cal = (
            self.load_basic_calibration(basic_key)
            if (apply_basic and self.has_calibration("basic", basic_key))
            else None
        )
        drift_df = (
            self.load_drift_calibration(drift_scope)
            if (apply_drift and self.has_calibration("alignment", drift_scope))
            else None
        )
        picasso_cal = (
            self.load_picasso_calibration(batch_id)
            if (apply_picasso and batch_id and self.has_calibration("picasso", batch_id))
            else None
        )

        def _prep_one(idx: int, name: str) -> np.ndarray:
            img = _extract_2d_frame(loaded.channels[idx].data, loaded.axes, t=t).astype(
                np.float32, copy=False
            )
            if basic_cal is not None:
                img = self._apply_basic_2d(img, basic_cal, idx, name)
            if drift_df is not None:
                img = self._apply_drift_2d(img, drift_df, fov_id, t, name)
            return img

        if picasso_cal is not None:
            p_channels = list(picasso_cal["meta"]["channels"])
            if ch_name in p_channels:
                stack = []
                for pc in p_channels:
                    p_idx, p_name = self._resolve_channel_index(loaded, pc)
                    stack.append(_prep_one(p_idx, p_name))
                arr = np.stack(stack, axis=0)  # (C, H, W)
                matrix = np.asarray(picasso_cal["matrix"], dtype=np.float32)
                unmixed = np.einsum("cyx,ck->kyx", arr, matrix)
                out_idx = p_channels.index(ch_name)
                return np.clip(unmixed[out_idx], 0.0, None).astype(np.float32, copy=False)

        return _prep_one(ch_idx, ch_name)

    def get_calibrated_fov(
        self,
        fov_id: int,
        t: int = 0,
        *,
        apply_basic: bool = True,
        apply_drift: bool = True,
        apply_picasso: bool = False,
        drift_scope: str = "channel_drift",
    ) -> np.ndarray:
        """Read all channels of one FOV as a calibrated ``(C, H, W)`` float32 tensor.

        Applies project-level ``(C, H, W)`` BaSiC flatfield/darkfield division in
        one vectorized pass (with ``1.0`` identity slices on uncalibrated channels),
        then optional drift and PICASSO unmixing.
        """
        row = self._fov_row(fov_id)
        batch_id = row.get("batch_id")
        loaded = self.open_raw_fov(fov_id)
        ch_names = [ch.name for ch in loaded.channels]
        arr = np.stack(
            [
                _extract_2d_frame(ch.data, loaded.axes, t=t).astype(np.float32, copy=False)
                for ch in loaded.channels
            ],
            axis=0,
        )

        basic_key = batch_id or "default"
        if apply_basic and self.has_calibration("basic", basic_key):
            basic_cal = self.load_basic_calibration(basic_key)
            flat = np.asarray(basic_cal["flatfield"], dtype=np.float32)
            dark = basic_cal.get("darkfield")
            if flat.ndim == 3 and flat.shape == arr.shape:
                if dark is not None:
                    dark_arr = np.asarray(dark, dtype=np.float32)
                    if dark_arr.shape == arr.shape:
                        arr = arr - dark_arr
                    elif dark_arr.ndim == 2:
                        arr = arr - dark_arr[None, :, :]
                safe_flat = np.where(np.abs(flat) < 1e-6, np.float32(1.0), flat)
                arr = (arr / safe_flat).astype(np.float32, copy=False)
            else:
                for idx, name in enumerate(ch_names):
                    arr[idx] = self._apply_basic_2d(arr[idx], basic_cal, idx, name)

        if apply_drift and self.has_calibration("alignment", drift_scope):
            drift_df = self.load_drift_calibration(drift_scope)
            for idx, name in enumerate(ch_names):
                arr[idx] = self._apply_drift_2d(arr[idx], drift_df, fov_id, t, name)

        if apply_picasso and batch_id and self.has_calibration("picasso", batch_id):
            picasso_cal = self.load_picasso_calibration(batch_id)
            p_channels = list(picasso_cal["meta"]["channels"])
            if all(pc in ch_names for pc in p_channels):
                p_indices = [ch_names.index(pc) for pc in p_channels]
                sub = arr[p_indices]
                matrix = np.asarray(picasso_cal["matrix"], dtype=np.float32)
                unmixed = np.clip(np.einsum("cyx,ck->kyx", sub, matrix), 0.0, None).astype(
                    np.float32, copy=False
                )
                for out_i, ch_i in enumerate(p_indices):
                    arr[ch_i] = unmixed[out_i]

        return arr.astype(np.float32, copy=False)

    @staticmethod
    def _apply_basic_2d(
        img: np.ndarray, basic_cal: dict[str, Any], ch_idx: int, ch_name: str
    ) -> np.ndarray:
        flat = np.asarray(basic_cal["flatfield"], dtype=np.float32)
        dark = basic_cal.get("darkfield")
        meta_channels = list(basic_cal["meta"].get("channels", ()))
        if meta_channels and ch_name not in meta_channels:
            return img
        if flat.ndim == 3:
            sel = meta_channels.index(ch_name) if meta_channels else ch_idx
            if sel >= flat.shape[0]:
                return img
            flat_2d = flat[sel]
            dark_2d = (
                np.asarray(dark[sel], dtype=np.float32)
                if dark is not None and np.asarray(dark).ndim == 3
                else (np.asarray(dark, dtype=np.float32) if dark is not None else None)
            )
        else:
            flat_2d = flat
            dark_2d = np.asarray(dark, dtype=np.float32) if dark is not None else None
        out = img - dark_2d if dark_2d is not None else img
        safe_flat = np.where(np.abs(flat_2d) < 1e-6, 1.0, flat_2d)
        return (out / safe_flat).astype(np.float32, copy=False)

    @staticmethod
    def _apply_drift_2d(
        img: np.ndarray,
        drift_df: pl.DataFrame,
        fov_id: int,
        t: int,
        ch_name: str,
    ) -> np.ndarray:
        cond = pl.col("fov_id") == int(fov_id)
        if "frame" in drift_df.columns:
            cond = cond & (pl.col("frame") == int(t))
        if "channel" in drift_df.columns:
            cond = cond & (pl.col("channel") == str(ch_name))
        hit = drift_df.filter(cond)
        if hit.height == 0:
            return img
        dy = float(hit["dy"][0])
        dx = float(hit["dx"][0])
        if dy == 0.0 and dx == 0.0:
            return img
        return ndi.shift(img, shift=(dy, dx), order=1, mode="nearest").astype(
            np.float32, copy=False
        )

    # ------------------------------------------------------------------
    # project-level calibrations (BaSiC, PICASSO, Drift / Tile alignment)
    # ------------------------------------------------------------------
    def has_calibration(self, kind: str, key: str) -> bool:
        """Return True if a calibration artifact of ``kind`` and ``key`` exists."""
        safe = _safe_id(key, "calibration key")
        if kind == "basic":
            return (self.calibrations_dir / "basic" / f"{safe}.npz").is_file()
        if kind == "picasso":
            return (self.calibrations_dir / "picasso" / f"{safe}.npy").is_file()
        if kind == "alignment":
            return (self.calibrations_dir / "alignment" / f"{safe}.parquet").is_file()
        raise ValueError(f"unknown calibration kind {kind!r}")

    def list_calibrations(self) -> dict[str, list[str]]:
        """List saved calibration keys grouped by kind."""
        return {
            "basic": sorted(p.stem for p in (self.calibrations_dir / "basic").glob("*.npz")),
            "picasso": sorted(p.stem for p in (self.calibrations_dir / "picasso").glob("*.npy")),
            "alignment": sorted(
                p.stem for p in (self.calibrations_dir / "alignment").glob("*.parquet")
            ),
        }

    def save_basic_calibration(
        self,
        batch_id: str,
        *,
        flatfield: np.ndarray,
        darkfield: np.ndarray | None = None,
        channels: Sequence[str] = (),
        used_fov_ids: Sequence[int] = (),
        seed: int | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist fitted BaSiC flatfield/darkfield tensors and provenance."""
        self._ensure_writable()
        safe = _safe_id(batch_id, "batch_id")
        out_dir = self.calibrations_dir / "basic"
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{safe}.npz"
        meta_path = out_dir / f"{safe}.json"

        arrays: dict[str, np.ndarray] = {
            "flatfield": np.asarray(flatfield, dtype=np.float32)
        }
        if darkfield is not None:
            arrays["darkfield"] = np.asarray(darkfield, dtype=np.float32)
        np.savez_compressed(npz_path, **arrays)

        meta = {
            "kind": "basic",
            "batch_id": str(batch_id),
            "channels": [str(c) for c in channels],
            "shape": list(arrays["flatfield"].shape),
            "has_darkfield": darkfield is not None,
            "used_fov_ids": [int(i) for i in used_fov_ids],
            "seed": seed,
            "params": dict(params or {}),
            "created_at": _utc_now(),
        }
        _atomic_write_json(meta_path, meta)
        self._manifest.setdefault("calibrations", {}).setdefault("basic", {})[
            str(batch_id)
        ] = f"calibrations/basic/{safe}.npz"
        self._save_manifest()
        return npz_path

    def load_basic_calibration(self, batch_id: str) -> dict[str, Any]:
        """Load fitted BaSiC flatfield/darkfield arrays and provenance."""
        safe = _safe_id(batch_id, "batch_id")
        npz_path = self.calibrations_dir / "basic" / f"{safe}.npz"
        meta_path = self.calibrations_dir / "basic" / f"{safe}.json"
        if not npz_path.is_file():
            raise FileNotFoundError(f"no BaSiC calibration found for batch {batch_id!r}")
        with np.load(npz_path) as data:
            flatfield = np.asarray(data["flatfield"], dtype=np.float32)
            darkfield = (
                np.asarray(data["darkfield"], dtype=np.float32)
                if "darkfield" in data
                else None
            )
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {"batch_id": str(batch_id)}
        )
        return {"flatfield": flatfield, "darkfield": darkfield, "meta": meta}

    def save_picasso_calibration(
        self,
        batch_id: str,
        *,
        matrix: np.ndarray,
        channels: Sequence[str],
        used_fov_ids: Sequence[int] = (),
        seed: int | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist a fitted ``(C, C)`` PICASSO spectral unmixing matrix."""
        self._ensure_writable()
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"PICASSO unmixing matrix must be square (C, C), got {mat.shape}")
        if len(channels) != mat.shape[0]:
            raise ValueError(
                f"channels length ({len(channels)}) must match matrix size ({mat.shape[0]})"
            )
        safe = _safe_id(batch_id, "batch_id")
        out_dir = self.calibrations_dir / "picasso"
        out_dir.mkdir(parents=True, exist_ok=True)
        npy_path = out_dir / f"{safe}.npy"
        meta_path = out_dir / f"{safe}.json"
        np.save(npy_path, mat)
        meta = {
            "kind": "picasso",
            "batch_id": str(batch_id),
            "channels": [str(c) for c in channels],
            "used_fov_ids": [int(i) for i in used_fov_ids],
            "seed": seed,
            "params": dict(params or {}),
            "created_at": _utc_now(),
        }
        _atomic_write_json(meta_path, meta)
        self._manifest.setdefault("calibrations", {}).setdefault("picasso", {})[
            str(batch_id)
        ] = f"calibrations/picasso/{safe}.npy"
        self._save_manifest()
        return npy_path

    def load_picasso_calibration(self, batch_id: str) -> dict[str, Any]:
        """Load a fitted PICASSO spectral unmixing matrix and metadata."""
        safe = _safe_id(batch_id, "batch_id")
        npy_path = self.calibrations_dir / "picasso" / f"{safe}.npy"
        meta_path = self.calibrations_dir / "picasso" / f"{safe}.json"
        if not npy_path.is_file():
            raise FileNotFoundError(f"no PICASSO calibration found for batch {batch_id!r}")
        matrix = np.asarray(np.load(npy_path), dtype=np.float32)
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {"batch_id": str(batch_id)}
        )
        return {"matrix": matrix, "meta": meta}

    def save_drift_calibration(self, scope: str, table: pl.DataFrame) -> Path:
        """Persist drift or tile alignment offsets as parquet under ``calibrations/alignment``."""
        self._ensure_writable()
        safe = _safe_id(scope, "alignment scope")
        out_dir = self.calibrations_dir / "alignment"
        path = _tables.write_partition(table, out_dir, "generic", partition_key=safe)
        self._manifest.setdefault("calibrations", {}).setdefault("alignment", {})[
            str(scope)
        ] = f"calibrations/alignment/{safe}.parquet"
        self._save_manifest()
        return path

    def load_drift_calibration(self, scope: str) -> pl.DataFrame:
        """Load a saved drift/alignment parquet table."""
        safe = _safe_id(scope, "alignment scope")
        path = self.calibrations_dir / "alignment" / f"{safe}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"no alignment calibration found for scope {scope!r}")
        return _tables.read_table(path)

    # ------------------------------------------------------------------
    # compressed derived instance labels (derived.zarr)
    # ------------------------------------------------------------------
    def write_labels(
        self,
        fov_id: int,
        labels: np.ndarray,
        *,
        layer: str | None = None,
        adaptive_dtype: bool = True,
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> Any:
        """Write lossless Zstd-compressed instance labels for ``fov_id`` under ``layer``.

        Accepts either a 2D ``(Y, X)`` frame (promoted to ``(1, Y, X)``) or a 3D
        ``(T, Y, X)`` stack. Uses adaptive ``uint16``/``uint32`` by default.
        """
        self._ensure_writable()
        arr = np.asarray(labels)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        return self.store.write_labels(
            int(fov_id),
            arr,
            layer=layer,
            adaptive_dtype=adaptive_dtype,
            zstd_level=zstd_level,
        )

    def set_labels_frame(
        self,
        fov_id: int,
        t: int,
        frame_labels: np.ndarray,
        *,
        layer: str | None = None,
        adaptive_dtype: bool = True,
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> None:
        """Write or update one time point of ``fov_id``'s compressed labels stack."""
        self._ensure_writable()
        self.store.set_labels_frame(
            int(fov_id),
            int(t),
            frame_labels,
            layer=layer,
            adaptive_dtype=adaptive_dtype,
            zstd_level=zstd_level,
        )

    def list_labels_layers(self, fov_id: int) -> list[str]:
        """List available label layer names for ``fov_id`` (``'default'``, ``'manual_fix'``, ...)."""
        return self.store.list_labels_layers(int(fov_id))

    def resolve_labels_layer(self, fov_id: int, preferred: str | None = None) -> str | None:
        """Resolve which label layer to display/measure (prefers ``preferred`` -> ``manual_fix`` -> ``default``)."""
        avail = self.list_labels_layers(int(fov_id))
        if not avail:
            return None
        if preferred and preferred in avail:
            return preferred
        if "manual_fix" in avail:
            return "manual_fix"
        active = self.manifest.get("active_labels_layer")
        if active and active in avail:
            return str(active)
        if "default" in avail:
            return "default"
        return avail[0]

    def has_labels(self, fov_id: int, *, layer: str | None = None) -> bool:
        """Return True if compressed labels exist in ``derived.zarr`` for ``fov_id``."""
        if layer is None:
            return bool(self.list_labels_layers(int(fov_id)))
        try:
            self.store.labels(int(fov_id), layer=layer)
            return True
        except KeyError:
            return False

    def get_labels(
        self, fov_id: int, t: int | None = None, *, layer: str | None = None
    ) -> np.ndarray:
        """Read labels for ``fov_id`` (one 2D frame if ``t`` is set, else full ``(T, Y, X)``)."""
        resolved = self.resolve_labels_layer(int(fov_id), preferred=layer) if layer is None else layer
        if t is not None:
            return self.store.get_labels_frame(int(fov_id), int(t), layer=resolved)
        return np.asarray(self.store.labels(int(fov_id), layer=resolved)[:])

    def write_field_frame(
        self,
        fov_id: int,
        t: int,
        model_tag: str,
        field_name: str,
        data: np.ndarray,
        *,
        quantize: bool = True,
    ) -> Any:
        """Persist one heavy-compute intermediate field frame (``int16 + scale`` by default)."""
        self._ensure_writable()
        return self.store.write_field_frame(
            int(fov_id), int(t), model_tag, field_name, data, quantize=quantize
        )

    def get_field_frame(
        self, fov_id: int, t: int, model_tag: str, field_name: str
    ) -> np.ndarray:
        """Read and dequantize one heavy-compute intermediate field frame."""
        return self.store.get_field_frame(int(fov_id), int(t), model_tag, field_name)

    def list_fields(self, fov_id: int) -> dict[str, list[str]]:
        """List persisted heavy-compute field arrays for ``fov_id``."""
        return self.store.list_fields(int(fov_id))

    def write_rod_tensor(
        self,
        fov_id: int,
        channel: str,
        data: np.ndarray,
        cell_keys: np.ndarray | Sequence[int],
        *,
        polarities: np.ndarray | Sequence[int] | None = None,
        dtype: str = "float32",
    ) -> Any:
        """Persist ``(N_cells, L, D)`` RodFrame cell tensors into ``derived.zarr``."""
        self._ensure_writable()
        return self.store.write_rod_tensor(
            int(fov_id),
            channel,
            data,
            cell_keys,
            polarities=polarities,
            dtype=dtype,
        )

    def get_rod_tensor(self, fov_id: int, channel: str) -> dict[str, Any]:
        """Read ``(N_cells, L, D)`` RodFrame cell tensors for one FOV."""
        return self.store.get_rod_tensor(int(fov_id), channel)

    def list_rod_tensors(self, fov_id: int) -> list[str]:
        """List channel names with persisted ``rod.<channel>`` tensors for ``fov_id``."""
        return self.store.list_rod_tensors(int(fov_id))

    def load_all_rod_tensors(
        self, channel: str, *, fov_ids: Sequence[int] | None = None
    ) -> dict[str, Any]:
        """Concatenate persisted ``rod.<channel>`` tensors across multiple FOVs."""
        target_fovs = list(self.store.fov_ids) if fov_ids is None else [int(f) for f in fov_ids]
        data_parts: list[np.ndarray] = []
        key_parts: list[np.ndarray] = []
        pol_parts: list[np.ndarray] = []
        all_have_pol = True
        for fid in target_fovs:
            if channel not in self.list_rod_tensors(fid):
                continue
            rec = self.get_rod_tensor(fid, channel)
            data_parts.append(rec["data"])
            key_parts.append(rec["cell_keys"])
            if rec["polarities"] is None:
                all_have_pol = False
            else:
                pol_parts.append(rec["polarities"])
        if not data_parts:
            return {
                "data": np.empty((0, 0, 0), dtype=np.float32),
                "cell_keys": np.empty((0,), dtype=np.uint64),
                "polarities": None,
                "channel": channel,
            }
        return {
            "data": np.concatenate(data_parts, axis=0),
            "cell_keys": np.concatenate(key_parts, axis=0),
            "polarities": np.concatenate(pol_parts, axis=0) if all_have_pol and pol_parts else None,
            "channel": channel,
        }

    @property
    def labeled_fov_ids(self) -> tuple[int, ...]:
        """Sorted FOV IDs that currently have labels persisted in ``derived.zarr``."""
        return tuple(fid for fid in self.store.fov_ids if self.has_labels(fid))

    # ------------------------------------------------------------------
    # partitioned relational tables (cells / edges / tracks / custom)
    # ------------------------------------------------------------------
    def _table_dir(self, kind: str) -> Path:
        if kind in {"cells", "edges", "tracks", "colonies", "colony_edges"}:
            return self.tables_dir / kind
        raise ValueError(f"unknown canonical table kind {kind!r}")

    def write_cells(
        self,
        df: pl.DataFrame | pa.Table,
        *,
        partition_key: str,
        channels: Sequence[str] = (),
    ) -> Path:
        """Atomically write one validated ``cells`` shard (e.g. per-FOV or per-batch)."""
        self._ensure_writable()
        return _tables.write_partition(
            df,
            self._table_dir("cells"),
            "cells",
            partition_key=partition_key,
            channels=channels,
        )

    def write_edges(
        self, df: pl.DataFrame | pa.Table, *, partition_key: str
    ) -> Path:
        """Atomically write one validated ``edges`` shard."""
        self._ensure_writable()
        return _tables.write_partition(
            df, self._table_dir("edges"), "edges", partition_key=partition_key
        )

    def write_tracks(
        self, df: pl.DataFrame | pa.Table, *, partition_key: str
    ) -> Path:
        """Atomically write one validated ``tracks`` shard."""
        self._ensure_writable()
        return _tables.write_partition(
            df, self._table_dir("tracks"), "tracks", partition_key=partition_key
        )

    def write_colonies(
        self, df: pl.DataFrame | pa.Table, *, partition_key: str
    ) -> Path:
        """Atomically write one validated ``colonies`` shard."""
        self._ensure_writable()
        return _tables.write_partition(
            df, self._table_dir("colonies"), "colonies", partition_key=partition_key
        )

    def write_colony_edges(
        self, df: pl.DataFrame | pa.Table, *, partition_key: str
    ) -> Path:
        """Atomically write one validated ``colony_edges`` shard."""
        self._ensure_writable()
        return _tables.write_partition(
            df,
            self._table_dir("colony_edges"),
            "colony_edges",
            partition_key=partition_key,
        )

    def scan_cells(self, *, with_fov_meta: bool = False) -> pl.LazyFrame:
        """Lazily scan all ``cells`` shards, optionally left-joined with ``fovs`` metadata."""
        lf = _tables.scan_table(self._table_dir("cells"))
        if with_fov_meta and self.fovs_path.is_file():
            fovs_lf = _tables.scan_table(self.fovs_path)
            # Avoid duplicate 'include' column collision with cells.include
            meta_cols = [c for c in fovs_lf.collect_schema().names() if c != "include"]
            lf = lf.join(fovs_lf.select(meta_cols), on="fov_id", how="left")
        return lf

    def read_cells(
        self,
        *,
        columns: Sequence[str] | None = None,
        fov_ids: Sequence[int] | None = None,
        with_fov_meta: bool = False,
    ) -> pl.DataFrame:
        """Read ``cells`` with optional column pruning and ``fov_id`` predicate pushdown."""
        lf = self.scan_cells(with_fov_meta=with_fov_meta)
        if fov_ids is not None:
            lf = lf.filter(pl.col("fov_id").is_in([int(x) for x in fov_ids]))
        if columns is not None:
            lf = lf.select(list(columns))
        return lf.collect()

    def scan_edges(self) -> pl.LazyFrame:
        """Lazily scan all ``edges`` shards."""
        return _tables.scan_table(self._table_dir("edges"))

    def scan_tracks(self, *, with_fov_meta: bool = False) -> pl.LazyFrame:
        """Lazily scan all ``tracks`` shards, optionally joined with ``fovs`` metadata."""
        lf = _tables.scan_table(self._table_dir("tracks"))
        if with_fov_meta and self.fovs_path.is_file():
            fovs_lf = _tables.scan_table(self.fovs_path)
            meta_cols = [c for c in fovs_lf.collect_schema().names() if c != "include"]
            lf = lf.join(fovs_lf.select(meta_cols), on="fov_id", how="left")
        return lf

    def scan_colonies(self, *, with_fov_meta: bool = False) -> pl.LazyFrame:
        """Lazily scan all ``colonies`` shards, optionally joined with ``fovs`` metadata."""
        lf = _tables.scan_table(self._table_dir("colonies"))
        if with_fov_meta and self.fovs_path.is_file():
            fovs_lf = _tables.scan_table(self.fovs_path)
            meta_cols = [c for c in fovs_lf.collect_schema().names() if c != "include"]
            lf = lf.join(fovs_lf.select(meta_cols), on="fov_id", how="left")
        return lf

    def scan_colony_edges(self) -> pl.LazyFrame:
        """Lazily scan all ``colony_edges`` shards."""
        return _tables.scan_table(self._table_dir("colony_edges"))

    def write_custom_table(self, name: str, df: pl.DataFrame | pa.Table) -> Path:
        """Write a named downstream analysis table under ``tables/custom/``."""
        self._ensure_writable()
        safe = _safe_id(name, "table name")
        return _tables.write_partition(
            df, self.tables_dir / "custom", "generic", partition_key=safe
        )

    def scan_custom_table(self, name: str) -> pl.LazyFrame:
        """Lazily scan a named custom table under ``tables/custom/``."""
        safe = _safe_id(name, "table name")
        return _tables.scan_table(self.tables_dir / "custom" / f"{safe}.parquet")

    def list_table_shards(self, kind: str) -> list[str]:
        """Return sorted shard stems for ``cells`` / ``edges`` / ``tracks``."""
        tdir = self._table_dir(kind)
        if not tdir.is_dir():
            return []
        return sorted(
            p.stem for p in tdir.glob("*.parquet") if not p.name.startswith(".tmp_")
        )

    # ------------------------------------------------------------------
    # saved pipelines
    # ------------------------------------------------------------------
    def save_pipeline(self, name: str, spec: Mapping[str, Any]) -> Path:
        """Save a pipeline JSON definition inside ``pipelines/``."""
        self._ensure_writable()
        safe = _safe_id(name, "pipeline name")
        return _atomic_write_json(self.pipelines_dir / f"{safe}.json", spec)

    def load_pipeline(self, name: str) -> dict[str, Any]:
        """Load a saved pipeline JSON definition from ``pipelines/``."""
        safe = _safe_id(name, "pipeline name")
        path = self.pipelines_dir / f"{safe}.json"
        if not path.is_file():
            raise FileNotFoundError(f"pipeline {name!r} not found in {self.pipelines_dir}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_pipelines(self) -> list[str]:
        """Return sorted names of saved pipelines in ``pipelines/``."""
        if not self.pipelines_dir.is_dir():
            return []
        return sorted(p.stem for p in self.pipelines_dir.glob("*.json"))

    def list_plugins(self) -> list[str]:
        """Return sorted directory names of project-local external plugins."""
        if not self.plugins_dir.is_dir():
            return []
        return sorted(
            p.name
            for p in self.plugins_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / "plugin.json").is_file()
        )

    def load_plugins(self):
        """Load project-local (and user-global) external plugins into ``REGISTRY``."""
        from momia3.pipeline.plugins import load_external_plugins

        return load_external_plugins(self._root)

    # ------------------------------------------------------------------
    # summary / repr
    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """JSON-serializable overview for CLI, GUI, and Agent inspection."""
        fov_df = self.fovs
        return {
            "name": self.name,
            "root": str(self._root),
            "schema_version": self._manifest.get("schema_version"),
            "pixel_microns": self.pixel_microns,
            "time_interval_s": self.time_interval_s,
            "channels": list(self.channels),
            "channel_roles": self.channel_roles,
            "raw_roots": {k: str(v) for k, v in self.raw_roots.items()},
            "n_fovs": int(fov_df.height),
            "n_labeled_fovs": len(self.labeled_fov_ids),
            "calibrations": self.list_calibrations(),
            "table_shards": {
                kind: len(self.list_table_shards(kind))
                for kind in ("cells", "edges", "tracks", "colonies", "colony_edges")
            },
            "pipelines": self.list_pipelines(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Project(name={self.name!r}, root={str(self._root)!r}, "
            f"n_fovs={self.fovs.height}, channels={self.channels})"
        )
