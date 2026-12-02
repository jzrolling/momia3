"""Lazy multi-format image loading for momia3.

Default built-in support covers TIFF / OME-TIFF (``.tif``, ``.tiff``,
``.ome.tif``, ``.ome.tiff`` via :mod:`tifffile`) and OME-Zarr / ``ExperimentStore``
directories (``.zarr``, ``.ome.zarr`` via :mod:`zarr`), returning lazy Dask/Zarr
per-channel views alongside physical pixel size and multi-scene/FOV metadata.

When ``bioio`` (and its format plugins such as ``bioio-nd2``, ``bioio-czi``,
``bioio-lif``) is installed, proprietary microscopy containers (``.nd2``,
``.czi``, ``.lif``, ``.dv``, ``.oir``, ``.lsm``, ``.vsi``, ``.ims``, ``.sld``)
open through the exact same lazy :func:`open_image` API without requiring a JVM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree

import numpy as np
import zarr

DEFAULT_LUTS = ("gray", "green", "magenta", "cyan", "yellow", "red", "blue")
TIFF_SUFFIXES = (".tif", ".tiff", ".ome.tif", ".ome.tiff")
BIOIO_SUFFIXES = (
    ".nd2",
    ".czi",
    ".lif",
    ".oir",
    ".vsi",
    ".dv",
    ".r3d",
    ".ims",
    ".sld",
    ".sldy",
    ".mvd2",
    ".lsm",
)

__all__ = [
    "BIOIO_SUFFIXES",
    "ChannelData",
    "DEFAULT_LUTS",
    "LoadedImage",
    "SceneMeta",
    "TIFF_SUFFIXES",
    "bioio_available",
    "inspect_scenes",
    "is_supported",
    "list_scenes",
    "open_image",
    "scene_thumbnail",
    "supported_suffixes",
]

_UNIT_TO_UM: dict[str, float] = {
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "nm": 1e-3,
    "nanometer": 1e-3,
    "mm": 1e3,
    "millimeter": 1e3,
    "cm": 1e4,
    "m": 1e6,
}


@dataclass
class ChannelData:
    data: Any
    name: str
    lut: str = "gray"
    contrast_limits: tuple[float, float] | None = None


@dataclass(frozen=True)
class SceneMeta:
    """Spatial and label metadata for one scene / series / FOV in a container."""

    index: int
    name: str
    x_um: float | None = None
    y_um: float | None = None
    z_um: float | None = None
    well: str | None = None


@dataclass
class LoadedImage:
    path: Path
    axes: str
    channels: list[ChannelData]
    source: str
    scale: tuple[float, ...] | None = None
    keepalive: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    pixel_microns: float | None = None
    time_interval_s: float | None = None
    scenes: tuple[str, ...] = ()
    scene_index: int = 0
    backend: str = "native"
    scene_metas: tuple[SceneMeta, ...] = ()


def bioio_available() -> bool:
    """Return True when ``bioio.BioImage`` can be imported."""
    try:
        import importlib.util

        return importlib.util.find_spec("bioio") is not None
    except Exception:
        return False


def supported_suffixes(include_bioio: bool | None = None) -> tuple[str, ...]:
    """Return recognized image file suffixes."""
    use_bioio = bioio_available() if include_bioio is None else bool(include_bioio)
    if use_bioio:
        return TIFF_SUFFIXES + BIOIO_SUFFIXES
    return TIFF_SUFFIXES


def _has_suffix(path: Path, suffixes: tuple[str, ...]) -> bool:
    name = path.name.lower()
    return any(name.endswith(sfx) for sfx in suffixes)


def is_supported(path: str | Path, *, allow_bioio: bool | None = None) -> bool:
    """Return True if *path* is an OME-Zarr store or a supported image file."""
    p = Path(path)
    if p.is_dir():
        return p.name.lower().endswith(".zarr") and any(
            (p / name).exists() for name in ("zarr.json", ".zgroup", ".zattrs")
        )
    if _has_suffix(p, TIFF_SUFFIXES):
        return True
    use_bioio = bioio_available() if allow_bioio is None else bool(allow_bioio)
    if use_bioio and _has_suffix(p, BIOIO_SUFFIXES):
        return True
    return False


def inspect_scenes(
    path: str | Path,
    *,
    backend: Literal["auto", "native", "bioio"] = "auto",
) -> tuple[SceneMeta, ...]:
    """Inspect scenes / FOVs and optional stage coordinates without decoding pixels."""
    p = Path(path)
    if p.is_dir():
        group = zarr.open_group(str(p), mode="r")
        fovs = _zarr_fov_keys(group)
        if fovs:
            return _zarr_scene_metas(group, fovs)
        return (SceneMeta(index=0, name="FOV 0"),)

    if backend == "bioio" or (_has_suffix(p, BIOIO_SUFFIXES) and backend == "auto"):
        bioimg = _import_bioimage(p)
        scenes = tuple(str(s) for s in getattr(bioimg, "scenes", ())) or ("Scene 0",)
        return _bioio_scene_metas(bioimg, scenes)

    if _has_suffix(p, TIFF_SUFFIXES):
        import tifffile

        with tifffile.TiffFile(str(p)) as tif:
            return _tiff_scene_metas(tif)

    raise ValueError(f"unsupported image: {p}")


def list_scenes(
    path: str | Path,
    *,
    backend: Literal["auto", "native", "bioio"] = "auto",
) -> tuple[str, ...]:
    """Inspect available scenes / series / FOV names without reading pixel buffers."""
    return tuple(m.name for m in inspect_scenes(path, backend=backend))


def scene_thumbnail(
    path: str | Path,
    *,
    scene: int | str = 0,
    channel: int = 0,
    max_size: int = 96,
    backend: Literal["auto", "native", "bioio"] = "auto",
) -> np.ndarray:
    """Read a coarse strided 2D uint8 thumbnail for one scene without full-stack loading."""
    loaded = open_image(path, scene=scene, backend=backend)
    if not loaded.channels:
        return np.zeros((max(16, int(max_size)), max(16, int(max_size))), dtype=np.uint8)
    ch_idx = max(0, min(int(channel), len(loaded.channels) - 1))
    arr = loaded.channels[ch_idx].data
    shape = tuple(int(v) for v in arr.shape)
    if len(shape) < 2 or shape[-2] == 0 or shape[-1] == 0:
        return np.zeros((16, 16), dtype=np.uint8)
    step = max(1, max(shape[-2], shape[-1]) // max(8, int(max_size)))
    sel = tuple(0 for _ in range(len(shape) - 2)) + (
        slice(0, shape[-2], step),
        slice(0, shape[-1], step),
    )
    plane = np.asarray(arr[sel], dtype=np.float32)
    finite = plane[np.isfinite(plane)]
    if finite.size == 0:
        return np.zeros(plane.shape, dtype=np.uint8)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.5))
    if hi <= lo:
        return np.zeros(plane.shape, dtype=np.uint8)
    norm = np.clip((np.nan_to_num(plane, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def open_image(
    path: str | Path,
    *,
    scene: int | str = 0,
    backend: Literal["auto", "native", "bioio"] = "auto",
) -> LoadedImage:
    """Open an image stack or OME-Zarr store lazily with rich microscopy metadata.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.tif`` / ``.tiff`` / ``.ome.tif`` / ``.ome.tiff`` file, ``.zarr`` /
        ``.ome.zarr`` directory, or any ``bioio``-supported microscopy file.
    scene : int or str, default 0
        Scene / series / FOV index (or exact scene name) to open.
    backend : {"auto", "native", "bioio"}, default "auto"
        ``"auto"`` prefers native ``tifffile``/``zarr`` for TIFF and OME-Zarr
        (falling back to ``bioio`` on unreadable vendor TIFFs when installed)
        and routes proprietary vendor formats directly to ``bioio``.
    """
    p = Path(path)
    if p.is_dir():
        return _open_zarr(p, scene=scene)

    use_bioio_only = backend == "bioio" or (
        backend == "auto" and _has_suffix(p, BIOIO_SUFFIXES)
    )
    if use_bioio_only:
        return _open_with_bioio(p, scene=scene)

    if _has_suffix(p, TIFF_SUFFIXES):
        try:
            return _open_tiff(p, scene=scene)
        except Exception:
            if backend == "auto" and bioio_available():
                return _open_with_bioio(p, scene=scene)
            raise

    if backend == "auto" and bioio_available():
        return _open_with_bioio(p, scene=scene)

    raise ValueError(
        f"unsupported image format: {p.name}. Built-in formats cover .tif/.tiff/.ome.tif "
        "and .zarr/.ome.zarr; install optional 'bioio' + format plugins for vendor files."
    )


def _resolve_scene_index(scene: int | str, scenes: tuple[str, ...]) -> int:
    if isinstance(scene, str):
        if scene in scenes:
            return scenes.index(scene)
        raise ValueError(f"unknown scene {scene!r}; available: {scenes}")
    idx = int(scene)
    if scenes and not (0 <= idx < len(scenes)):
        raise IndexError(f"scene index {idx} out of range (0..{len(scenes) - 1})")
    return max(0, idx)


def _zarr_fov_keys(group: Any) -> list[str]:
    try:
        keys = [str(k) for k in group.group_keys()]
    except Exception:
        try:
            keys = [str(k) for k in group.keys()]
        except Exception:
            return []
    fovs = [k for k in keys if k.startswith("fov_") and hasattr(group[k], "get") and "images" in group[k]]
    if not fovs:
        fovs = [k for k in keys if k.startswith("fov_")]
    return sorted(fovs, key=lambda name: (int(name.split("_")[1]) if name.split("_")[1].isdigit() else 0, name))


def _open_zarr(path: Path, *, scene: int | str = 0) -> LoadedImage:
    group = zarr.open_group(str(path), mode="r")
    attrs = dict(group.attrs)

    # ExperimentStore layout: root/fov_{id}/images/{channel} -> (t, y, x)
    fov_keys = _zarr_fov_keys(group)
    if fov_keys:
        scenes = tuple(fov_keys)
        scene_metas = _zarr_scene_metas(group, fov_keys)
        scene_idx = _resolve_scene_index(scene, scenes)
        fov_name = scenes[scene_idx]
        fov_grp = group[fov_name]
        images_grp = fov_grp["images"] if "images" in fov_grp else fov_grp

        declared_channels = list(attrs.get("channels") or [])
        try:
            present = [str(k) for k in images_grp.array_keys()]
        except Exception:
            present = [str(k) for k in images_grp.keys()]
        ch_names = [c for c in declared_channels if c in present] + [
            c for c in present if c not in declared_channels
        ]
        channels: list[ChannelData] = []
        sample_axes: tuple[str, ...] = ("T", "Y", "X")
        for idx, ch_name in enumerate(ch_names):
            arr = images_grp[ch_name]
            lazy = _as_lazy(arr)
            if idx == 0:
                sample_axes = ("Y", "X") if lazy.ndim == 2 else ("T", "Y", "X")
            lut = _default_lut(ch_name, idx)
            channels.append(ChannelData(lazy, ch_name, lut, _estimate_limits(lazy)))

        px_um = _to_float_or_none(attrs.get("pixel_microns"))
        dt_s = _to_float_or_none(attrs.get("time_interval_s"))
        scale = (1.0, px_um, px_um) if (px_um is not None and len(sample_axes) == 3) else ((px_um, px_um) if px_um is not None else None)
        return LoadedImage(
            path=path,
            axes=sample_axes,
            channels=channels,
            source="experiment-zarr",
            scale=scale,
            keepalive=group,
            metadata={"fov": fov_name, **attrs},
            pixel_microns=px_um,
            time_interval_s=dt_s,
            scenes=scenes,
            scene_index=scene_idx,
            backend="native",
            scene_metas=scene_metas,
        )

    # Generic OME-Zarr / NGFF multiscales
    array, axes, px_um = _find_multiscale(group, attrs)
    if axes is None:
        axes = tuple(attrs.get("_ARRAY_DIMENSIONS", ())) or _infer_axes(array.shape)
    axes_norm = _normalise_axes(axes, array.ndim)
    names = _omero_names(attrs, _channel_count(array.shape, axes_norm))
    loaded = _make_loaded(
        path,
        array,
        axes_norm,
        names=names,
        source="ome-zarr",
        keepalive=group,
        pixel_microns=px_um,
        scenes=("FOV 0",),
        scene_index=0,
        backend="native",
    )
    return loaded


def _open_tiff(path: Path, *, scene: int | str = 0) -> LoadedImage:
    import tifffile

    tif = tifffile.TiffFile(str(path))
    scene_metas = _tiff_scene_metas(tif)
    scenes = tuple(m.name for m in scene_metas)
    scene_idx = _resolve_scene_index(scene, scenes)
    series = tif.series[scene_idx]
    axes = _normalise_axes(tuple(series.axes or _infer_axes(series.shape)), series.ndim)
    keepalive: Any = tif
    from_tiff = False
    try:
        store = tif.aszarr(series=scene_idx)
        array = zarr.open(store, mode="r")
        keepalive = (tif, store)
        from_tiff = True
    except Exception:
        array = series.asarray()

    n_ch = _channel_count(array.shape, axes)
    names = _tiff_names(tif, n_ch, scene_index=scene_idx)
    px_um, dt_s, z_um = _tiff_physical_metadata(tif, scene_index=scene_idx)
    loaded = _make_loaded(
        path,
        array,
        axes,
        names=names,
        source="ome-tiff" if tif.is_ome else "tiff",
        keepalive=keepalive,
        pixel_microns=px_um,
        z_microns=z_um,
        time_interval_s=dt_s,
        scenes=scenes,
        scene_index=scene_idx,
        backend="native",
        scene_metas=scene_metas,
    )
    loaded.metadata["lazy"] = from_tiff
    return loaded


def _import_bioimage(path: Path) -> Any:
    try:
        from bioio import BioImage
    except ImportError as exc:  # pragma: no cover - tested via mock when uninstalled
        raise ImportError(
            f"Opening {path.name!r} requires optional 'bioio' and a matching format plugin "
            "(e.g. `pip install momia3[bioio-formats]` or `pip install bioio bioio-nd2 bioio-czi bioio-lif`)."
        ) from exc
    return BioImage(path)


def _open_with_bioio(path: Path, *, scene: int | str = 0) -> LoadedImage:
    bioimg = _import_bioimage(path)
    scenes = tuple(str(s) for s in getattr(bioimg, "scenes", ())) or ("Scene 0",)
    scene_metas = _bioio_scene_metas(bioimg, scenes)
    scene_idx = _resolve_scene_index(scene, scenes)
    if getattr(bioimg, "scenes", None) and hasattr(bioimg, "set_scene"):
        bioimg.set_scene(scene_idx)

    # Prefer lazy dask view preserving native dims; normalize into standard axes.
    dask_arr = getattr(bioimg, "dask_data", None)
    dims_obj = getattr(bioimg, "dims", None)
    raw_order = getattr(dims_obj, "order", None) if dims_obj is not None else None
    if dask_arr is None or not raw_order:
        dask_arr = bioimg.get_image_dask_data("TCZYX")
        raw_order = "TCZYX"
    axes = _normalise_axes(tuple(str(ax) for ax in raw_order), len(dask_arr.shape))
    n_ch = _channel_count(tuple(dask_arr.shape), axes)
    raw_names = list(getattr(bioimg, "channel_names", ()) or ())
    names = [str(raw_names[i]) for i in range(min(n_ch, len(raw_names)))]
    while len(names) < n_ch:
        names.append(f"Channel {len(names) + 1}")

    pps = getattr(bioimg, "physical_pixel_sizes", None)
    px_um = _to_float_or_none(getattr(pps, "X", None))
    z_um = _to_float_or_none(getattr(pps, "Z", None))
    dt_s = _to_float_or_none(getattr(bioimg, "time_interval", None))

    return _make_loaded(
        path,
        dask_arr,
        axes,
        names=names,
        source=f"bioio:{path.suffix.lstrip('.').lower() or 'image'}",
        keepalive=bioimg,
        pixel_microns=px_um,
        z_microns=z_um,
        time_interval_s=dt_s,
        scenes=scenes,
        scene_index=scene_idx,
        backend="bioio",
        scene_metas=scene_metas,
    )


def _find_multiscale(
    group: Any, attrs: dict[str, Any]
) -> tuple[Any, tuple[str, ...] | None, float | None]:
    multiscales = attrs.get("multiscales") or []
    px_um: float | None = None
    if multiscales:
        meta = multiscales[0]
        datasets = meta.get("datasets") or []
        if datasets:
            ds0 = datasets[0]
            node = group
            for part in str(ds0.get("path", "")).split("/"):
                if part:
                    node = node[part]
            axes_spec = meta.get("axes") or ()
            axes = []
            for axis in axes_spec:
                axes.append(str(axis.get("name", "")) if isinstance(axis, dict) else str(axis))
            for tr in ds0.get("coordinateTransformations") or ():
                if isinstance(tr, dict) and tr.get("type") == "scale":
                    scales = tr.get("scale") or []
                    if scales:
                        px_um = _to_float_or_none(scales[-1])
                        break
            return node, tuple(axes) if all(axes) else None, px_um
    candidates = []
    try:
        keys = list(group.array_keys())
    except Exception:
        keys = []
    for key in keys:
        try:
            array = group[key]
            candidates.append(array)
        except Exception:
            continue
    if not candidates:
        for key in group.keys():
            try:
                node = group[key]
                if hasattr(node, "shape"):
                    candidates.append(node)
            except Exception:
                continue
    if not candidates:
        raise ValueError("no array found in zarr group")
    array = max(candidates, key=lambda item: (item.ndim, np.prod(item.shape)))
    return array, tuple(array.attrs.get("_ARRAY_DIMENSIONS", ())) or None, None


def _default_lut(channel_name: str, index: int) -> str:
    lower = channel_name.lower()
    if any(tok in lower for tok in ("phase", "bf", "bright", "dic", "trans")):
        return "gray"
    if any(tok in lower for tok in ("gfp", "fitc", "green", "488")):
        return "green"
    if any(tok in lower for tok in ("mcherry", "rfp", "txred", "tritc", "red", "561", "594")):
        return "magenta"
    if any(tok in lower for tok in ("dapi", "hoechst", "cfp", "blue", "405")):
        return "cyan"
    if any(tok in lower for tok in ("yfp", "venus", "yellow", "514")):
        return "yellow"
    return DEFAULT_LUTS[index % len(DEFAULT_LUTS)]


def _compute_spatial_scale(
    out_axes: tuple[str, ...],
    px_um: float | None,
    z_um: float | None = None,
) -> tuple[float, ...] | None:
    if px_um is None:
        return None
    scale: list[float] = []
    for ax in out_axes:
        if ax in ("Y", "X"):
            scale.append(float(px_um))
        elif ax == "Z" and z_um is not None:
            scale.append(float(z_um))
        else:
            scale.append(1.0)
    return tuple(scale)


def _make_loaded(
    path: Path,
    array: Any,
    axes: tuple[str, ...],
    names: list[str],
    source: str,
    keepalive: Any = None,
    *,
    pixel_microns: float | None = None,
    z_microns: float | None = None,
    time_interval_s: float | None = None,
    scenes: tuple[str, ...] = (),
    scene_index: int = 0,
    backend: str = "native",
    scene_metas: tuple[SceneMeta, ...] = (),
) -> LoadedImage:
    axes = _normalise_axes(axes, array.ndim)
    try:
        channel_axis = axes.index("C")
    except ValueError:
        channel_axis = None
    channels: list[ChannelData] = []
    out_axes = axes
    lazy = _as_lazy(array)
    if channel_axis is None:
        name = names[0] if names else "Channel 1"
        channels.append(
            ChannelData(lazy, name, _default_lut(name, 0), _estimate_limits(lazy))
        )
    else:
        out_axes = axes[:channel_axis] + axes[channel_axis + 1 :]
        import dask.array as da

        for index in range(array.shape[channel_axis]):
            view = da.take(lazy, index, axis=channel_axis)
            name = names[index] if index < len(names) else f"Channel {index + 1}"
            channels.append(
                ChannelData(view, name, _default_lut(name, index), _estimate_limits(view))
            )
    scale = _compute_spatial_scale(out_axes, pixel_microns, z_microns)
    return LoadedImage(
        path=path,
        axes=out_axes,
        channels=channels,
        source=source,
        scale=scale,
        keepalive=keepalive,
        pixel_microns=pixel_microns,
        time_interval_s=time_interval_s,
        scenes=scenes,
        scene_index=scene_index,
        backend=backend,
        scene_metas=scene_metas,
    )


def _as_lazy(array: Any):
    if array.__class__.__module__.startswith("dask"):
        return array
    try:
        import dask.array as da

        chunks = getattr(array, "chunks", None)
        return da.from_array(array, chunks=chunks, name=f"momia3-{id(array)}")
    except Exception:
        return array


def _estimate_limits(array: Any) -> tuple[float, float] | None:
    try:
        shape = tuple(int(v) for v in array.shape)
        if len(shape) < 2:
            return None
        selector = tuple(
            0 if i < len(shape) - 2 else slice(0, min(512, shape[i]))
            for i in range(len(shape))
        )
        sample = np.asarray(array[selector])
        if not sample.size:
            return None
        lo, hi = np.percentile(sample, (0.5, 99.5))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return None
        return float(lo), float(hi)
    except Exception:
        return None


def _normalise_axes(axes: tuple[Any, ...], ndim: int) -> tuple[str, ...]:
    normalised = tuple(str(axis).upper() for axis in axes if str(axis))
    if len(normalised) != ndim:
        return _infer_axes(tuple(0 for _ in range(ndim)))
    return normalised


def _infer_axes(shape: tuple[int, ...]) -> tuple[str, ...]:
    ndim = len(shape)
    if ndim == 2:
        return ("Y", "X")
    if ndim == 3:
        return ("C", "Y", "X") if shape[0] <= 16 else ("Z", "Y", "X")
    if ndim == 4:
        return ("C", "Z", "Y", "X") if shape[0] <= 16 else ("T", "C", "Y", "X")
    if ndim == 5:
        return ("T", "C", "Z", "Y", "X")
    return tuple(f"D{i}" for i in range(ndim - 2)) + ("Y", "X")


def _channel_count(shape: tuple[int, ...], axes: tuple[str, ...]) -> int:
    try:
        return int(shape[axes.index("C")])
    except ValueError:
        return 1


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        return f if np.isfinite(f) and f > 0 else None
    except (TypeError, ValueError):
        return None


def _extract_well_tag(label: str) -> str | None:
    match = re.search(r"(?:^|[_\-\s])(?:Well[_\s]?)?([A-Ha-h](?:0?[1-9]|1[0-2]))(?:$|[_\-\s])", label)
    if match:
        return match.group(1).upper()
    return None


def _signed_um(value: Any, unit: Any = "µm") -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    u = str(unit or "µm").strip()
    factor = _UNIT_TO_UM.get(u, _UNIT_TO_UM.get(u.lower(), 1.0))
    return f * factor


def _zarr_scene_metas(group: Any, fovs: list[str]) -> tuple[SceneMeta, ...]:
    metas: list[SceneMeta] = []
    for idx, fov_name in enumerate(fovs):
        try:
            fattrs = dict(group[fov_name].attrs)
        except Exception:
            fattrs = {}
        x_um = _signed_um(fattrs.get("x_um", fattrs.get("position_x_um")))
        y_um = _signed_um(fattrs.get("y_um", fattrs.get("position_y_um")))
        z_um = _signed_um(fattrs.get("z_um", fattrs.get("position_z_um")))
        well = fattrs.get("well") or _extract_well_tag(fov_name)
        metas.append(
            SceneMeta(
                index=idx,
                name=str(fov_name),
                x_um=x_um,
                y_um=y_um,
                z_um=z_um,
                well=str(well) if well else None,
            )
        )
    return tuple(metas)


def _bioio_scene_metas(bioimg: Any, scenes: tuple[str, ...]) -> tuple[SceneMeta, ...]:
    coords = getattr(bioimg, "stage_positions", None) or ()
    metas: list[SceneMeta] = []
    for idx, name in enumerate(scenes):
        x_um = y_um = z_um = None
        if idx < len(coords) and isinstance(coords[idx], (tuple, list)):
            entry = coords[idx]
            x_um = _signed_um(entry[0]) if len(entry) >= 1 else None
            y_um = _signed_um(entry[1]) if len(entry) >= 2 else None
            z_um = _signed_um(entry[2]) if len(entry) >= 3 else None
        metas.append(SceneMeta(index=idx, name=name, x_um=x_um, y_um=y_um, z_um=z_um, well=_extract_well_tag(name)))
    return tuple(metas)


def _tiff_scene_metas(tif: Any) -> tuple[SceneMeta, ...]:
    count = max(1, len(getattr(tif, "series", ())))
    ome_metas: list[SceneMeta] = []
    if getattr(tif, "ome_metadata", None):
        try:
            root = ElementTree.fromstring(tif.ome_metadata)
            images = [el for el in root.iter() if el.tag.rsplit("}", 1)[-1] == "Image"]
            for idx, img_el in enumerate(images):
                name = img_el.attrib.get("Name") or img_el.attrib.get("ID") or f"Series {idx}"
                x_um = y_um = z_um = None
                for el in img_el.iter():
                    tag = el.tag.rsplit("}", 1)[-1]
                    if tag == "Plane":
                        x_um = _signed_um(el.attrib.get("PositionX"), el.attrib.get("PositionXUnit", "µm"))
                        y_um = _signed_um(el.attrib.get("PositionY"), el.attrib.get("PositionYUnit", "µm"))
                        z_um = _signed_um(el.attrib.get("PositionZ"), el.attrib.get("PositionZUnit", "µm"))
                        if x_um is not None or y_um is not None:
                            break
                    elif tag == "StageLabel" and x_um is None and y_um is None:
                        x_um = _signed_um(el.attrib.get("X"), el.attrib.get("XUnit", "µm"))
                        y_um = _signed_um(el.attrib.get("Y"), el.attrib.get("YUnit", "µm"))
                        z_um = _signed_um(el.attrib.get("Z"), el.attrib.get("ZUnit", "µm"))
                ome_metas.append(
                    SceneMeta(
                        index=idx,
                        name=name,
                        x_um=x_um,
                        y_um=y_um,
                        z_um=z_um,
                        well=_extract_well_tag(name),
                    )
                )
        except Exception:
            ome_metas = []

    metas: list[SceneMeta] = []
    for idx in range(count):
        if idx < len(ome_metas):
            metas.append(ome_metas[idx])
        else:
            s = tif.series[idx]
            sname = getattr(s, "name", None)
            nm = str(sname) if sname else f"Series {idx}"
            metas.append(SceneMeta(index=idx, name=nm, well=_extract_well_tag(nm)))
    return tuple(metas)


def _tiff_series_names(tif: Any) -> tuple[str, ...]:
    return tuple(m.name for m in _tiff_scene_metas(tif))


def _tiff_names(tif: Any, count: int, *, scene_index: int = 0) -> list[str]:
    names: list[str] = []
    if getattr(tif, "ome_metadata", None):
        try:
            root = ElementTree.fromstring(tif.ome_metadata)
            images = [el for el in root.iter() if el.tag.rsplit("}", 1)[-1] == "Image"]
            target_root = images[scene_index] if scene_index < len(images) else root
            for element in target_root.iter():
                if element.tag.rsplit("}", 1)[-1] != "Channel":
                    continue
                name = element.attrib.get("Name") or element.attrib.get("ID")
                if name:
                    names.append(name)
        except Exception:
            names = []
    if not names and getattr(tif, "imagej_metadata", None):
        labels = tif.imagej_metadata.get("Labels")
        if isinstance(labels, (list, tuple)) and len(labels) >= count:
            names = [str(lb).strip() or f"Channel {i + 1}" for i, lb in enumerate(labels[:count])]
    return names[:count] if len(names) >= count else [f"Channel {i + 1}" for i in range(count)]


def _tiff_physical_metadata(
    tif: Any, *, scene_index: int = 0
) -> tuple[float | None, float | None, float | None]:
    """Return ``(pixel_microns, time_interval_s, z_microns)`` from OME-XML or TIFF tags."""
    px_um: float | None = None
    dt_s: float | None = None
    z_um: float | None = None
    if getattr(tif, "ome_metadata", None):
        try:
            root = ElementTree.fromstring(tif.ome_metadata)
            images = [el for el in root.iter() if el.tag.rsplit("}", 1)[-1] == "Image"]
            target_root = images[scene_index] if scene_index < len(images) else root
            for el in target_root.iter():
                if el.tag.rsplit("}", 1)[-1] == "Pixels":
                    raw_px = _to_float_or_none(el.attrib.get("PhysicalSizeX"))
                    if raw_px is not None:
                        unit = str(el.attrib.get("PhysicalSizeXUnit", "µm")).strip()
                        px_um = raw_px * _UNIT_TO_UM.get(unit, _UNIT_TO_UM.get(unit.lower(), 1.0))
                    raw_z = _to_float_or_none(el.attrib.get("PhysicalSizeZ"))
                    if raw_z is not None:
                        z_unit = str(el.attrib.get("PhysicalSizeZUnit", "µm")).strip()
                        z_um = raw_z * _UNIT_TO_UM.get(z_unit, _UNIT_TO_UM.get(z_unit.lower(), 1.0))
                    dt_s = _to_float_or_none(el.attrib.get("TimeIncrement"))
                    break
        except Exception:
            pass

    if px_um is None and getattr(tif, "imagej_metadata", None):
        ij = tif.imagej_metadata
        z_um = z_um or _to_float_or_none(ij.get("spacing"))
        dt_s = dt_s or _to_float_or_none(ij.get("finterval"))
        unit = str(ij.get("unit", "")).strip().lower()
        if unit in _UNIT_TO_UM and getattr(tif, "pages", None):
            try:
                page0 = tif.pages[0]
                xres = page0.tags.get("XResolution")
                if xres is not None:
                    num, den = xres.value
                    px_per_unit = float(num) / max(1e-12, float(den))
                    if px_per_unit > 0:
                        px_um = (1.0 / px_per_unit) * _UNIT_TO_UM[unit]
            except Exception:
                pass
    return px_um, dt_s, z_um


def _omero_names(attrs: dict[str, Any], count: int) -> list[str]:
    omero = attrs.get("omero") or {}
    channels = omero.get("channels") or []
    names = [str(item.get("label") or item.get("name") or f"Channel {i + 1}") for i, item in enumerate(channels)]
    return names or [f"Channel {i + 1}" for i in range(count)]
