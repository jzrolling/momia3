"""OME-Zarr experiment store (ARCHITECTURE.md §2.2).

On-disk layout::

    experiment.zarr/
    ├── fov_{id}/
    │   ├── images/{channel}   # (t, y, x), chunks (1, 512, 512)
    │   ├── labels             # (t, y, x) uint32 instance segmentation
    │   └── prob               # (t, c, y, x) float16 AI probability maps (optional)
    └── .zattrs / zarr.json    # pixel_microns, channels, time interval, provenance

All reads are lazy: array handles are returned as :class:`zarr.Array` and
frame access slices a single time point (one chunk row), never the whole
stack.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import zarr

logger = logging.getLogger(__name__)

CHUNK_Y: int = 512
CHUNK_X: int = 512
LABEL_ZSTD_LEVEL: int = 5

__all__ = [
    "ExperimentStore",
    "CHUNK_Y",
    "CHUNK_X",
    "CHANNEL_ROLES",
    "LABEL_ZSTD_LEVEL",
]


def _label_compressors(level: int = LABEL_ZSTD_LEVEL) -> tuple[Any, ...]:
    """Return Zarr v3 Zstd compressors tuned for 2D integer label maps.

    Plain Zstd without bitshuffle preserves spatial label runs and compresses
    typical bacterial segmentation masks ~3x smaller than Blosc+bitshuffle.
    """
    return (zarr.codecs.ZstdCodec(level=int(level)),)


def _normalize_layer_name(layer: str | None) -> str | None:
    if layer is None:
        return None
    clean = str(layer).strip().replace("/", "_")
    if not clean or clean == "default":
        return None
    return clean


def quantize_int16(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Quantize a float array into ``int16`` with symmetric range + ``(scale, offset)``."""
    data = np.asarray(arr, dtype=np.float32)
    if data.size == 0:
        return np.zeros(data.shape, dtype=np.int16), 1.0, 0.0
    finite = np.isfinite(data)
    if not np.any(finite):
        return np.zeros(data.shape, dtype=np.int16), 1.0, 0.0
    lo = float(np.min(data[finite]))
    hi = float(np.max(data[finite]))
    span = hi - lo
    scale = (span / 65534.0) if span > 1e-12 else 1.0
    offset = 0.5 * (hi + lo)
    q = np.clip(np.round((np.where(finite, data, offset) - offset) / scale), -32767.0, 32767.0)
    return q.astype(np.int16), float(scale), float(offset)


def dequantize_int16(q: np.ndarray, scale: float, offset: float) -> np.ndarray:
    """Dequantize an ``int16`` field array back to ``float32``."""
    return (np.asarray(q, dtype=np.float32) * float(scale) + float(offset)).astype(
        np.float32, copy=False
    )


def _select_label_dtype(labels: np.ndarray, adaptive_dtype: bool) -> np.dtype[Any]:
    """Pick uint16 when all labels fit (<= 65535) and adaptive_dtype is enabled."""
    if not adaptive_dtype:
        return np.dtype(np.uint32)
    if labels.size == 0 or int(labels.max()) <= 65535:
        return np.dtype(np.uint16)
    return np.dtype(np.uint32)

CHANNEL_ROLES: tuple[str, ...] = (
    "brightfield",
    "fluorescence",
    "mask",
    "label",
    "other",
)


class ExperimentStore:
    """Handle on one ``experiment.zarr`` directory.

    Parameters
    ----------
    root : zarr.Group
        Opened root group.
    path : pathlib.Path or None
        Filesystem path of the store (informational).

    Notes
    -----
    Use :meth:`create` or :meth:`open` rather than constructing directly.
    """

    def __init__(self, root: zarr.Group, path: Path | None = None) -> None:
        self._root = root
        self._path = Path(path) if path is not None else None

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        pixel_microns: float,
        channels: list[str] | tuple[str, ...],
        time_interval_s: float | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> ExperimentStore:
        """Create a new (empty) experiment store, overwriting any existing one.

        Parameters
        ----------
        path : str or pathlib.Path
            Target ``experiment.zarr`` directory.
        pixel_microns : float
            Physical pixel size in microns.
        channels : list of str
            Channel names (e.g. ``["phase", "gfp"]``).
        time_interval_s : float, optional
            Time interval between frames in seconds.
        provenance : dict, optional
            Free-form provenance record stored in root attrs.

        Returns
        -------
        ExperimentStore
            Store handle opened in append mode.
        """
        path = Path(path)
        root = zarr.open_group(str(path), mode="w")
        root.attrs["pixel_microns"] = float(pixel_microns)
        root.attrs["channels"] = [str(c) for c in channels]
        if time_interval_s is not None:
            root.attrs["time_interval_s"] = float(time_interval_s)
        if provenance is not None:
            root.attrs["provenance"] = provenance
        logger.info("created experiment store at %s", path)
        return cls(root, path)

    @classmethod
    def open(cls, path: str | Path, mode: str = "a") -> ExperimentStore:
        """Open an existing experiment store.

        Parameters
        ----------
        path : str or pathlib.Path
            Existing ``experiment.zarr`` directory.
        mode : str
            Zarr open mode: ``"r"`` read-only, ``"a"`` read/write (default).

        Returns
        -------
        ExperimentStore
        """
        path = Path(path)
        return cls(zarr.open_group(str(path), mode=mode), path)

    # ------------------------------------------------------------------
    # basic properties
    # ------------------------------------------------------------------
    @property
    def path(self) -> Path | None:
        """Filesystem path of the store, if known."""
        return self._path

    @property
    def root(self) -> zarr.Group:
        """Underlying zarr root group."""
        return self._root

    @property
    def attrs(self) -> Any:
        """Mutable mapping of root attributes."""
        return self._root.attrs

    @property
    def pixel_microns(self) -> float:
        """Physical pixel size in microns."""
        return float(self._root.attrs["pixel_microns"])

    @property
    def channels(self) -> tuple[str, ...]:
        """Registered channel names."""
        return tuple(self._root.attrs.get("channels", ()))

    @property
    def time_interval_s(self) -> float | None:
        """Time interval between frames in seconds, if recorded."""
        value = self._root.attrs.get("time_interval_s")
        return None if value is None else float(value)

    @property
    def fov_ids(self) -> tuple[int, ...]:
        """Sorted ids of all ``fov_{id}`` groups present in the store."""
        ids: list[int] = []
        if self.path is not None and self.path.is_dir():
            try:
                with os.scandir(self.path) as it:
                    for entry in it:
                        name = entry.name
                        if name.startswith("fov_") and entry.is_dir():
                            try:
                                ids.append(int(name[len("fov_") :]))
                            except ValueError:
                                logger.debug("ignoring non-fov member %r", name)
                return tuple(sorted(ids))
            except OSError:
                ids.clear()
        for name in self._root.keys():
            if name.startswith("fov_"):
                try:
                    ids.append(int(name[len("fov_") :]))
                except ValueError:
                    logger.debug("ignoring non-fov member %r", name)
        return tuple(sorted(ids))

    # ------------------------------------------------------------------
    # channel roles (semantic typing for segmentation-source selection)
    # ------------------------------------------------------------------
    @property
    def channel_roles(self) -> dict[str, str]:
        """Mapping of channel name to semantic role.

        Roles are one of :data:`CHANNEL_ROLES`; channels without an entry
        are untyped. Stored in root attrs under ``channel_roles``.
        """
        return dict(self._root.attrs.get("channel_roles", {}))

    def set_channel_role(self, channel: str, role: str | None) -> None:
        """Assign (or clear, with ``None``) the semantic role of a channel."""
        if channel not in self.channels:
            raise KeyError(f"unknown channel {channel!r}")
        roles = self.channel_roles
        if role is None:
            roles.pop(channel, None)
        else:
            if role not in CHANNEL_ROLES:
                raise ValueError(
                    f"invalid role {role!r}; expected one of {CHANNEL_ROLES}"
                )
            roles[channel] = role
        self._root.attrs["channel_roles"] = roles

    def channels_by_role(self, role: str) -> tuple[str, ...]:
        """Channels tagged with ``role``, in registration order."""
        roles = self.channel_roles
        return tuple(c for c in self.channels if roles.get(c) == role)

    # ------------------------------------------------------------------
    # group / array access
    # ------------------------------------------------------------------
    @staticmethod
    def _fov_name(fov_id: int) -> str:
        return f"fov_{int(fov_id)}"

    def _fov_group(self, fov_id: int, create: bool = False) -> zarr.Group:
        name = self._fov_name(fov_id)
        if create:
            return self._root.require_group(name)
        if name not in self._root:
            raise KeyError(f"no such fov group: {name!r}")
        return self._root[name]

    @staticmethod
    def _spatial_chunks(shape: tuple[int, ...]) -> tuple[int, ...]:
        """Chunk shape ``(1, ..., min(512, y), min(512, x))`` per §2.2."""
        chunks = [1] * (len(shape) - 2)
        chunks.append(min(CHUNK_Y, shape[-2]))
        chunks.append(min(CHUNK_X, shape[-1]))
        return tuple(chunks)

    def images(self, fov_id: int, channel: str) -> zarr.Array:
        """Lazy handle on ``fov_{id}/images/{channel}`` (never loads data).

        Raises
        ------
        KeyError
            If the fov or channel array does not exist.
        """
        group = self._fov_group(fov_id)
        if "images" not in group or channel not in group["images"]:
            raise KeyError(f"no images array for fov={fov_id} channel={channel!r}")
        return group["images"][channel]

    def labels(self, fov_id: int, *, layer: str | None = None) -> zarr.Array:
        """Lazy handle on ``fov_{id}/labels`` (or ``fov_{id}/label_layers/{layer}``).

        Raises
        ------
        KeyError
            If the requested labels array does not exist.
        """
        group = self._fov_group(fov_id)
        norm = _normalize_layer_name(layer)
        if norm is None:
            if "labels" not in group:
                raise KeyError(f"no labels array for fov={fov_id}")
            return group["labels"]
        if "label_layers" not in group or norm not in group["label_layers"]:
            raise KeyError(f"no labels layer {norm!r} for fov={fov_id}")
        return group["label_layers"][norm]

    def list_labels_layers(self, fov_id: int) -> list[str]:
        """Return available label layer names for ``fov_id`` (``'default'`` + named layers)."""
        if self.path is not None and self.path.is_dir():
            fov_dir = self.path / f"fov_{int(fov_id)}"
            if not fov_dir.is_dir():
                return []
            layers: list[str] = []
            if (fov_dir / "labels").is_dir():
                layers.append("default")
            ll_dir = fov_dir / "label_layers"
            if ll_dir.is_dir():
                try:
                    with os.scandir(ll_dir) as it:
                        named = sorted(e.name for e in it if e.is_dir() and not e.name.startswith("."))
                    layers.extend(named)
                except OSError:
                    pass
            return layers
        try:
            group = self._fov_group(fov_id)
        except KeyError:
            return []
        layers: list[str] = []
        if "labels" in group:
            layers.append("default")
        if "label_layers" in group:
            layers.extend(sorted(str(k) for k in group["label_layers"].keys()))
        return layers

    def prob(self, fov_id: int) -> zarr.Array:
        """Lazy handle on the optional ``fov_{id}/prob`` probability stack.

        Raises
        ------
        KeyError
            If the prob array does not exist.
        """
        group = self._fov_group(fov_id)
        if "prob" not in group:
            raise KeyError(f"no prob array for fov={fov_id}")
        return group["prob"]

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def _register_channel(self, channel: str) -> None:
        channels = list(self.channels)
        if channel not in channels:
            channels.append(channel)
            self._root.attrs["channels"] = channels
            logger.info("registered channel %r in store attrs", channel)

    def write_images(
        self, fov_id: int, channel: str, images: np.ndarray
    ) -> zarr.Array:
        """Write (or replace) one channel stack ``(t, y, x)``.

        Parameters
        ----------
        fov_id : int
            Field-of-view index.
        channel : str
            Channel name; auto-registered in root attrs if new.
        images : numpy.ndarray
            ``(t, y, x)`` stack, typically uint16 per §2.2. Stored with
            chunks ``(1, 512, 512)`` (clipped to the frame size).

        Returns
        -------
        zarr.Array
            The written array handle.
        """
        images = np.asarray(images)
        if images.ndim != 3:
            raise ValueError(f"images must be (t, y, x), got shape {images.shape}")
        group = self._fov_group(fov_id, create=True)
        images_group = group.require_group("images")
        if channel in images_group:
            del images_group[channel]
        arr = images_group.create_array(
            channel,
            shape=images.shape,
            chunks=self._spatial_chunks(images.shape),
            dtype=images.dtype,
        )
        arr[...] = images
        self._register_channel(channel)
        logger.info(
            "wrote images fov=%d channel=%r shape=%s dtype=%s",
            fov_id,
            channel,
            images.shape,
            images.dtype,
        )
        return arr

    def write_labels(
        self,
        fov_id: int,
        labels: np.ndarray,
        *,
        layer: str | None = None,
        adaptive_dtype: bool = False,
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> zarr.Array:
        """Write (or replace) the instance-label stack ``(t, y, x)`` for ``layer``.

        When ``layer`` is ``None`` or ``"default"``, writes legacy ``fov_{id}/labels``;
        named layers write to ``fov_{id}/label_layers/{layer}`` so multiple
        segmentations and ``manual_fix`` coexist without overwriting each other.
        """
        labels = np.asarray(labels)
        if labels.ndim != 3:
            raise ValueError(f"labels must be (t, y, x), got shape {labels.shape}")
        target_dtype = _select_label_dtype(labels, adaptive_dtype)
        labels = labels.astype(target_dtype, copy=False)
        group = self._fov_group(fov_id, create=True)
        norm = _normalize_layer_name(layer)
        if norm is None:
            target_group = group
            key = "labels"
        else:
            target_group = group.require_group("label_layers")
            key = norm
        if key in target_group:
            del target_group[key]
        arr = target_group.create_array(
            key,
            shape=labels.shape,
            chunks=self._spatial_chunks(labels.shape),
            dtype=target_dtype,
            compressors=_label_compressors(zstd_level),
        )
        arr[...] = labels
        logger.info(
            "wrote labels fov=%d layer=%s shape=%s dtype=%s",
            fov_id,
            norm or "default",
            labels.shape,
            target_dtype,
        )
        return arr

    def write_prob(self, fov_id: int, prob: np.ndarray) -> zarr.Array:
        """Write (or replace) the optional probability stack ``(t, c, y, x)``.

        Parameters
        ----------
        fov_id : int
            Field-of-view index.
        prob : numpy.ndarray
            ``(t, c, y, x)`` stack; cast to float16 per §2.2.

        Returns
        -------
        zarr.Array
            The written array handle.
        """
        prob = np.asarray(prob)
        if prob.ndim != 4:
            raise ValueError(f"prob must be (t, c, y, x), got shape {prob.shape}")
        prob = prob.astype(np.float16, copy=False)
        group = self._fov_group(fov_id, create=True)
        if "prob" in group:
            del group["prob"]
        arr = group.create_array(
            "prob",
            shape=prob.shape,
            chunks=self._spatial_chunks(prob.shape),
            dtype=np.float16,
        )
        arr[...] = prob
        logger.info("wrote prob fov=%d shape=%s", fov_id, prob.shape)
        return arr

    def set_labels_frame(
        self,
        fov_id: int,
        t: int,
        frame_labels: np.ndarray,
        *,
        layer: str | None = None,
        adaptive_dtype: bool = False,
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> None:
        """Write one time point of ``layer``'s labels stack in place."""
        t = int(t)
        if t < 0:
            raise ValueError(f"t must be non-negative, got {t}")
        frame_labels = np.asarray(frame_labels)
        if frame_labels.ndim != 2:
            raise ValueError(
                f"frame_labels must be (y, x), got shape {frame_labels.shape}"
            )
        norm = _normalize_layer_name(layer)
        try:
            arr = self.labels(fov_id, layer=norm)
        except KeyError:
            group = self._fov_group(fov_id, create=True)
            target_group = group if norm is None else group.require_group("label_layers")
            key = "labels" if norm is None else norm
            shape = (t + 1, frame_labels.shape[0], frame_labels.shape[1])
            target_dtype = _select_label_dtype(frame_labels, adaptive_dtype)
            arr = target_group.create_array(
                key,
                shape=shape,
                chunks=self._spatial_chunks(shape),
                dtype=target_dtype,
                fill_value=0,
                compressors=_label_compressors(zstd_level),
            )
            logger.info(
                "created labels array fov=%d layer=%s shape=%s dtype=%s",
                fov_id,
                norm or "default",
                shape,
                target_dtype,
            )
        if arr.shape[1:] != frame_labels.shape:
            raise ValueError(
                f"frame shape {frame_labels.shape} does not match labels "
                f"spatial shape {arr.shape[1:]}"
            )
        if (
            arr.dtype == np.uint16
            and frame_labels.size > 0
            and int(frame_labels.max()) > 65535
        ):
            existing = np.asarray(arr[:], dtype=np.uint32)
            arr = self.write_labels(
                fov_id, existing, layer=norm, adaptive_dtype=False, zstd_level=zstd_level
            )
        if t >= arr.shape[0]:
            new_shape = (t + 1, arr.shape[1], arr.shape[2])
            logger.info("resizing labels fov=%d %s -> %s", fov_id, arr.shape, new_shape)
            arr.resize(new_shape)
        arr[t] = frame_labels.astype(arr.dtype, copy=False)

    def write_field_frame(
        self,
        fov_id: int,
        t: int,
        model_tag: str,
        field_name: str,
        data: np.ndarray,
        *,
        quantize: bool = True,
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> zarr.Array:
        """Persist one frame of a heavy-compute intermediate field (e.g. ``prob``, ``flow``).

        When ``quantize=True`` (default), stores ``int16`` with per-frame
        ``scale``/``offset`` attrs and Zstd compression (75% smaller than float32).
        """
        t = int(t)
        if t < 0:
            raise ValueError(f"t must be non-negative, got {t}")
        arr_in = np.asarray(data, dtype=np.float32)
        was_2d = arr_in.ndim == 2
        if was_2d:
            arr_in = arr_in[np.newaxis, ...]
        elif arr_in.ndim != 3:
            raise ValueError(f"field frame must be (y, x) or (c, y, x), got {arr_in.shape}")

        mtag = str(model_tag).strip().replace("/", "_") or "model"
        fname = str(field_name).strip().replace("/", "_") or "field"
        fgroup = self._fov_group(fov_id, create=True).require_group("fields").require_group(mtag)

        if quantize:
            q_data, scale, offset = quantize_int16(arr_in)
            target_dtype: Any = np.int16
        else:
            q_data, scale, offset = arr_in.astype(np.float16), 1.0, 0.0
            target_dtype = np.float16

        if fname not in fgroup:
            shape = (t + 1, *q_data.shape)
            zarr_arr = fgroup.create_array(
                fname,
                shape=shape,
                chunks=self._spatial_chunks(shape),
                dtype=target_dtype,
                fill_value=0,
                compressors=_label_compressors(zstd_level),
            )
            zarr_arr.attrs["quantization"] = "int16" if quantize else "float16"
            zarr_arr.attrs["was_2d"] = bool(was_2d)
            zarr_arr.attrs["frame_scales"] = {}
        else:
            zarr_arr = fgroup[fname]
            if zarr_arr.shape[1:] != q_data.shape:
                raise ValueError(
                    f"field shape {q_data.shape} does not match {zarr_arr.shape[1:]}"
                )
            if t >= zarr_arr.shape[0]:
                zarr_arr.resize((t + 1, *zarr_arr.shape[1:]))

        zarr_arr[t] = q_data
        scales = dict(zarr_arr.attrs.get("frame_scales") or {})
        scales[str(t)] = [float(scale), float(offset)]
        zarr_arr.attrs["frame_scales"] = scales
        return zarr_arr

    def get_field_frame(
        self, fov_id: int, t: int, model_tag: str, field_name: str
    ) -> np.ndarray:
        """Read and dequantize one frame of ``fov_{id}/fields/{model_tag}/{field_name}``."""
        mtag = str(model_tag).strip().replace("/", "_")
        fname = str(field_name).strip().replace("/", "_")
        group = self._fov_group(fov_id)
        if "fields" not in group or mtag not in group["fields"] or fname not in group["fields"][mtag]:
            raise KeyError(f"no field {mtag}/{fname} for fov={fov_id}")
        zarr_arr = group["fields"][mtag][fname]
        t = int(t)
        if not 0 <= t < zarr_arr.shape[0]:
            raise IndexError(f"t={t} out of range for {zarr_arr.shape[0]} frames")
        raw = np.asarray(zarr_arr[t])
        if zarr_arr.attrs.get("quantization") == "int16":
            scales = dict(zarr_arr.attrs.get("frame_scales") or {})
            scale, offset = scales.get(str(t), [1.0, 0.0])
            out = dequantize_int16(raw, float(scale), float(offset))
        else:
            out = raw.astype(np.float32, copy=False)
        if bool(zarr_arr.attrs.get("was_2d", False)) and out.ndim == 3 and out.shape[0] == 1:
            return out[0]
        return out

    def list_fields(self, fov_id: int) -> dict[str, list[str]]:
        """Return ``{model_tag: [field_name, ...]}`` persisted under ``fov_{id}/fields``."""
        try:
            group = self._fov_group(fov_id)
        except KeyError:
            return {}
        if "fields" not in group:
            return {}
        out: dict[str, list[str]] = {}
        for mtag in sorted(group["fields"].keys()):
            sub = group["fields"][mtag]
            out[str(mtag)] = sorted(str(k) for k in sub.keys())
        return out

    def write_rod_tensor(
        self,
        fov_id: int,
        channel: str,
        data: np.ndarray,
        cell_keys: np.ndarray | list[int],
        *,
        polarities: np.ndarray | list[int] | None = None,
        dtype: str = "float32",
        zstd_level: int = LABEL_ZSTD_LEVEL,
    ) -> zarr.Group:
        """Persist standardized ``(N_cells, L, D)`` RodFrame cell tensors under ``fov_{id}/tensors/rod.{channel}``."""
        arr = np.asarray(data, dtype=np.float16 if dtype == "float16" else np.float32)
        if arr.ndim != 3:
            raise ValueError(f"rod tensor must be (N, L, D), got {arr.shape}")
        keys = np.asarray(cell_keys, dtype=np.uint64)
        if keys.ndim != 1 or keys.shape[0] != arr.shape[0]:
            raise ValueError(f"cell_keys length {keys.shape} must match N={arr.shape[0]}")

        ch_clean = str(channel).strip().replace("/", "_") or "channel"
        tgroup = self._fov_group(fov_id, create=True).require_group("tensors")
        key = f"rod.{ch_clean}"
        if key in tgroup:
            del tgroup[key]
        sub = tgroup.create_group(key)
        n_cells, n_l, n_d = arr.shape
        chunks = (min(max(1, n_cells), 256), max(1, n_l), max(1, n_d))
        d_arr = sub.create_array(
            "data",
            shape=arr.shape,
            chunks=chunks,
            dtype=arr.dtype,
            compressors=_label_compressors(zstd_level),
        )
        d_arr[...] = arr
        k_arr = sub.create_array(
            "cell_keys",
            shape=keys.shape,
            chunks=(min(max(1, n_cells), 4096),),
            dtype=np.uint64,
            compressors=_label_compressors(zstd_level),
        )
        k_arr[...] = keys
        has_pol = polarities is not None
        if polarities is not None:
            pol = np.asarray(polarities, dtype=np.int8)
            if pol.ndim != 1 or pol.shape[0] != n_cells:
                raise ValueError(f"polarities shape {pol.shape} must match N={n_cells}")
            p_arr = sub.create_array(
                "polarities",
                shape=pol.shape,
                chunks=(min(max(1, n_cells), 4096),),
                dtype=np.int8,
                compressors=_label_compressors(zstd_level),
            )
            p_arr[...] = pol
        sub.attrs["channel"] = str(channel)
        sub.attrs["n_cells"] = int(n_cells)
        sub.attrs["n_l"] = int(n_l)
        sub.attrs["n_d"] = int(n_d)
        sub.attrs["polarity_aligned"] = bool(has_pol)
        return sub

    def get_rod_tensor(self, fov_id: int, channel: str) -> dict[str, Any]:
        """Read ``(N_cells, L, D)`` RodFrame cell tensors + aligned ``cell_keys`` for ``fov_id``."""
        ch_clean = str(channel).strip().replace("/", "_")
        group = self._fov_group(fov_id)
        key = f"rod.{ch_clean}"
        if "tensors" not in group or key not in group["tensors"]:
            raise KeyError(f"no rod tensor for fov={fov_id} channel={channel!r}")
        sub = group["tensors"][key]
        return {
            "data": np.asarray(sub["data"][:], dtype=np.float32),
            "cell_keys": np.asarray(sub["cell_keys"][:], dtype=np.uint64),
            "polarities": np.asarray(sub["polarities"][:], dtype=np.int8)
            if "polarities" in sub
            else None,
            "meta": dict(sub.attrs),
        }

    def list_rod_tensors(self, fov_id: int) -> list[str]:
        """List channel names with persisted ``rod.<channel>`` tensors for ``fov_id``."""
        try:
            group = self._fov_group(fov_id)
        except KeyError:
            return []
        if "tensors" not in group:
            return []
        out: list[str] = []
        for k in sorted(group["tensors"].keys()):
            ks = str(k)
            if ks.startswith("rod."):
                out.append(ks[4:])
        return out

    # ------------------------------------------------------------------
    # lazy reads
    # ------------------------------------------------------------------
    def get_frame(self, fov_id: int, channel: str, t: int) -> np.ndarray:
        """Read one time point of one channel — never loads the whole stack.

        Parameters
        ----------
        fov_id : int
            Field-of-view index.
        channel : str
            Channel name.
        t : int
            Time point, ``0 <= t < n_frames``.

        Returns
        -------
        numpy.ndarray
            ``(y, x)`` frame with the channel's dtype.

        Raises
        ------
        KeyError
            If the fov/channel does not exist.
        IndexError
            If ``t`` is out of range.
        """
        arr = self.images(fov_id, channel)
        t = int(t)
        if not 0 <= t < arr.shape[0]:
            raise IndexError(f"t={t} out of range for {arr.shape[0]} frames")
        return np.asarray(arr[t])

    def get_labels_frame(
        self, fov_id: int, t: int, *, layer: str | None = None
    ) -> np.ndarray:
        """Read one time point of ``layer``'s labels stack."""
        arr = self.labels(fov_id, layer=layer)
        t = int(t)
        if not 0 <= t < arr.shape[0]:
            raise IndexError(f"t={t} out of range for {arr.shape[0]} frames")
        return np.asarray(arr[t])

    # ------------------------------------------------------------------
    # shapes
    # ------------------------------------------------------------------
    def shape(self, fov_id: int, channel: str | None = None) -> tuple[int, int, int]:
        """``(t, y, x)`` shape of one channel (or labels when no images are stored)."""
        if channel is None:
            channels = self.channels
            if channels:
                try:
                    arr = self.images(fov_id, channels[0])
                    return int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
                except KeyError:
                    pass
            try:
                lab = self.labels(fov_id)
                return int(lab.shape[0]), int(lab.shape[1]), int(lab.shape[2])
            except KeyError:
                pass
            raise KeyError(f"no channels or labels stored for fov={fov_id}")
        arr = self.images(fov_id, channel)
        return int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])

    def n_frames(self, fov_id: int) -> int:
        """Number of time frames recorded for one fov."""
        return self.shape(fov_id)[0]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ExperimentStore(path={self._path!r}, fovs={self.fov_ids}, "
            f"channels={self.channels})"
        )
