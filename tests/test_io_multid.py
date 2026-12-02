from pathlib import Path
import sys
import types

import dask.array as da
import numpy as np
import pytest
import tifffile
import zarr

from momia3.io import is_supported, list_scenes, open_image
from momia3.pipeline import run as run_pipeline
from momia3.storage.zarr_store import ExperimentStore


def _write_ome_zarr(root: Path) -> None:
    data = np.arange(2 * 3 * 4 * 8 * 9, dtype=np.uint16).reshape(2, 3, 4, 8, 9)
    group = zarr.open_group(str(root), mode="w")
    group.create_array("0", data=data, chunks=(1, 1, 1, 8, 9))
    group.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [
                {"name": "t"}, {"name": "c"}, {"name": "z"},
                {"name": "y"}, {"name": "x"},
            ],
            "datasets": [{"path": "0"}],
        }
    ]
    group.attrs["omero"] = {"channels": [{"label": "A"}, {"label": "B"}, {"label": "C"}]}


def test_ome_zarr_is_lazy_and_splits_channels(tmp_path: Path):
    root = tmp_path / "demo.ome.zarr"
    _write_ome_zarr(root)
    assert is_supported(root)
    loaded = open_image(root)
    assert loaded.source == "ome-zarr"
    assert loaded.axes == ("T", "Z", "Y", "X")
    assert [channel.name for channel in loaded.channels] == ["A", "B", "C"]
    channel = loaded.channels[0].data
    assert channel.shape == (2, 4, 8, 9)
    assert hasattr(channel, "dask")
    assert channel[:1, :1, :2, :2].compute().shape == (1, 1, 2, 2)


def test_ome_tiff_is_lazy_and_splits_channels(tmp_path: Path):
    path = tmp_path / "demo.ome.tif"
    data = np.arange(2 * 2 * 3 * 5 * 6, dtype=np.uint16).reshape(2, 2, 3, 5, 6)
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TCZYX", "Channel": {"Name": ["DAPI", "CD3"]}},
    )
    assert is_supported(path)
    loaded = open_image(path)
    assert loaded.source == "ome-tiff"
    assert loaded.axes == ("T", "Z", "Y", "X")
    assert [channel.name for channel in loaded.channels] == ["DAPI", "CD3"]
    assert loaded.channels[0].data.shape == (2, 3, 5, 6)
    assert hasattr(loaded.channels[0].data, "dask")


def test_multiscene_ome_tiff_metadata_and_physical_scale(tmp_path: Path):
    path = tmp_path / "multi_fov.ome.tif"
    fov0 = np.arange(2 * 2 * 10 * 12, dtype=np.uint16).reshape(2, 2, 10, 12)
    fov1 = np.arange(2 * 2 * 8 * 9, dtype=np.uint16).reshape(2, 2, 8, 9) + 500
    with tifffile.TiffWriter(path, ome=True) as tif:
        tif.write(
            fov0,
            photometric="minisblack",
            metadata={
                "Name": "FOV_A",
                "axes": "TCYX",
                "PhysicalSizeX": 65.0,
                "PhysicalSizeXUnit": "nm",
                "TimeIncrement": 45.0,
                "Channel": {"Name": ["Phase", "GFP"]},
            },
        )
        tif.write(
            fov1,
            photometric="minisblack",
            metadata={
                "Name": "FOV_B",
                "axes": "TCYX",
                "PhysicalSizeX": 0.11,
                "PhysicalSizeXUnit": "µm",
                "TimeIncrement": 60.0,
                "Channel": {"Name": ["Phase", "GFP"]},
            },
        )

    scenes = list_scenes(path)
    assert scenes == ("FOV_A", "FOV_B")

    l0 = open_image(path, scene=0)
    assert l0.scenes == ("FOV_A", "FOV_B")
    assert l0.scene_index == 0
    assert l0.pixel_microns == pytest.approx(0.065)
    assert l0.time_interval_s == pytest.approx(45.0)
    assert l0.scale == (1.0, pytest.approx(0.065), pytest.approx(0.065))
    assert [c.name for c in l0.channels] == ["Phase", "GFP"]
    assert l0.channels[0].lut == "gray"
    assert l0.channels[1].lut == "green"
    assert l0.channels[0].data.shape == (2, 10, 12)

    l1 = open_image(path, scene="FOV_B")
    assert l1.scene_index == 1
    assert l1.pixel_microns == pytest.approx(0.11)
    assert l1.channels[0].data.shape == (2, 8, 9)


def test_experiment_store_zarr_loads_all_channels_and_fovs(tmp_path: Path):
    store_path = tmp_path / "exp.zarr"
    store = ExperimentStore.create(
        store_path, pixel_microns=0.08, channels=["Phase", "mCherry"], time_interval_s=30.0
    )
    store.write_images(0, "Phase", np.zeros((3, 12, 14), dtype=np.float32))
    store.write_images(0, "mCherry", np.ones((3, 12, 14), dtype=np.float32))
    store.write_images(1, "Phase", np.full((3, 12, 14), 2.0, dtype=np.float32))
    store.write_images(1, "mCherry", np.full((3, 12, 14), 3.0, dtype=np.float32))

    assert is_supported(store_path)
    assert list_scenes(store_path) == ("fov_0", "fov_1")
    loaded = open_image(store_path, scene="fov_1")
    assert loaded.source == "experiment-zarr"
    assert loaded.scenes == ("fov_0", "fov_1")
    assert loaded.scene_index == 1
    assert loaded.pixel_microns == pytest.approx(0.08)
    assert [c.name for c in loaded.channels] == ["Phase", "mCherry"]
    assert loaded.channels[0].lut == "gray"
    assert loaded.channels[1].lut == "magenta"
    assert float(loaded.channels[1].data[0, 0, 0].compute()) == pytest.approx(3.0)


def test_bioio_plugin_backend_and_missing_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    czi_path = tmp_path / "sample.czi"
    czi_path.write_bytes(b"mock-czi")

    # Without bioio installed: is_supported defaults False for vendor files and open_image gives actionable error
    monkeypatch.setattr("momia3.io.bioio_available", lambda: False)
    assert not is_supported(czi_path)
    with pytest.raises(ImportError, match="bioio"):
        open_image(czi_path)

    # With a bioio.BioImage implementation present: routes lazily through bioio
    class _FakePPS:
        X = 0.065
        Y = 0.065
        Z = 0.25

    class _FakeDims:
        order = "TCZYX"

    class _FakeBioImage:
        def __init__(self, path):
            self.path = Path(path)
            self.scenes = ("Pos_0", "Pos_1")
            self._scene = 0
            self.dims = _FakeDims()
            self.channel_names = ["Phase", "FITC"]
            self.physical_pixel_sizes = _FakePPS()
            self.time_interval = 120.0

        def set_scene(self, idx):
            self._scene = int(idx)

        @property
        def dask_data(self):
            val = 10 + self._scene * 100
            arr = np.full((2, 2, 1, 8, 10), val, dtype=np.uint16)
            return da.from_array(arr, chunks=(1, 1, 1, 8, 10))

        def get_image_dask_data(self, _order):
            return self.dask_data

    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _FakeBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)
    monkeypatch.setattr("momia3.io.bioio_available", lambda: True)

    assert is_supported(czi_path)
    assert list_scenes(czi_path) == ("Pos_0", "Pos_1")
    loaded = open_image(czi_path, scene=1)
    assert loaded.backend == "bioio"
    assert loaded.source == "bioio:czi"
    assert loaded.scenes == ("Pos_0", "Pos_1")
    assert loaded.scene_index == 1
    assert loaded.pixel_microns == pytest.approx(0.065)
    assert loaded.time_interval_s == pytest.approx(120.0)
    assert [c.name for c in loaded.channels] == ["Phase", "FITC"]
    assert int(loaded.channels[0].data[0, 0, 0, 0].compute()) == 110


def test_pipeline_import_image_multiscene_ome_tiff(tmp_path: Path):
    src = tmp_path / "batch.ome.tif"
    s0 = np.ones((2, 2, 8, 8), dtype=np.uint16) * 5
    s1 = np.ones((2, 2, 8, 8), dtype=np.uint16) * 9
    with tifffile.TiffWriter(src, ome=True) as tif:
        for arr, nm in ((s0, "S0"), (s1, "S1")):
            tif.write(
                arr,
                photometric="minisblack",
                metadata={
                    "Name": nm,
                    "axes": "TCYX",
                    "PhysicalSizeX": 0.065,
                    "PhysicalSizeXUnit": "µm",
                    "TimeIncrement": 15.0,
                    "Channel": {"Name": ["Phase", "GFP"]},
                },
            )

    ws = tmp_path / "ws"
    res = run_pipeline(
        {"steps": [{"id": "imp", "op": "io.import_image", "params": {"path": str(src), "scenes": "all"}}]},
        ws,
    )
    out_store = ExperimentStore.open(res.outputs["imp"]["experiment"])
    assert out_store.fov_ids == (0, 1)
    assert out_store.channels == ("Phase", "GFP")
    assert out_store.pixel_microns == pytest.approx(0.065)
    assert out_store.time_interval_s == pytest.approx(15.0)
    assert int(out_store.get_frame(1, "GFP", 0)[0, 0]) == 9


def test_scene_metas_stage_coordinates_and_strided_thumbnail(tmp_path: Path):
    from momia3.io import inspect_scenes, scene_thumbnail

    path = tmp_path / "stage_tiles.ome.tif"
    tiles = []
    coords = [(0.0, 0.0), (120.0, 0.0), (0.0, 95.0)]
    for idx, (px, py) in enumerate(coords):
        arr = np.full((1, 1, 128, 128), (idx + 1) * 100, dtype=np.uint16)
        arr[0, 0, 32:96, 32:96] += 800
        tiles.append((arr, px, py))

    with tifffile.TiffWriter(path, ome=True) as tif:
        for idx, (arr, px, py) in enumerate(tiles):
            tif.write(
                arr,
                photometric="minisblack",
                metadata={
                    "Name": f"Well_B0{idx + 1}",
                    "axes": "TCYX",
                    "PhysicalSizeX": 0.1,
                    "PhysicalSizeXUnit": "µm",
                    "Plane": {
                        "PositionX": [px],
                        "PositionXUnit": ["µm"],
                        "PositionY": [py],
                        "PositionYUnit": ["µm"],
                    },
                },
            )

    metas = inspect_scenes(path)
    assert len(metas) == 3
    assert metas[0].well == "B01"
    assert metas[1].x_um == pytest.approx(120.0)
    assert metas[2].y_um == pytest.approx(95.0)

    thumb = scene_thumbnail(path, scene=1, max_size=32)
    assert thumb.dtype == np.uint8
    assert thumb.ndim == 2
    assert max(thumb.shape) <= 32
    assert int(thumb.max()) > int(thumb.min())
