"""OME-Zarr input: Aufgaben-style NGFF tiles go through the same processors as TIFFs."""
import os

import numpy as np
import pytest
import tifffile as tif

zarr = pytest.importorskip("zarr")

from openuc2_processor.processing import engine, ngff  # noqa: E402
from openuc2_processor.processing.registry import ProcessParams, run_processors  # noqa: E402

PX = 0.5          # µm per pixel
TILE = 16         # px
STEP = 7.0        # µm between tile centres (2 px overlap)


def _image(path, data, origin_xy, tag=None, channels=("LED", "Laser488")):
    """An NGFF 0.4 image (TCZYX) like the ImSwitch writer produces."""
    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    group.create_array("0", data=data, chunks=(1, 1, 1, TILE, TILE),
                       chunk_key_encoding={"name": "v2", "separator": "/"})
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}] + \
           [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    group.attrs["multiscales"] = [{"version": "0.4", "axes": axes, "datasets": [{
        "path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, 1.0, 2.0, PX, PX]},
            {"type": "translation", "translation": [0, 0, 10.0, origin_xy[1], origin_xy[0]]}]}]}]
    group.attrs["omero"] = {"version": "0.4", "channels": [{"label": c} for c in channels]}
    if tag is not None:
        group.attrs["imswitch"] = tag


@pytest.fixture
def aufgaben_run(tmp_path):
    """Two positions with 2 x 2 tiles each, 2 time points, 2 channels, 2 planes."""
    rng = np.random.default_rng(0)
    for pos, x0 in (("a", 0.0), ("b", 500.0)):
        for i, (gy, gx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            data = rng.integers(0, 4000, (2, 2, 2, TILE, TILE)).astype(np.uint16)
            data[1, 1, 1, 0, 0] = 1000 * (i + 1)          # marker to check reads
            _image(tmp_path / f"{pos}_{i:04d}_img.ome.zarr", data,
                   (x0 + gx * STEP, gy * STEP), {"node": "img", "position": pos, "tile": f"{i:04d}"})
    _image(tmp_path / "a_img_stitched.ome.zarr", np.zeros((2, 2, 2, 30, 30), np.uint16), (0, 0),
           {"node": "img", "position": "a", "derived": "stitched"})
    return tmp_path


def test_planes_become_tiles_grouped_by_position(aufgaben_run):
    tiles = engine.discover_any(str(aufgaben_run))
    assert len(tiles) == 2 * 4 * 2 * 2 * 2                 # stitched image skipped
    regions = engine.group_by_region(tiles)
    assert set(regions) == {"img_a", "img_b"}
    grid = engine.ExperimentGrid.from_tiles(regions["img_a"])
    assert grid.timepoints == [0, 1] and len(grid.ix_positions) == 2
    assert len(grid.iy_positions) == 2 and grid.channels == ["LED", "Laser488"]
    first = sorted(grid.get_tiles(1, 1, 1, 1), key=lambda t: t.z)
    assert [t.z for t in first] == [10000, 12000]           # µm x 1000, like the TIFF names
    assert engine._read_tile(first[1])[0, 0] == 4000        # tile 3 of position a
    assert first[0].x == round((STEP + TILE * PX / 2) * 1000) and first[0].pixel_size_um == PX


def test_processors_run_on_ome_zarr(aufgaben_run, tmp_path):
    out = os.path.join(str(aufgaben_run), "converted")
    results = run_processors(str(aufgaben_run), keys=["stitch", "tile-config", "composite"],
                             params=ProcessParams(output_dir=out))
    assert results["stitch"] and results["composite"] and results["tile-config"] == []
    stitched = tif.imread(results["stitch"][0])
    assert stitched.size > 0


def test_a_single_image_folder_is_one_tile(tmp_path):
    _image(tmp_path / "x.ome.zarr", np.ones((1, 1, 1, TILE, TILE), np.uint16), (0, 0),
           channels=("C0",))
    assert ngff.find_images(str(tmp_path)) == [tmp_path / "x.ome.zarr"]
    tiles = engine.discover_any(str(tmp_path / "x.ome.zarr"))
    assert len(tiles) == 1 and tiles[0].region == "" and tiles[0].plane == (0, 0, 0)


def test_ashlar_stitches_ome_zarr_tiles(tmp_path):
    """Overlapping textured tiles: ashlar imports (any scikit-image) and stitches them."""
    pytest.importorskip("ashlarUC2")
    texture = (np.random.default_rng(5).random((90, 90)) * 4000).astype(np.uint16)
    size, step = 50, 40                                   # px; 10 px overlap
    for i, (gy, gx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        tile = texture[gy * step:gy * step + size, gx * step:gx * step + size]
        _image(tmp_path / f"r_{i:04d}_img.ome.zarr", tile[None, None, None], (gx * step * PX,
               gy * step * PX), {"node": "img", "position": "r", "tile": f"{i:04d}"},
               channels=("LED",))
    out = os.path.join(str(tmp_path), "converted")
    results = run_processors(str(tmp_path), keys=["ashlar"], params=ProcessParams(output_dir=out))
    assert len(results["ashlar"]) == 1
    stitched = tif.imread(results["ashlar"][0])
    assert stitched.shape[-2:] == (90, 90)
    inner, truth = stitched.reshape(90, 90)[5:85, 5:85].astype(float), texture[5:85, 5:85]
    assert np.corrcoef(inner.ravel(), truth.ravel())[0, 1] > 0.99   # sub-pixel placement


def test_multiview_stitches_ome_zarr_tiles_in_the_stage_frame(tmp_path):
    """Pixel size from the tiles; the mosaic keeps their stage frame, so it
    overlays the raw tiles in napari."""
    pytest.importorskip("multiview_stitcher")
    texture = (np.random.default_rng(5).random((90, 90)) * 4000).astype(np.uint16)
    size, step, origin = 50, 40, (100.0, 50.0)            # px, px, µm (x, y)
    for i, (gy, gx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        tile = texture[gy * step:gy * step + size, gx * step:gx * step + size]
        _image(tmp_path / f"r_{i:04d}_img.ome.zarr", tile[None, None, None],
               (origin[0] + gx * step * PX, origin[1] + gy * step * PX),
               {"node": "img", "position": "r", "tile": f"{i:04d}"}, channels=("LED",))
    out = os.path.join(str(tmp_path), "converted")
    (store,) = run_processors(str(tmp_path), keys=["multiview"],
                              params=ProcessParams(output_dir=out))["multiview"]
    group = zarr.open_group(store, mode="r")
    scale, translation = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert scale["scale"][-2:] == [PX, PX]
    assert translation["translation"][-2:] == pytest.approx([origin[1], origin[0]], abs=PX)
    stitched = group["0"][0, 0].astype(float)
    assert stitched.shape == (90, 90)
    assert np.corrcoef(stitched[5:85, 5:85].ravel(), texture[5:85, 5:85].ravel())[0, 1] > 0.99
