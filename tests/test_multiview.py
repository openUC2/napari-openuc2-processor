"""multiview-stitcher backend: placement, chunked OME-Zarr output, RGB, re-discovery."""
import os

import dask
import numpy as np
import pytest
import tifffile as tif

pytest.importorskip("multiview_stitcher")
zarr = pytest.importorskip("zarr")
from scipy import ndimage  # noqa: E402

from openuc2_processor.processing import (  # noqa: E402
    ProcessParams, engine, multiview, run_processors)

PX = 0.5                  # µm per pixel
SIZE, STEP = 160, 128     # px; 32 px overlap
# True tile offsets from the nominal grid (px): the stage error registration must find.
JITTER = {(0, 0): (0, 0), (1, 0): (2, -3), (2, 0): (-1, 2), (0, 1): (3, 1), (1, 1): (-2, 2),
          (2, 1): (1, -1), (0, 2): (-2, -2), (1, 2): (2, 3), (2, 2): (0, -3)}


def _texture(n, seed=0):
    """Smooth random texture: phase correlation finds it, linear interpolation keeps it."""
    image = ndimage.gaussian_filter(np.random.default_rng(seed).random((n, n)), 2)
    return ((image - image.min()) / np.ptp(image) * 4000).astype(np.uint16)


def _write_tile(tiles_dir, tile, gx, gy, it, channel="LED", c_idx=0):
    """An ImSwitch TIFF at its nominal (stage) position: field centre in µm x 1000."""
    cx, cy = (gx * STEP + SIZE / 2) * PX, (gy * STEP + SIZE / 2) * PX
    name = (f"t20260101_000000_x{round(cx * 1000)}_y{round(cy * 1000)}_z0_c{c_idx}_"
            f"{channel}_i{it}_p0.tif")
    tif.imwrite(os.path.join(tiles_dir, name), tile)


@pytest.fixture
def jittered_grid(tmp_path):
    """3 x 3 tiles cut from one texture at their true (jittered) positions."""
    texture = _texture(2 * STEP + SIZE + 10)
    tiles_dir = tmp_path / "tiles" / "timepoint_0000"
    tiles_dir.mkdir(parents=True)
    for it, ((gx, gy), (dy, dx)) in enumerate(JITTER.items()):
        y0, x0 = gy * STEP + dy + 5, gx * STEP + dx + 5
        _write_tile(str(tiles_dir), texture[y0:y0 + SIZE, x0:x0 + SIZE], gx, gy, it)
    return str(tmp_path / "tiles"), texture


def _grid(tiles_dir):
    return engine.ExperimentGrid.from_tiles(engine.discover_any(tiles_dir))


def test_registration_recovers_the_stage_error(jittered_grid):
    tiles_dir, _ = jittered_grid
    from multiview_stitcher import msi_utils

    images, rgb = multiview._tile_images(_grid(tiles_dir), 0, PX)
    assert len(images) == 9 and not rgb
    with dask.config.set(scheduler="threads"):          # as build_multiview_stitched runs it
        assert multiview._register(images, 0, max_shift_px=10) == "registered"

    # Registered top-left of each tile (px), relative to tile (0, 0) to drop the gauge.
    placed = {}
    for image, ((gx, gy), (dy, dx)) in zip(images, sorted(JITTER.items())):
        sim = image["scale0/image"]
        shift = np.asarray(msi_utils.get_transform_from_msim(image, "registered")).squeeze()
        y = (float(sim.coords["y"][0]) + shift[0, -1]) / PX
        x = (float(sim.coords["x"][0]) + shift[1, -1]) / PX
        placed[(gx, gy)] = (y - (gy * STEP + dy), x - (gx * STEP + dx))
    error = np.array(list(placed.values())) - placed[(0, 0)]
    assert np.abs(error).max() < 1.0           # px (0.45 measured), from stage errors up to 3 px


def test_fused_output_is_a_chunked_ome_zarr_matching_the_truth(jittered_grid, tmp_path,
                                                               monkeypatch):
    tiles_dir, texture = jittered_grid
    monkeypatch.setattr(multiview, "CHUNK", 128)  # several chunks on a small mosaic
    out = str(tmp_path / "converted")
    results = run_processors(tiles_dir, ["multiview"],
                             ProcessParams(output_dir=out, pixel_size=PX, maximum_shift=5.0))
    (store,) = results["multiview"]
    assert store.endswith("stitched_t0000.ome.zarr")

    group = zarr.open_group(store, mode="r")
    level0 = group["0"]
    assert level0.chunks == (1, 1, 128, 128) and level0.nchunks > 9     # written chunk by chunk
    assert len(group.attrs["multiscales"][0]["datasets"]) >= 2          # pyramid
    assert group.attrs["imswitch"]["derived"] == "stitched"
    assert group.attrs["imswitch"]["registered"] is True

    fused = level0[0, 0].astype(float)
    # The mosaic sits in its reference tile's frame: find that offset, then compare.
    from skimage.registration import phase_cross_correlation
    h, w = fused.shape
    dy, dx = np.round(phase_cross_correlation(texture[:h, :w].astype(float), fused)[0]).astype(int)
    truth = texture[10 + dy:h - 10 + dy, 10 + dx:w - 10 + dx]
    assert np.corrcoef(fused[10:-10, 10:-10].ravel(), truth.ravel())[0, 1] > 0.99


def test_stage_positions_place_tiles_exactly_without_registration(jittered_grid, tmp_path):
    tiles_dir, _ = jittered_grid
    out = str(tmp_path / "converted")
    (store,) = multiview.build_multiview_stitched(_grid(tiles_dir), out, pixel_size=PX,
                                                  register=False)
    group = zarr.open_group(store, mode="r")
    fused = group["0"][0, 0]
    assert fused.shape == (2 * STEP + SIZE, 2 * STEP + SIZE)
    transforms = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert transforms[1]["translation"][-2:] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert group.attrs["imswitch"]["registered"] is False

    # Away from the overlaps a pixel comes from one tile, unchanged.
    centre = next(t for t in engine.discover_any(tiles_dir) if (t.ix, t.iy) == (1, 1))
    tile = tif.imread(centre.filepath)
    np.testing.assert_array_equal(fused[STEP + 40:STEP + 120, STEP + 40:STEP + 120],
                                  tile[40:120, 40:120])


def test_rgb_tiles_become_red_green_blue_channels(tmp_path):
    texture = _texture(STEP + SIZE, seed=3)
    rgb = np.stack([texture >> 4, texture >> 5, texture >> 6], axis=-1).astype(np.uint8)
    tiles_dir = tmp_path / "tiles" / "timepoint_0000"
    tiles_dir.mkdir(parents=True)
    for it, gx in enumerate((0, 1)):
        _write_tile(str(tiles_dir), rgb[:SIZE, gx * STEP:gx * STEP + SIZE], gx, 0, it, "BF")
    out = str(tmp_path / "converted")
    (store,) = multiview.build_multiview_stitched(_grid(str(tmp_path / "tiles")), out,
                                                  pixel_size=PX, register=False)
    group = zarr.open_group(store, mode="r")
    channels = group.attrs["omero"]["channels"]
    assert [c["label"] for c in channels] == ["BF_R", "BF_G", "BF_B"]
    assert [c["color"] for c in channels] == ["FF0000", "00FF00", "0000FF"]
    fused = group["0"][0]
    np.testing.assert_array_equal(np.moveaxis(fused, 0, -1)[:, :40], rgb[:SIZE, :40])
    # A later discovery run skips the mosaic instead of taking it for a tile.
    assert engine.discover_any(out) == []

    # napari shows it from the store, level by level, as a colour composite.
    napari = pytest.importorskip("napari")
    from openuc2_processor.widgets._load import open_path
    layers = open_path(napari.components.ViewerModel(), store)
    assert [layer.name for layer in layers] == ["BF_R", "BF_G", "BF_B"]
    assert all(layer.multiscale and not isinstance(layer.data[0], np.ndarray)    # lazy
               for layer in layers)
    assert [list(layer.colormap.colors[-1][:3]) for layer in layers] == \
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
