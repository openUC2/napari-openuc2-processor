"""Low-memory stitching with multiview-stitcher.

Every tile file is one lazy dask task, so nothing is read before it is needed.
The overlaps are registered by phase correlation (optional), and the mosaic is
fused chunk by chunk straight into an OME-Zarr pyramid: the memory in use is a
few output chunks and the tiles that overlap them, however large the mosaic.

The fused image keeps the stage frame (NGFF translation in µm), so it lines up
with the raw tiles in napari.
"""

from __future__ import annotations

import itertools
import os
from typing import Dict, List, Tuple

import numpy as np

from .engine import ExperimentGrid, TileInfo, _is_rgb, _read_tile, _select_best_z_tile

CHUNK = 1024          # largest output chunk edge in px
_STAGE, _REGISTERED = "stage", "registered"
_RGB_COLOURS = ("FF0000", "00FF00", "0000FF")


def _workers() -> int:
    # Each worker holds one chunk or tile pair and the tiles it reads (about
    # 90 MB with 2048 x 2448 RGB tiles), so eight keep the peak under 1 GB.
    return min(os.cpu_count() or 1, 8)


def _planes(info: TileInfo, shape, rgb: bool) -> np.ndarray:
    """One tile as (S, H, W), S = 3 for RGB else 1, cropped to the first tile's shape."""
    frame = _read_tile(info)[:shape[0], :shape[1]]
    return np.moveaxis(frame[..., :3], -1, 0) if rgb else frame[None]


def _channel_names(grid: ExperimentGrid, rgb: bool) -> List[str]:
    # By c_idx, the order of the planes; grid.channels is sorted by name instead.
    by_index: Dict[int, str] = {t.c_idx: t.channel for tiles in grid.lookup.values() for t in tiles}
    names = [by_index[ci] for ci in grid.c_indices]
    return [f"{n}_{s}" for n in names for s in "RGB"] if rgb else names


def _tile_images(grid: ExperimentGrid, tp: int, pixel_size: float) -> Tuple[list, bool]:
    """One multiview-stitcher image per position, lazy (C, Y, X) at its stage
    position, and whether the tiles are RGB."""
    import dask.array as da
    from dask import delayed
    from multiview_stitcher import msi_utils
    from multiview_stitcher import spatial_image_utils as si_utils

    positions = []
    for ix in grid.ix_positions:
        for iy in grid.iy_positions:
            # The sharpest plane per channel, chosen once here rather than per chunk.
            chosen = {ci: _select_best_z_tile(sorted(tiles, key=lambda t: t.z))
                      for ci in grid.c_indices if (tiles := grid.get_tiles(tp, ix, iy, ci))}
            if chosen:
                positions.append(chosen)
    if not positions:
        return [], False

    sample = _read_tile(next(iter(positions[0].values())))
    rgb = _is_rgb(sample)
    shape, dtype = sample.shape[:2], sample.dtype
    depth = 3 if rgb else 1
    channels = _channel_names(grid, rgb)
    h, w = shape
    images = []
    for chosen in positions:
        planes = [da.from_delayed(delayed(_planes)(chosen[ci], shape, rgb), (depth, h, w), dtype)
                  if ci in chosen else da.zeros((depth, h, w), dtype, chunks=(depth, h, w))
                  for ci in grid.c_indices]
        ref = next(iter(chosen.values()))
        # Tile positions are field centres (µm x 1000); NGFF places the first pixel.
        sim = si_utils.get_sim_from_array(
            da.concatenate(planes), dims=["c", "y", "x"],
            scale={"y": pixel_size, "x": pixel_size},
            translation={"y": ref.y / 1000 - h * pixel_size / 2,
                         "x": ref.x / 1000 - w * pixel_size / 2},
            transform_key=_STAGE, c_coords=channels)
        images.append(msi_utils.get_msim_from_sim(sim, scale_factors=[]))
    return images, rgb


def _phase_correlation_within(fixed_data, moving_data, max_shift_px):
    """Phase correlation that fails shifts larger than ``max_shift_px``.

    Such a shift comes from an overlap without structure (blank glass,
    background), not from the stage. Quality -1 makes the quality filter drop
    the pair, so the tile follows its other neighbours or keeps its stage position.
    """
    from multiview_stitcher import registration

    result = registration.phase_correlation_registration(fixed_data, moving_data)
    if np.abs(np.asarray(result["affine_matrix"])[:-1, -1]).max() > max_shift_px:
        result["quality"] = -1.0
    return result


def _register(images: list, align_channel: int, max_shift_px: float) -> str:
    """Register the overlaps; returns the transform key to fuse with."""
    from multiview_stitcher import registration
    from multiview_stitcher.mv_graph import NotEnoughOverlapError

    try:
        registration.register(
            images, transform_key=_STAGE, new_transform_key=_REGISTERED,
            reg_channel_index=align_channel,
            pairwise_reg_func=_phase_correlation_within,
            pairwise_reg_func_kwargs={"max_shift_px": max_shift_px},
            # Scan grids: only edge neighbours share a usable overlap, not the corners.
            pre_registration_pruning_method="keep_axis_aligned",
            post_registration_do_quality_filter=True,
            # A sparse least-squares solve: the default global optimisation
            # converges slowly beyond a few hundred tiles.
            groupwise_resolution_method="linear_two_pass",
            groupwise_resolution_kwargs={"transform": "translation"},
            # Bounds the tiles in memory during registration.
            n_parallel_pairwise_regs=_workers(),
        )
    except NotEnoughOverlapError as exc:
        print(f"  WARNING: {exc} Fusing at the stage positions.")
        return _STAGE
    return _REGISTERED


def _chunk_edge(tile_shape) -> int:
    """Output chunk edge: the largest power of two up to the tile edge, at most CHUNK.

    Fusion resamples every tile that overlaps a chunk onto the whole chunk, so
    a chunk much larger than the tiles multiplies its memory by the number of
    tiles it covers (25 small tiles in a 1024 px chunk took 4 GB with 8 workers).
    """
    return min(CHUNK, 2 ** int(np.log2(min(tile_shape))))


def _fuse(images: list, transform_key: str, store: str) -> None:
    from multiview_stitcher import fusion, misc_utils

    tile = images[0]["scale0/image"]
    fusion.fuse(
        images=images, transform_key=transform_key,
        output_chunksize=_chunk_edge((tile.sizes["y"], tile.sizes["x"])),
        output_zarr_url=store, zarr_options={"ome_zarr": True, "ngff_version": "0.4"},
        # One chunk per worker at a time, each written to disk once fused.
        batch_options={"batch_func": misc_utils.process_batch_using_dask,
                       "n_batch": _workers()},
    )


def _tag(store: str, rgb: bool, registered: bool) -> None:
    """Colours for RGB planes, and the derived-image tag that keeps a later
    discovery run from taking the mosaic for a tile."""
    import zarr

    group = zarr.open_group(store, mode="r+")
    omero = dict(group.attrs.get("omero", {}))
    if rgb:
        for channel, colour in zip(omero.get("channels", []), itertools.cycle(_RGB_COLOURS)):
            channel["color"] = colour
    group.attrs.update({"omero": omero, "imswitch": {
        "derived": "stitched", "stitcher": "multiview-stitcher", "registered": registered}})


def build_multiview_stitched(
    grid: ExperimentGrid,
    out_dir: str,
    pixel_size: float = 1.0,
    register: bool = True,
    maximum_shift: float = 50.0,
    align_channel: int = 0,
) -> List[str]:
    """Stitch each timepoint into ``stitched_t<tp>.ome.zarr`` (C, Y, X pyramid).

    ``maximum_shift`` (µm) bounds how far registration may move a tile from its
    stage position; ``align_channel`` indexes the channels (R, G, B count as
    three for colour cameras).
    """
    import dask

    print("\n=== Stitching with multiview-stitcher (chunked OME-Zarr) ===")
    print(f"  pixel_size={pixel_size} um  register={register}  "
          f"maximum_shift={maximum_shift} um  align_channel={align_channel}")
    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []
    # Threads throughout: the worker count bounds the tiles and chunks in
    # memory, and multiview-stitcher would otherwise spawn a process pool for
    # the overlap graph, which a napari session should not do.
    with dask.config.set(scheduler="threads", num_workers=_workers()):
        for tp in grid.timepoints:
            images, rgb = _tile_images(grid, tp, pixel_size)
            if not images:
                continue
            key = _STAGE
            if register and len(images) > 1:
                channels = list(images[0]["scale0/image"].coords["c"].values)
                if not 0 <= align_channel < len(channels):
                    raise ValueError(f"align channel {align_channel} does not exist; "
                                     f"channels are {channels}")
                key = _register(images, align_channel, maximum_shift / pixel_size)
            store = os.path.join(out_dir, f"stitched_t{tp:04d}.ome.zarr")
            _fuse(images, key, store)
            _tag(store, rgb, registered=key == _REGISTERED)
            print(f"  Written: {store}  ({len(images)} tiles, {key} positions)")
            written.append(store)
    return written
