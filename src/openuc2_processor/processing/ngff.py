"""OME-Zarr input: OME-NGFF images (0.4 or 0.5) as tiles for the processors.

Every plane (t, c, z) of an image becomes one ``TileInfo``: ``filepath`` is the
image group, ``plane`` the index into its full-resolution array, x/y the field
centre and z the plane position, in µm x 1000 like the TIFF names. Positions
come from the NGFF ``translation`` (top-left pixel) and ``scale``, channel names
from ``omero``, so no file-name convention is needed.

ImSwitch (Aufgaben) tags its images with ``attrs["imswitch"]``: tiles of the
same capture node and position form one region; derived images (stitched
mosaics, overviews) are skipped. Other NGFF images are one region of tiles.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _open(path: str):
    import zarr
    return zarr.open_group(str(path), mode="r")


def _ngff(attrs: dict) -> dict:
    """NGFF metadata of a group: 0.5 nests it under "ome", 0.4 keeps it at the top."""
    return attrs.get("ome", attrs)


def find_images(root: str) -> List[Path]:
    """Every NGFF image group at or below ``root`` (plates and wells are walked)."""
    images = []
    for dirpath, dirnames, filenames in os.walk(root):
        if ".zattrs" not in filenames and "zarr.json" not in filenames:
            continue
        try:
            attrs = dict(_open(dirpath).attrs)
        except Exception:
            continue
        if "multiscales" in _ngff(attrs):
            images.append(Path(dirpath))
            dirnames[:] = []   # resolution levels are not images
        dirnames.sort()
    return sorted(images)


@lru_cache(maxsize=64)
def _level0(path: str):
    group = _open(path)
    multiscale = _ngff(dict(group.attrs))["multiscales"][0]
    return group[multiscale["datasets"][0]["path"]]


def read_plane(path: str, plane: Tuple[int, ...]) -> np.ndarray:
    """One 2-D plane of an image's full-resolution array."""
    return np.asarray(_level0(path)[plane])


def _transforms(multiscale: dict, axes: List[str]) -> Tuple[dict, dict]:
    scale, translation = [1.0] * len(axes), [0.0] * len(axes)
    for transform in multiscale["datasets"][0].get("coordinateTransformations", []):
        if transform["type"] == "scale":
            scale = transform["scale"]
        elif transform["type"] == "translation":
            translation = transform["translation"]
    return dict(zip(axes, scale)), dict(zip(axes, translation))


def image_tiles(path: Path, start_iterator: int = 0) -> list:
    """The planes of one image as TileInfo records (none for derived images)."""
    from .engine import TileInfo

    group = _open(str(path))
    attrs = dict(group.attrs)
    tag = attrs.get("imswitch", {})
    if tag.get("derived"):
        return []
    meta = _ngff(attrs)
    multiscale = meta["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in multiscale["axes"]]
    shape = dict(zip(axes, _level0(str(path)).shape))
    scale, offset = _transforms(multiscale, axes)
    px = float(scale.get("x", 1.0))
    cx = offset.get("x", 0.0) + shape.get("x", 1) * px / 2
    cy = offset.get("y", 0.0) + shape.get("y", 1) * float(scale.get("y", px)) / 2
    labels = [c.get("label") for c in meta.get("omero", {}).get("channels", [])]
    region = "_".join(str(v) for v in (tag.get("node"), tag.get("position")) if v)
    tiles = []
    for t, c, z in np.ndindex(shape.get("t", 1), shape.get("c", 1), shape.get("z", 1)):
        index = {"t": t, "c": c, "z": z}
        z_um = offset.get("z", 0.0) + z * float(scale.get("z", 1.0))
        tiles.append(TileInfo(
            filepath=str(path), timestamp="", x=round(cx * 1000), y=round(cy * 1000),
            z=round(z_um * 1000), c_idx=c,
            channel=(labels[c] if c < len(labels) and labels[c] else f"C{c}"),
            iterator=start_iterator, power=0, timepoint=t, region=region,
            plane=tuple(index[a] for a in axes if a in index), pixel_size_um=px))
    return tiles


def discover_ngff(input_dir: str) -> list:
    """Tiles of every NGFF image under ``input_dir``, with grid indices per region."""
    from .engine import assign_grid_indices

    tiles = []
    for i, path in enumerate(find_images(input_dir)):
        tiles.extend(image_tiles(path, start_iterator=i))
    if tiles:
        print(f"Discovered {len(tiles)} planes in {len(set(t.filepath for t in tiles))} "
              f"OME-Zarr image(s)")
        assign_grid_indices(tiles, None)
    return tiles
