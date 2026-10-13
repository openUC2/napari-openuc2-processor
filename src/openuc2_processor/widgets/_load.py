"""Helpers for loading downloaded / processed paths into a napari viewer."""

from __future__ import annotations

import glob
import os
import re
from typing import List

from ..ome_layers import add_layers, is_ome
from ..processing.ngff import find_images

_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
_DIGITS_RE = re.compile(r"(\d+)")


def is_viewable(path: str) -> bool:
    """True for files/dirs napari can reasonably display."""
    p = path.lower()
    if p.endswith(".zarr") or p.endswith(".ome.zarr"):
        return True
    return p.endswith(_IMAGE_EXTS)


def _natural_key(path: str):
    """Sort key ordering embedded numbers numerically (timepoint 2 before
    10) instead of lexicographically, as produced by e.g. '..._experiment0_2_...'
    vs '..._experiment0_10_...' directory names."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _DIGITS_RE.split(path)]


def open_path(viewer, path: str, as_stack: bool = False) -> List:
    """Open *path* in *viewer*. Returns the created layers (possibly empty).

    - OME-Zarr and OME-TIFF are added with their pixel size, stage position and
      channels (``ome_layers``); other ``.zarr`` dirs are handed to napari.
    - a directory of images is opened as separate layers (OME images at their
      stage positions), or as one stack when ``as_stack`` is set.
    - a single image file is opened directly.
    """
    if viewer is None or not path or not os.path.exists(path):
        return []
    try:
        if is_ome(path):
            layers = add_layers(viewer, path)
            if layers:
                return layers
        if os.path.isdir(path):
            low = path.lower()
            if low.endswith(".zarr") or low.endswith(".ome.zarr"):
                return viewer.open(path)
            by_ext: dict[str, list[str]] = {}
            for ext in _IMAGE_EXTS:
                found = glob.glob(os.path.join(path, f"*{ext}"))
                found += glob.glob(os.path.join(path, "**", f"*{ext}"), recursive=True)
                if found:
                    by_ext[ext] = sorted(set(found), key=_natural_key)
            if as_stack and by_ext:
                # napari's stack loader requires one consistent extension;
                # use the largest group (the actual timepoint series) and
                # skip incidental images of other types (e.g. report plots).
                imgs = max(by_ext.values(), key=len)
                return viewer.open(imgs, stack=True)
            imgs = sorted({p for group in by_ext.values() for p in group}, key=_natural_key)
            # OME images keep their stage positions, so the tiles of a run
            # line up as a mosaic; other images open as plain layers.
            ome = [str(p) for p in find_images(path)] + [p for p in imgs if is_ome(p)]
            plain = [p for p in imgs if not is_ome(p)]
            if not ome and not plain:
                return viewer.open(path)
            layers = [layer for p in ome for layer in add_layers(viewer, p)]
            return layers + (viewer.open(plain, stack=False) if plain else [])
        return viewer.open(path)
    except Exception as exc:  # pragma: no cover - viewer-dependent
        print(f"[openuc2-processor] could not open {path}: {exc}")
        return []
