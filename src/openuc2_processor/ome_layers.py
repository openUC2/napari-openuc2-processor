"""OME-Zarr and OME-TIFF as napari layers: pixel size, stage position, channels, pyramid.

Works without napari-ome-zarr (left out of the dependencies, see pyproject.toml):

- OME-Zarr (OME-NGFF 0.4/0.5): every image group under the path, with ``scale``
  and ``translate`` from the NGFF transforms, channel names, colours and display
  ranges from ``omero``, and all resolution levels as a multiscale layer.
- OME-TIFF: the first series with its SubIFD pyramid, physical size, channel
  names and colours and the first plane's stage position from the OME-XML.

Positions are in the file's units (µm for ImSwitch), so tiles and overviews of
one run line up in the viewer.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

LayerData = Tuple[Any, Dict[str, Any], str]


def is_ome(path: str) -> bool:
    low = path.lower().rstrip("/")
    return low.endswith((".zarr", ".ome.tif", ".ome.tiff"))


def _colormap(hex_color: Optional[str], name: str):
    """A napari colormap from an RRGGBB colour; gray when there is none."""
    if not hex_color or len(hex_color.lstrip("#")) != 6:
        return "gray"
    from napari.utils.colormaps import Colormap
    rgb = [int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return Colormap([[0, 0, 0, 1], rgb + [1]], name=f"{name} #{hex_color.lstrip('#')}")


def _data_limits(levels, c_axis: Optional[int]) -> List[List[float]]:
    """Per-channel [min, max] of the smallest level: napari cannot estimate a
    lazy array split by channel and falls back to [0, 1]."""
    import numpy as np

    small = np.asarray(levels[-1])
    planes = [small] if c_axis is None else np.moveaxis(small, c_axis, 0)
    limits = []
    for plane in planes:
        lo, hi = (float(plane.min()), float(plane.max())) if plane.size else (0.0, 1.0)
        limits.append([lo, hi if hi > lo else lo + 1])
    return limits


def _channel_kwargs(names, colors, windows, levels, c_axis: int,
                    base: Dict[str, Any]) -> Dict[str, Any]:
    n = levels[0].shape[c_axis]
    names = (list(names) + [f"C{i}" for i in range(len(names), n)])[:n]
    colors = (list(colors) + [None] * n)[:n]
    if not (windows and len(windows) >= n):
        windows = _data_limits(levels, c_axis)
    kwargs = dict(base, channel_axis=c_axis, name=names if n > 1 else names[0])
    maps = [_colormap(c, nm) for c, nm in zip(colors, names)]
    kwargs["colormap"] = maps if n > 1 else maps[0]
    kwargs["contrast_limits"] = windows[:n] if n > 1 else windows[0]
    return kwargs


# --------------------------------------------------------------------------- #
# OME-Zarr
# --------------------------------------------------------------------------- #
def _zarr_image(path) -> Optional[LayerData]:
    import numpy as np

    from .processing.ngff import _ngff, _open, _transforms

    group = _open(str(path))
    attrs = dict(group.attrs)
    meta = _ngff(attrs)
    multiscale = meta["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in multiscale["axes"]]
    levels = [group[d["path"]] for d in multiscale["datasets"]]
    scale, offset = _transforms(multiscale, axes)
    channels = meta.get("omero", {}).get("channels", [])
    keep = [a for a in axes if a != "c"]
    base: Dict[str, Any] = {
        "scale": [float(scale.get(a, 1.0)) for a in keep],
        "translate": [float(offset.get(a, 0.0)) for a in keep],
        "multiscale": len(levels) > 1,
        "metadata": {"path": str(path), "imswitch": attrs.get("imswitch", {})},
    }
    data = levels if len(levels) > 1 else levels[0]
    if "c" not in axes:
        name = multiscale.get("name") or os.path.basename(str(path))
        return data, dict(base, name=name, contrast_limits=_data_limits(levels, None)[0]), \
            "image"
    windows = [[ch.get("window", {}).get("start"), ch.get("window", {}).get("end")]
               for ch in channels]
    full = [0, np.iinfo(levels[0].dtype).max] if levels[0].dtype.kind in "iu" else None
    # A window of the whole dtype range says nothing (no camera bit depth was
    # known), so the data range is used then.
    if not all(None not in w and w != full for w in windows):
        windows = []
    kwargs = _channel_kwargs([ch.get("label") for ch in channels],
                             [ch.get("color") for ch in channels], windows, levels,
                             axes.index("c"), base)
    return data, kwargs, "image"


def _read_zarr(path: str) -> List[LayerData]:
    from .processing.ngff import find_images

    return [layer for image in find_images(path) if (layer := _zarr_image(image))]


# --------------------------------------------------------------------------- #
# OME-TIFF
# --------------------------------------------------------------------------- #
def _as_list(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def _color(value) -> Optional[str]:
    """OME colours are signed RGBA integers; -1 is white."""
    if value is None:
        return None
    rgba = int(value) & 0xFFFFFFFF
    return f"{rgba >> 24 & 255:02X}{rgba >> 16 & 255:02X}{rgba >> 8 & 255:02X}"


def _read_tiff(path: str) -> List[LayerData]:
    import tifffile

    import zarr

    with tifffile.TiffFile(path) as tif:
        axes = tif.series[0].axes.upper()
        pixels = {}
        if tif.ome_metadata:
            image = tifffile.xml2dict(tif.ome_metadata)["OME"]["Image"]
            pixels = (_as_list(image)[0] or {}).get("Pixels", {})
    # Lazy: tiles are read when napari shows them, so a stitched canvas of
    # several GB opens at once. A pyramid is a group with one array per level.
    opened = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
    levels = [opened[k] for k in sorted(opened.array_keys(), key=int)] \
        if isinstance(opened, zarr.Group) else [opened]
    rgb = axes.endswith("S")
    px = float(pixels.get("PhysicalSizeX") or 1.0)
    py = float(pixels.get("PhysicalSizeY") or px)
    pz = float(pixels.get("PhysicalSizeZ") or 1.0)
    dt = float(pixels.get("TimeIncrement") or 1.0)
    plane = (_as_list(pixels.get("Plane")) or [{}])[0]
    position = {"X": plane.get("PositionX"), "Y": plane.get("PositionY"),
                "Z": plane.get("PositionZ")}
    unit_scale = {"T": dt, "Z": pz, "Y": py, "X": px}
    keep = [a for a in axes if a not in "CS"]
    base: Dict[str, Any] = {
        "scale": [unit_scale.get(a, 1.0) for a in keep],
        "translate": [float(position.get(a) or 0.0) for a in keep],
        "multiscale": len(levels) > 1, "rgb": rgb, "metadata": {"path": path},
    }
    data = levels if len(levels) > 1 else levels[0]
    name = os.path.basename(path)
    if rgb:
        return [(data, dict(base, name=name), "image")]
    if "C" not in axes:
        return [(data, dict(base, name=name, contrast_limits=_data_limits(levels, None)[0]),
                 "image")]
    channels = _as_list(pixels.get("Channel"))
    kwargs = _channel_kwargs([c.get("Name") for c in channels],
                             [_color(c.get("Color")) for c in channels], [], levels,
                             axes.index("C"), base)
    return [(data, kwargs, "image")]


def read_ome(path: str) -> List[LayerData]:
    """Layer data for an OME-Zarr path (image, plate or folder) or an OME-TIFF."""
    path = str(path).rstrip("/")
    if path.lower().endswith((".ome.tif", ".ome.tiff")):
        return _read_tiff(path)
    return _read_zarr(path)


def add_layers(viewer, path: str) -> list:
    """Add the OME image(s) at ``path`` to ``viewer``; returns the new layers."""
    layers = []
    for data, kwargs, layer_type in read_ome(path):
        added = getattr(viewer, f"add_{layer_type}")(data, **kwargs)
        layers.extend(added if isinstance(added, list) else [added])
    return layers
