"""OME-Zarr / OME-TIFF open as napari layers with pixel size, position and channels."""
import numpy as np
import pytest
import tifffile

napari = pytest.importorskip("napari")
zarr = pytest.importorskip("zarr")

from napari.components import ViewerModel  # noqa: E402

from openuc2_processor._reader import napari_get_reader  # noqa: E402
from openuc2_processor.ome_layers import add_layers  # noqa: E402
from openuc2_processor.widgets._load import open_path  # noqa: E402

DATA = np.arange(2 * 3 * 64 * 80, dtype=np.uint16).reshape(2, 3, 64, 80)   # CZYX


def _ome_tiff(path):
    """A CZYX OME-TIFF with a 2-level SubIFD pyramid, like ImSwitch's save_image."""
    meta = {"axes": "CZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeZ": 2.0,
            "Channel": {"Name": ["LED", "Laser488"], "Color": [-1, 16711935]},
            "Plane": {"PositionX": [100.0] * 6, "PositionY": [200.0] * 6,
                      "PositionZ": [5.0] * 6}}
    with tifffile.TiffWriter(path, bigtiff=True) as tif:
        tif.write(DATA, subifds=1, metadata=meta)
        tif.write(DATA[..., ::2, ::2], subfiletype=1)
    return str(path)


def _ome_zarr(path, window_end):
    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    for level, data in enumerate((DATA[None], DATA[None, ..., ::2, ::2])):
        group.create_array(str(level), data=data,
                           chunk_key_encoding={"name": "v2", "separator": "/"})
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}] + \
           [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    group.attrs["multiscales"] = [{"version": "0.4", "axes": axes, "datasets": [
        {"path": str(level), "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, 1.0, 2.0, 0.5 * 2 ** level, 0.5 * 2 ** level]},
            {"type": "translation", "translation": [0, 0, 5.0, 200.0, 100.0]}]}
        for level in range(2)]}]
    window = {"min": 0, "max": window_end, "start": 0, "end": window_end}
    group.attrs["omero"] = {"version": "0.4", "channels": [
        {"label": "LED", "color": "FFFFFF", "window": window},
        {"label": "Laser488", "color": "00FF00", "window": window}]}
    return str(path)


def _check(layers, spatial_scale, spatial_translate):
    assert [layer.name for layer in layers] == ["LED", "Laser488"]
    for layer in layers:
        assert layer.multiscale and len(layer.data) == 2
        assert list(layer.scale[-3:]) == spatial_scale
        assert list(layer.translate[-3:]) == spatial_translate
    assert layers[1].colormap.colors[-1][:3].tolist() == [0.0, 1.0, 0.0]


def test_ome_tiff_layers(tmp_path):
    layers = add_layers(ViewerModel(), _ome_tiff(tmp_path / "s.ome.tif"))
    _check(layers, [2.0, 0.5, 0.5], [5.0, 200.0, 100.0])
    # lazy data: the display range comes from the small level, not napari's [0, 1]
    assert layers[0].contrast_limits[1] > 1


def test_ome_zarr_layers_use_window_unless_full_range(tmp_path):
    layers = add_layers(ViewerModel(), _ome_zarr(tmp_path / "a.ome.zarr", 4095))
    _check(layers, [2.0, 0.5, 0.5], [5.0, 200.0, 100.0])
    assert layers[0].contrast_limits == [0, 4095]
    layers = add_layers(ViewerModel(), _ome_zarr(tmp_path / "b.ome.zarr", 65535))
    assert layers[0].contrast_limits[1] < 65535          # data range instead


def test_reader_and_open_path_show_local_ome(tmp_path):
    path = _ome_tiff(tmp_path / "s.ome.tif")
    reader = napari_get_reader(path)
    assert reader.__name__ == "ome_reader"
    data, kwargs, layer_type = reader(path)[0]
    assert layer_type == "image" and kwargs["channel_axis"] == 0
    assert napari_get_reader("13457227.zarr").__name__ == "reader_function"   # remote id
    assert len(open_path(ViewerModel(), path)) == 2


def test_run_folder_opens_ome_images_at_their_positions(tmp_path):
    _ome_zarr(tmp_path / "a.ome.zarr", 4095)
    _ome_tiff(tmp_path / "stitched.ome.tif")
    layers = open_path(ViewerModel(), str(tmp_path))
    assert len(layers) == 4
    assert all(list(layer.translate[-2:]) == [200.0, 100.0] for layer in layers)
