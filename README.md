# napari-openuc2-processor

A self-contained [napari](https://napari.org) plugin to **download** and
**process** openUC2 / ImSwitch microscopy datasets.

```bash
pip install -e .
# open the downloader pre-filled with a source:
napari --plugin openuc2-processor 13457227.zarr
napari --plugin openuc2-processor "http://HOST:PORT/imswitch/api/FileManager/download/recordings/exp.ome.zarr"
napari --plugin openuc2-processor /path/to/local/tiles
# show a local OME-Zarr / OME-TIFF (pixel size, stage position, channels):
napari --plugin openuc2-processor /path/to/run/stitched.ome.tif
```

## Features

- **Dataset Downloader** widget
  - Source can be a **local path**, a **full http(s) URL**, or a **bare numeric
    ID** (resolved against a configurable base — Zenodo by default).
  - Configurable storage directory (default `~/Downloads`, "Change…" button).
  - Progress bar with **Start / Stop / Restart**.
  - Optional "load into napari as a stack/layer when done".
- **OME viewing** without napari-ome-zarr: a local OME-Zarr (image, plate or
  folder of images) or OME-TIFF opens with its pixel size, stage position,
  channel names and colours, display range and resolution pyramid, so the
  tiles of an ImSwitch run line up as a mosaic. The pixels are read lazily.
- **Dataset Processor** widget — a GUI over the ImSwitch tile-conversion engine
  (multiview stitching (default), composite, stitch, mip, mip-composite, focus,
  tile-config, timelapse, timelapse-mip, ashlar). Pick an input folder, select
  modes, run, and optionally visualize the results in napari (otherwise they
  are just saved).

## Stitching

The default mode, **Stitch (multiview-stitcher, low memory)**, stitches with
[multiview-stitcher](https://github.com/multiview-stitcher/multiview-stitcher)
and never holds the mosaic in memory:

- Tiles are read lazily, one task per file. Their positions come from the stage
  (TIFF file names or OME-Zarr translations), the pixel size from the OME-Zarr
  metadata or the *Pixel size* field.
- *Register overlaps* (on by default) aligns neighbouring tiles by phase
  correlation on the align channel and places all of them with one sparse
  least-squares solve. A pair whose shift exceeds *Max shift* or whose overlap
  hardly correlates (blank glass) is left out, so such tiles follow their other
  neighbours or keep their stage position. Off: tiles go where the stage put them.
- The mosaic is fused chunk by chunk (up to 1024 x 1024 px and no larger than a
  tile, up to 8 threads) straight into
  `converted/multiview/stitched_t<timepoint>.ome.zarr`, an OME-Zarr 0.4 pyramid
  in the stage frame (µm). napari opens it lazily at its stage position, on top
  of the raw tiles; colour-camera tiles become R, G and B channels shown as one
  colour image.
- Memory is bounded by the chunks in flight and the tiles they read, not by the
  mosaic. Peak resident memory above the imports (`getrusage`), synthetic
  2048 x 2448 RGB tiles, 10 % overlap, registration on, 10-core laptop:

  | Mosaic | multiview-stitcher | ashlar |
  |---|---|---|
  | 6 x 6 tiles, 0.4 GB | 0.9 GB, 33 s | 1.9 GB, 100 s |
  | 12 x 12 tiles, 1.7 GB | 0.9 GB, 133 s | 5.5 GB, 328 s |

**Ashlar** (*Ashlar stitch*) stays selectable for one OME-TIFF file per
timepoint (plus an 8-bit RGB TIFF), for tools that do not read OME-Zarr. It
holds the whole mosaic in memory, as do the grid modes (stitch, mip, focus,
timelapse), which place tiles without registration.

## Extending

- **New processing mode:** add one `Processor` entry to
  `openuc2_processor/processing/registry.py`. The engine call and the widget
  checkbox appear automatically.
- **New download source:** add a `Source` subclass under
  `openuc2_processor/sources/` and register it in `resolve_source`.

The processing engine is vendored from
`scripts/convert_experiment_tiffs.py` in the ImSwitch repo and kept in sync
manually; the standalone CLI script remains usable on its own.
