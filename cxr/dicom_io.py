"""Reading a chest radiograph from DICOM into an array a detector can use.

The order follows the grayscale pipeline of the DICOM standard (PS3.4 N.2):
1. stored values -> modality values, with Rescale Slope / Intercept or a Modality LUT;
2. modality values -> display values with the file's VOI LUT, or its first Window Center / Width with the
   VOI LUT Function (LINEAR, LINEAR_EXACT or SIGMOID, PS3.3 C.11.2.1.2), or, when the file has neither, the
   0.5th to 99.5th percentile of the image;
3. MONOCHROME1 images, where a higher value is darker, are inverted, so bone is bright in every image;
4. optionally, resampling to a fixed pixel spacing, so that a finding of the same size in millimetres has the same
   size in pixels on every detector.
pydicom decodes Bits Stored, Pixel Representation and compressed transfer syntaxes; nothing here assumes 8 or 16
bits.
"""
from dataclasses import dataclass

import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi


@dataclass
class Radiograph:
    image: np.ndarray          # float32 in [0, 1], bright = dense (bone), shape (rows, cols)
    pixel_spacing: tuple       # (row, col) in mm, or None when the file does not say
    photometric: str           # as stored, e.g. MONOCHROME1
    windowed_by: str           # "VOI LUT", "window" or "percentile"
    bits_stored: int


def _first(v):
    return float(v[0]) if isinstance(v, pydicom.multival.MultiValue) else float(v)


def window(x, center, width, function="LINEAR"):
    """VOI windowing to [0, 1] (PS3.3 C.11.2.1.2)."""
    function = (function or "LINEAR").upper()
    if function == "LINEAR_EXACT":
        return np.clip((x - center) / max(width, 1e-6) + 0.5, 0.0, 1.0)
    if function == "SIGMOID":
        return 1.0 / (1.0 + np.exp(-4.0 * (x - center) / max(width, 1e-6)))
    if width <= 1:                                   # LINEAR with width 1 is a threshold at center - 0.5
        return (x > center - 0.5).astype(np.float32)
    return np.clip((x - (center - 0.5)) / (width - 1) + 0.5, 0.0, 1.0)


def _pixel_spacing(ds):
    for tag in ("PixelSpacing", "ImagerPixelSpacing"):   # DX and CR files often carry only the imager spacing
        v = getattr(ds, tag, None)
        if v is not None and len(v) == 2:
            return float(v[0]), float(v[1])
    return None


def read_radiograph(path_or_ds, low_pct=0.5, high_pct=99.5):
    ds = path_or_ds if isinstance(path_or_ds, pydicom.Dataset) else pydicom.dcmread(path_or_ds)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError(f"not a grayscale radiograph: PhotometricInterpretation {photometric}")
    arr = ds.pixel_array
    if arr.ndim != 2:
        raise ValueError(f"expected one frame, got shape {arr.shape}")
    x = apply_modality_lut(arr, ds).astype(np.float32)
    if "VOILUTSequence" in ds:
        item = ds.VOILUTSequence[0]
        out_bits = int(item.LUTDescriptor[2])
        x = apply_voi(x, ds, index=0).astype(np.float32) / (2 ** out_bits - 1)
        windowed_by = "VOI LUT"
    elif "WindowCenter" in ds and "WindowWidth" in ds:
        x = window(x, _first(ds.WindowCenter), _first(ds.WindowWidth), getattr(ds, "VOILUTFunction", "LINEAR"))
        windowed_by = "window"
    else:
        lo, hi = np.percentile(x, [low_pct, high_pct])
        x = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        windowed_by = "percentile"
    x = x.astype(np.float32)
    if photometric == "MONOCHROME1":
        x = 1.0 - x
    return Radiograph(x, _pixel_spacing(ds), photometric, windowed_by, int(getattr(ds, "BitsStored", 0)) or None)


def resample_to_spacing(r: Radiograph, target_mm=0.5):
    """Resize so that one pixel is target_mm wide; returns the image and the scale factors (row, col)."""
    if r.pixel_spacing is None:
        return r.image, (1.0, 1.0)
    from PIL import Image
    sy, sx = r.pixel_spacing[0] / target_mm, r.pixel_spacing[1] / target_mm
    h, w = r.image.shape
    size = (max(1, round(w * sx)), max(1, round(h * sy)))
    out = np.asarray(Image.fromarray(r.image.astype(np.float32), mode="F").resize(size, Image.Resampling.BOX))
    return out, (sy, sx)
