"""Tests for cxr.dicom_io on DICOM files written here, so every case is known exactly:
MONOCHROME1 against MONOCHROME2, rescale slope and intercept, window center and width (LINEAR, LINEAR_EXACT and
SIGMOID), a VOI LUT, signed 16-bit pixels, imager pixel spacing, and a colour image that must be refused.

python -m pytest tests  (or: python tests/test_dicom.py)
"""
import os
import sys

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.dicom_io import read_radiograph, resample_to_spacing, window  # noqa: E402


def make(arr, photometric="MONOCHROME2", bits=12, signed=False, **tags):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"     # Digital X-Ray Image Storage, for presentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits, bits - 1
    ds.PixelRepresentation = 1 if signed else 0
    ds.PixelData = arr.astype(np.int16 if signed else np.uint16).tobytes()
    for k, v in tags.items():
        setattr(ds, k, v)
    return ds


def ramp(lo=0, hi=4095, shape=(64, 64)):
    return np.linspace(lo, hi, shape[0] * shape[1]).reshape(shape).round()


def test_monochrome1_is_inverted():
    a = ramp()
    r2 = read_radiograph(make(a, "MONOCHROME2"))
    r1 = read_radiograph(make(a.max() - a, "MONOCHROME1"))
    assert r2.windowed_by == r1.windowed_by == "percentile"
    assert np.allclose(r1.image, r2.image, atol=1e-6)
    assert r2.image[-1, -1] > r2.image[0, 0]          # the high stored value is bright in MONOCHROME2


def test_rescale_then_window_linear():
    a = ramp()                                        # stored 0..4095
    ds = make(a, RescaleSlope=2, RescaleIntercept=-1024, WindowCenter=1000, WindowWidth=2001)
    r = read_radiograph(ds)
    m = a * 2 - 1024                                  # modality values
    expect = np.clip((m - (1000 - 0.5)) / 2000 + 0.5, 0, 1)
    assert r.windowed_by == "window"
    assert np.allclose(r.image, expect, atol=1e-6)
    assert window(np.array([1000 - 0.5 - 1000.0]), 1000, 2001)[0] == 0.0
    assert window(np.array([1000 - 0.5 + 1000.0 + 1]), 1000, 2001)[0] == 1.0


def test_window_functions():
    x = np.array([-100.0, 0.0, 100.0])
    assert np.allclose(window(x, 0, 200, "LINEAR_EXACT"), [0.0, 0.5, 1.0])
    s = window(x, 0, 200, "SIGMOID")
    assert np.isclose(s[1], 0.5) and s[0] < 0.5 < s[2]
    assert list(window(np.array([0.0, 1.0]), 1, 1)) == [0.0, 1.0]   # width 1: a threshold at center - 0.5


def test_multivalued_window_uses_the_first():
    a = ramp()
    ds = make(a, WindowCenter=[2048, 500], WindowWidth=[4096, 100])
    r = read_radiograph(ds)
    assert np.allclose(r.image, window(a.astype(np.float32), 2048, 4096), atol=1e-6)


def test_voi_lut_sequence():
    a = ramp(0, 4095)
    item = Dataset()
    item.LUTDescriptor = [4096, 0, 12]
    item.LUTData = list((np.arange(4096) // 2).astype(int))          # a LUT that halves the values
    ds = make(a, VOILUTSequence=Sequence([item]))
    r = read_radiograph(ds)
    assert r.windowed_by == "VOI LUT"
    assert np.allclose(r.image, (a // 2) / 4095, atol=1e-6)


def test_signed_pixels():
    a = ramp(-2000, 2000)
    r = read_radiograph(make(a, bits=16, signed=True))
    assert 0.0 <= r.image.min() and r.image.max() <= 1.0
    assert r.image[-1, -1] > r.image[0, 0]


def test_imager_pixel_spacing_and_resampling():
    r = read_radiograph(make(ramp(), ImagerPixelSpacing=[0.2, 0.2]))
    assert r.pixel_spacing == (0.2, 0.2)
    out, (sy, sx) = resample_to_spacing(r, 0.4)
    assert out.shape == (32, 32) and np.isclose(sy, 0.5) and np.isclose(sx, 0.5)


def test_colour_is_refused():
    ds = make(ramp(), "RGB")
    try:
        read_radiograph(ds)
    except ValueError:
        return
    raise AssertionError("an RGB image was accepted")


def test_round_trip_through_a_file(tmp_path=None):
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    p = os.path.join(str(d), "x.dcm")
    make(ramp(), "MONOCHROME1", WindowCenter=2048, WindowWidth=4096).save_as(p, enforce_file_format=True)
    r = read_radiograph(p)
    assert r.photometric == "MONOCHROME1" and r.windowed_by == "window"
    assert r.image[0, 0] > r.image[-1, -1]            # MONOCHROME1: the low stored value is the bright one


def test_real_agfa_cr_matches_pydicom():
    """Three real computed radiography files from an Agfa CR system (shipped with pydicom; MONOCHROME1, 12-bit,
    rescale slope and intercept, a window): the output must equal pydicom's own modality and VOI LUT functions."""
    from pydicom.data import get_testdata_files
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
    files = [f for f in get_testdata_files() if os.path.basename(f) in ("6154", "6247", "6278")]
    assert len(files) == 3
    for f in files:
        ds = pydicom.dcmread(f)
        assert ds.Modality == "CR" and ds.PhotometricInterpretation == "MONOCHROME1"
        v = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds, index=0)
        lo = float(ds.RescaleIntercept)                                   # pydicom's output range for a window
        hi = (2 ** ds.BitsStored - 1) * float(ds.RescaleSlope) + lo
        ref = 1.0 - (v - lo) / (hi - lo)                                   # MONOCHROME1: invert
        assert np.allclose(read_radiograph(f).image, ref, atol=1e-6)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
