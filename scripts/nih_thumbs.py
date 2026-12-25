"""Thumbnails of NIH ChestX-ray14 images, to find which NIH file each ChestX-Det image is.

ChestX-Det's file names are its own numbers, but its images are NIH ChestX-ray14 images, and NIH's file names carry
the patient ID (PPPPPPPP_FFF.png: patient, follow-up). With the NIH name come the patient ID, the view (PA or AP),
age, sex and the labels NIH mined from the reports. This script reads the images of an NIH list (by default the
official test list, from which ChestX-Det was drawn) straight from the image archives and keeps only a 32 x 32
thumbnail of each, made exactly as scripts/match_images.py makes them from the 512-pixel cache. Resumable.

python scripts/nih_thumbs.py --meta NIH_META_DIR --list test_list.txt --out cache/nih_test_thumbs.npz
"""
import argparse
import io
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.fetch_nih_bbox import remote_reader  # noqa: E402


def thumb(im, size=512, k=16):
    a = np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    t = a.reshape(size // k, k, size // k, k).mean(axis=(1, 3)).ravel()
    return ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--list", default="test_list.txt")
    ap.add_argument("--images", default=None, help="local folder with the NIH PNGs (default: read the HF zips)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--skip-no-finding", action="store_true",
                    help="skip images NIH labels 'No Finding' (ChestX-Det has none of them)")
    a = ap.parse_args()
    names = [l.strip() for l in open(os.path.join(a.meta, a.list)) if l.strip()]
    if a.skip_no_finding:
        import csv
        nf = {r["Image Index"] for r in csv.DictReader(open(os.path.join(a.meta, "Data_Entry_2017_v2020.csv")))
              if r["Finding Labels"] == "No Finding"}
        names = [n for n in names if n not in nf]
    done_names, done = [], []
    if os.path.exists(a.out):
        z = np.load(a.out)
        done_names, done = list(z["names"]), list(z["thumbs"])
        print("resuming after", len(done_names), "images", flush=True)
    seen = set(done_names)
    todo = [n for n in names if n not in seen]
    if not todo:
        print("all", len(names), "thumbnails already made", flush=True)
        return
    read = (lambda n: open(os.path.join(a.images, n), "rb").read()) if a.images else remote_reader()
    t0 = time.time()
    for i, n in enumerate(todo):
        done.append(thumb(Image.open(io.BytesIO(read(n)))))
        done_names.append(n)
        if (i + 1) % a.save_every == 0 or i + 1 == len(todo):
            tmp = a.out + ".tmp.npz"
            np.savez(tmp, names=np.array(done_names), thumbs=np.stack(done))
            os.replace(tmp, a.out)
            print(f"{i + 1}/{len(todo)} new images ({len(done_names)} in all), {(time.time() - t0) / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
