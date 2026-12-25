"""The second set of radiologist boxes: NIH ChestX-ray14's BBox_List_2017 (984 boxes on 880 images, 8 findings).

These boxes were drawn at the NIH Clinical Center, by different radiologists and to a different protocol than
ChestX-Det's, on images from the same collection. This script reads only those 880 images, straight out of the
image archives (a local NIH folder, or the zip files of the Hugging Face copy, read by HTTP range requests, so the
45 GB collection is never downloaded), resizes them like cxr/data.py and stores them in the same format:

  OUT/nih_bbox_512.npy   uint8, (880, 512, 512)
  OUT/nih_bbox_512.json  {"size", "classes", "images": [{index, image_id, boxes, labels, nih_labels, patient_id,
                          view, follow_up, nlp_labels}]}

Only the 6 findings that ChestX-Det also has (Atelectasis, Cardiomegaly, Effusion, Mass, Nodule, Pneumothorax) get a
label index; Infiltrate and Pneumonia boxes are kept in nih_labels but have no ChestX-Det class.

python scripts/fetch_nih_bbox.py --meta NIH_META_DIR --out cache            # from the Hugging Face copy
python scripts/fetch_nih_bbox.py --meta NIH_META_DIR --images NIH_IMAGES --out cache   # from a local folder
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASS_ID, CLASSES  # noqa: E402

HF_REPO = "datasets/alkzar90/NIH-Chest-X-ray-dataset"


def remote_reader():
    """name -> PNG bytes, from the 12 zip archives of the Hugging Face copy (random access over HTTP)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    where, zips = {}, {}
    for k in range(1, 13):
        z = zipfile.ZipFile(fs.open(f"{HF_REPO}/data/images/images_{k:03d}.zip", "rb", block_size=2 ** 20))
        zips[k] = z
        for n in z.namelist():
            if n.startswith("images/") and n.endswith(".png"):
                where[n.split("/")[-1]] = (k, n)
    return lambda name: zips[where[name][0]].read(where[name][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="folder with BBox_List_2017.csv and Data_Entry_2017_v2020.csv")
    ap.add_argument("--images", default=None, help="local folder with the NIH PNGs (default: read the HF zips)")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()

    boxes = {}
    with open(os.path.join(a.meta, "BBox_List_2017.csv")) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            x, y, w, h = map(float, row[2:6])
            boxes.setdefault(row[0], []).append((row[1], [x, y, x + w, y + h]))
    meta = {row["Image Index"]: row for row in csv.DictReader(open(os.path.join(a.meta, "Data_Entry_2017_v2020.csv")))}
    names = sorted(boxes)

    read = (lambda n: open(os.path.join(a.images, n), "rb").read()) if a.images else remote_reader()
    os.makedirs(a.out, exist_ok=True)
    arr = np.lib.format.open_memmap(os.path.join(a.out, f"nih_bbox_{a.size}.npy"), mode="w+", dtype=np.uint8,
                                    shape=(len(names), a.size, a.size))
    ann, t0 = [], time.time()
    nih_name = {"Infiltrate": "Infiltrate", "Pneumonia": "Pneumonia"}
    for i, n in enumerate(names):
        im = Image.open(io.BytesIO(read(n))).convert("L")
        s = a.size / im.width
        arr[i] = np.asarray(im.resize((a.size, a.size), Image.Resampling.BILINEAR))
        m = meta[n]
        b, lab, nih = [], [], []
        for finding, xyxy in boxes[n]:
            nih.append(finding)
            if finding in CLASS_ID:
                b.append([v * s for v in xyxy])
                lab.append(CLASS_ID[finding])
            else:
                assert finding in nih_name, finding
        ann.append({"index": i, "image_id": n, "boxes": b, "labels": lab, "nih_labels": nih,
                    "nih_boxes": [[v * s for v in xyxy] for _, xyxy in boxes[n]],
                    "patient_id": int(m["Patient ID"]), "follow_up": int(m["Follow-up #"]),
                    "view": m["View Position"], "nlp_labels": m["Finding Labels"].split("|"),
                    "orig_size": [im.width, im.height]})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(names)} images, {time.time() - t0:.0f} s", flush=True)
    arr.flush()
    json.dump({"size": a.size, "classes": CLASSES, "source": "NIH ChestX-ray14 BBox_List_2017", "images": ann},
              open(os.path.join(a.out, f"nih_bbox_{a.size}.json"), "w"))
    print(len(names), "images,", sum(len(x["labels"]) for x in ann), "boxes of shared findings", flush=True)


if __name__ == "__main__":
    main()
