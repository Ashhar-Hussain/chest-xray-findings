"""ChestX-Det: 3,578 frontal chest radiographs from NIH ChestX-ray14 (1024 x 1024, 8-bit), boxes for 13 findings
drawn by three board-certified radiologists, official train (3,025) and test (553) splits.

prepare() decodes every image once, resizes it to a square of `size` pixels and stores the split as one uint8
array (memory-mapped in training), with the boxes scaled to the same size in a JSON file.
"""
import glob
import io
import json
import os

import numpy as np

CLASSES = ["Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule", "Effusion", "Emphysema",
           "Fibrosis", "Fracture", "Mass", "Nodule", "Pleural Thickening", "Pneumothorax"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}   # labels 1..13 in the detector; 0 is background


def read_split(root, split):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "data", f"{split}-*.parquet"))):
        for r in pq.read_table(f, columns=["image_id", "image", "annotation_json", "width", "height"]).to_pylist():
            a = json.loads(r["annotation_json"])
            rows.append({"image_id": str(r["image_id"]), "png": r["image"]["bytes"], "width": r["width"],
                         "height": r["height"], "boxes": a["boxes"], "labels": [CLASS_ID[s] for s in a["syms"]]})
    return rows


def prepare(root, out, size=512):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    for split in ("train", "test"):
        rows = read_split(root, split)
        arr = np.lib.format.open_memmap(os.path.join(out, f"{split}_{size}.npy"), mode="w+", dtype=np.uint8,
                                        shape=(len(rows), size, size))
        ann = []
        for i, r in enumerate(rows):
            im = Image.open(io.BytesIO(r["png"])).convert("L")
            sx, sy = size / im.width, size / im.height
            arr[i] = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))
            boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in r["boxes"]]
            ann.append({"index": i, "image_id": r["image_id"], "boxes": boxes, "labels": r["labels"],
                        "orig_size": [r["width"], r["height"]]})
        arr.flush()
        json.dump({"size": size, "classes": CLASSES, "images": ann}, open(os.path.join(out, f"{split}_{size}.json"), "w"))
        print(split, len(rows), "images", sum(len(a["labels"]) for a in ann), "boxes", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with data/{train,test}-*.parquet of MedOtter/ChestX-Det")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    prepare(a.root, a.out, a.size)
