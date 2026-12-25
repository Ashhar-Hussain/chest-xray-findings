"""Find the NIH ChestX-ray14 file behind every ChestX-Det image, and with it the patient, view and report labels.

Each ChestX-Det image (train and test caches) is compared by thumbnail correlation with every image of the NIH
official test list (scripts/nih_thumbs.py). The same radiograph correlates above 0.995 and different ones below
0.98, so a match is unambiguous; as a check, ChestX-Det's own numbers must then rise in the same order as the NIH
test list. Writes one row per ChestX-Det image with the NIH metadata.

python scripts/map_to_nih.py --cache CACHE --thumbs CACHE/nih_test_thumbs.npz --meta NIH_META_DIR \
    --out results/chestxdet_to_nih.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.match_images import thumbs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--thumbs", required=True)
    ap.add_argument("--meta", required=True, help="folder with Data_Entry_2017_v2020.csv")
    ap.add_argument("--threshold", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.thumbs)
    nih_names = list(z["names"])
    T = z["thumbs"].astype(np.float32)
    T /= np.sqrt(T.shape[1])
    meta = {r["Image Index"]: r for r in csv.DictReader(open(os.path.join(a.meta, "Data_Entry_2017_v2020.csv")))}
    rows, unmatched, second = [], 0, []
    for split in ("train", "test"):
        arr = np.load(os.path.join(a.cache, f"{split}_{a.size}.npy"), mmap_mode="r")
        ann = json.load(open(os.path.join(a.cache, f"{split}_{a.size}.json")))["images"]
        C = thumbs(arr) @ T.T
        order = np.argsort(-C, axis=1)[:, :2]
        for i, an in enumerate(ann):
            j, j2 = order[i]
            best = float(C[i, j])
            second.append(float(C[i, j2]))
            if best < a.threshold:
                unmatched += 1
                rows.append({"split": split, "image_id": an["image_id"], "nih_image": "", "corr": round(best, 4)})
                continue
            m = meta[nih_names[j]]
            rows.append({"split": split, "image_id": an["image_id"], "nih_image": nih_names[j], "corr": round(best, 4),
                         "patient_id": int(m["Patient ID"]), "follow_up": int(m["Follow-up #"]),
                         "view": m["View Position"], "age": int(m["Patient Age"]), "sex": m["Patient Gender"],
                         "nih_labels": m["Finding Labels"]})
    matched = [r for r in rows if r["nih_image"]]
    pos = {n: k for k, n in enumerate(nih_names)}
    seq = [pos[r["nih_image"]] for r in sorted(matched, key=lambda r: int(r["image_id"]))]
    rises = sum(b > a_ for a_, b in zip(seq, seq[1:]))
    dup = len(matched) - len({r["nih_image"] for r in matched})
    print(f"{len(matched)} of {len(rows)} ChestX-Det images matched (corr >= {a.threshold}); {unmatched} not matched; "
          f"{dup} NIH images matched twice; order check: {rises} of {len(seq) - 1} steps rise; "
          f"second-best correlation at most {max(second):.3f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    keys = ["split", "image_id", "nih_image", "corr", "patient_id", "follow_up", "view", "age", "sex", "nih_labels"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print("saved", a.out)


if __name__ == "__main__":
    main()
