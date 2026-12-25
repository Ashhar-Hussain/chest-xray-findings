"""Find the NIH ChestX-ray14 file behind every ChestX-Det image, and with it the patient, view and report labels.

Each ChestX-Det image (train and test caches) is compared by thumbnail correlation with the NIH images
(scripts/nih_thumbs.py for the official test list, scripts/nih_thumbs_parquet.py for the train/val list). The same
radiograph correlates at 0.9998 or more and every other image at most 0.987, so a match is unambiguous. As a check,
ChestX-Det's own numbers rise in the order of NIH's file names for all but a few pairs. Writes one row per
ChestX-Det image with the NIH metadata.

python scripts/map_to_nih.py --cache CACHE --thumbs CACHE/nih_test_thumbs.npz CACHE/nih_trainval_thumbs.npz \
    --meta NIH_META_DIR --out results/chestxdet_to_nih.csv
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
    ap.add_argument("--thumbs", required=True, nargs="+", help="one or more thumbnail files (test list, train/val)")
    ap.add_argument("--meta", required=True, help="folder with Data_Entry_2017_v2020.csv")
    ap.add_argument("--threshold", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nih_names, parts = [], []
    for f in a.thumbs:
        z = np.load(f)
        nih_names += list(z["names"])
        parts.append(z["thumbs"].astype(np.float32))
    T = np.concatenate(parts)
    T /= np.sqrt(T.shape[1])
    meta = {r["Image Index"]: r for r in csv.DictReader(open(os.path.join(a.meta, "Data_Entry_2017_v2020.csv")))}
    cand, second = [], []
    for split in ("train", "test"):
        arr = np.load(os.path.join(a.cache, f"{split}_{a.size}.npy"), mmap_mode="r")
        ann = json.load(open(os.path.join(a.cache, f"{split}_{a.size}.json")))["images"]
        A = thumbs(arr)
        for s0 in range(0, len(ann), 256):               # in chunks, to keep memory small
            C = A[s0:s0 + 256] @ T.T
            o = np.argpartition(-C, 2, axis=1)[:, :3]
            v = np.take_along_axis(C, o, axis=1)
            k = np.argsort(-v, axis=1)
            o, v = np.take_along_axis(o, k, axis=1), np.take_along_axis(v, k, axis=1)
            for i in range(len(o)):
                cand.append((split, ann[s0 + i]["image_id"], [(nih_names[j], float(c)) for j, c in zip(o[i], v[i])]))
                second.append(float(v[i, 1]))
    # NIH holds a few identical files under two names; when two ChestX-Det images tie on them, the lower ChestX-Det
    # number takes the lower NIH name (the order the two collections otherwise share)
    rows, unmatched, taken = [], 0, set()
    for split, image_id, top in sorted(cand, key=lambda c: int(c[1])):
        best = top[0][1]
        ties = sorted(n for n, c in top if c >= best - 1e-4 and n not in taken)
        if best < a.threshold or not ties:
            unmatched += 1
            rows.append({"split": split, "image_id": image_id, "nih_image": "", "corr": round(best, 4)})
            continue
        n = ties[0]
        taken.add(n)
        m = meta[n]
        rows.append({"split": split, "image_id": image_id, "nih_image": n, "corr": round(best, 4),
                     "patient_id": int(m["Patient ID"]), "follow_up": int(m["Follow-up #"]),
                     "view": m["View Position"], "age": int(m["Patient Age"]), "sex": m["Patient Gender"],
                     "nih_labels": m["Finding Labels"]})
    rows.sort(key=lambda r: (r["split"] != "train", int(r["image_id"])))
    ties_seen = sum(1 for _, _, top in cand if top[1][1] >= top[0][1] - 1e-4 and top[0][1] >= a.threshold)
    matched = [r for r in rows if r["nih_image"]]
    pos = {n: k for k, n in enumerate(sorted(set(nih_names)))}   # NIH file-name order
    seq = [pos[r["nih_image"]] for r in sorted(matched, key=lambda r: int(r["image_id"]))]
    rises = sum(b > a_ for a_, b in zip(seq, seq[1:]))
    dup = len(matched) - len({r["nih_image"] for r in matched})
    print(f"{len(matched)} of {len(rows)} ChestX-Det images matched (corr >= {a.threshold}); {unmatched} not matched; "
          f"{dup} NIH images matched twice; {ties_seen} images tie between identical NIH files; "
          f"order check: {rises} of {len(seq) - 1} steps rise")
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
