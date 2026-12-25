"""Which images of one set also appear in another? (Leakage check before an external test.)

Each image is reduced to a 32 x 32 thumbnail, standardised, and compared with every image of the other set by
correlation. The same radiograph, even resized or re-encoded, correlates at 0.9998 or more; on ChestX-Det against
NIH ChestX-ray14 every other image stayed at or below 0.987, even other images of the same patient. Prints the
distribution, so the gap between the two groups can be checked, and writes the matched pairs.

python scripts/match_images.py --cache CACHE --a nih_bbox_512 --b train_512 test_512 --out results/nih_overlap.json
"""
import argparse
import json
import os

import numpy as np


def thumbs(arr, k=16):
    n, h, w = arr.shape
    out = np.empty((n, (h // k) * (w // k)), np.float32)
    for i in range(n):
        t = arr[i].astype(np.float32).reshape(h // k, k, w // k, k).mean(axis=(1, 3)).ravel()
        out[i] = (t - t.mean()) / (t.std() + 1e-6)
    return out / np.sqrt(out.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--a", required=True, help="cache stem of the set to check, e.g. nih_bbox_512")
    ap.add_argument("--b", nargs="+", required=True, help="cache stems to search, e.g. train_512 test_512")
    ap.add_argument("--threshold", type=float, default=0.98)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = np.load(os.path.join(a.cache, a.a + ".npy"), mmap_mode="r")
    ann_a = json.load(open(os.path.join(a.cache, a.a + ".json")))["images"]
    ta = thumbs(A)
    res = {"threshold": a.threshold, "matches": []}
    best_all = np.full(len(ann_a), -1.0)
    for stem in a.b:
        B = np.load(os.path.join(a.cache, stem + ".npy"), mmap_mode="r")
        ann_b = json.load(open(os.path.join(a.cache, stem + ".json")))["images"]
        c = ta @ thumbs(B).T
        j = c.argmax(axis=1)
        best = c[np.arange(len(ann_a)), j]
        best_all = np.maximum(best_all, best)
        for i in np.where(best >= a.threshold)[0]:
            res["matches"].append({"a": ann_a[i]["image_id"], "a_index": int(i), "b_set": stem,
                                   "b": ann_b[j[i]]["image_id"], "b_index": int(j[i]), "corr": float(best[i])})
        print(f"{stem}: {int((best >= a.threshold).sum())} of {len(ann_a)} images match (corr >= {a.threshold})")
    hist = np.histogram(best_all, bins=[-1, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01])
    res["best_corr_histogram"] = {f"{lo:.3f}-{hi:.3f}": int(n) for lo, hi, n in zip(hist[1][:-1], hist[1][1:], hist[0])}
    print("highest correlation per image:", res["best_corr_histogram"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
