"""A patient-disjoint split of ChestX-Det, the same size as the official one.

ChestX-Det's official train and test splits share patients (scripts/patients_and_labels.py counts them). This pools
all images, draws many random splits that put whole patients into the test set (about the official 553 images),
and keeps the one whose share of each finding's boxes in the test set is closest to the overall share. Writes a new
cache folder in the format of cxr/data.py, so training, prediction and evaluation run on it unchanged.

python scripts/patient_split.py --cache CACHE --map results/chestxdet_to_nih.csv --out CACHE_PATIENTS
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-images", type=int, default=553)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pid = {r["image_id"]: r["patient_id"] for r in csv.DictReader(open(a.map)) if r["nih_image"]}
    pool = []
    for sp in ("train", "test"):
        for x in json.load(open(os.path.join(a.cache, f"{sp}_{a.size}.json")))["images"]:
            pool.append((sp, x))
    patients = np.array([pid.get(x["image_id"], "unmatched-" + x["image_id"]) for _, x in pool])
    uniq, inv = np.unique(patients, return_inverse=True)
    boxes = np.zeros((len(pool), len(CLASSES)))
    for i, (_, x) in enumerate(pool):
        for l in x["labels"]:
            boxes[i, l] += 1
    per_patient = np.zeros((len(uniq), len(CLASSES)))
    np.add.at(per_patient, inv, boxes)
    imgs_per_patient = np.bincount(inv)
    share = a.test_images / len(pool)
    rng = np.random.default_rng(a.seed)
    best, best_cost = None, np.inf
    for _ in range(a.draws):
        order = rng.permutation(len(uniq))
        cum = np.cumsum(imgs_per_patient[order])
        k = int(np.searchsorted(cum, a.test_images)) + 1
        test_p = np.zeros(len(uniq), bool)
        test_p[order[:k]] = True
        got = per_patient[test_p].sum(0) / np.maximum(per_patient.sum(0), 1)
        cost = np.abs(got - share).max() + abs(imgs_per_patient[test_p].sum() - a.test_images) / a.test_images
        if cost < best_cost:
            best, best_cost = test_p.copy(), cost
    is_test = best[inv]
    os.makedirs(a.out, exist_ok=True)
    src = {sp: np.load(os.path.join(a.cache, f"{sp}_{a.size}.npy"), mmap_mode="r") for sp in ("train", "test")}
    for split, mask in (("train", ~is_test), ("test", is_test)):
        idx = np.where(mask)[0]
        arr = np.lib.format.open_memmap(os.path.join(a.out, f"{split}_{a.size}.npy"), mode="w+", dtype=np.uint8,
                                        shape=(len(idx), a.size, a.size))
        ann = []
        for j, i in enumerate(idx):
            sp, x = pool[i]
            arr[j] = src[sp][x["index"]]
            y = dict(x, index=j, official_split=sp)
            ann.append(y)
        arr.flush()
        json.dump({"size": a.size, "classes": CLASSES, "split": "patient-disjoint", "images": ann},
                  open(os.path.join(a.out, f"{split}_{a.size}.json"), "w"))
        print(f"{split}: {len(idx)} images from {len(np.unique(inv[idx]))} patients, "
              f"{int(boxes[idx].sum())} boxes", flush=True)
    got = per_patient[best].sum(0) / np.maximum(per_patient.sum(0), 1)
    print("test share of each finding's boxes:", {c: round(float(g), 3) for c, g in zip(CLASSES, got)})
    assert not set(patients[is_test]) & set(patients[~is_test])


if __name__ == "__main__":
    main()
