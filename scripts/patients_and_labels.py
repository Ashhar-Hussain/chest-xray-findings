"""What the NIH metadata says about ChestX-Det: shared patients, views, and how noisy report-mined labels are.

Needs results/chestxdet_to_nih.csv from scripts/map_to_nih.py.

1. Patients: how many test images belong to a patient who also has images in the training split, and the lists
   of test images from new and from shared patients (for scripts/evaluate.py --subset).
2. Views: PA (standing, usually in the department) against AP (often bedside or portable), per split, and lists.
3. Two label sources on the same images: NIH's labels were mined from the radiology reports by a text program;
   ChestX-Det's are boxes drawn by radiologists looking at the image. For the 10 findings both use, a 2 x 2 table
   per finding, Cohen's kappa, and how often a report label finds a radiologist-marked finding (sensitivity) and
   how often a report label is confirmed by a box (precision), with 95% intervals from a bootstrap over patients.

python scripts/patients_and_labels.py --cache CACHE --map results/chestxdet_to_nih.csv --out results/patients_labels.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402

SHARED = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
          "Effusion": "Effusion", "Emphysema": "Emphysema", "Fibrosis": "Fibrosis", "Mass": "Mass",
          "Nodule": "Nodule", "Pleural Thickening": "Pleural_Thickening", "Pneumothorax": "Pneumothorax"}


def table_stats(r, n, w):
    """r: radiologist box present, n: report label present (0/1 arrays), w: weights."""
    tp = (w * r * n).sum(); fn = (w * r * (1 - n)).sum(); fp = (w * (1 - r) * n).sum(); tn = (w * (1 - r) * (1 - n)).sum()
    tot = tp + fn + fp + tn
    po = (tp + tn) / tot
    pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / tot ** 2
    return {"kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan,
            "report_sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "report_precision": tp / (tp + fp) if tp + fp else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsets", default="results/subsets", help="folder for the image lists")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    m = {r["image_id"]: r for r in csv.DictReader(open(a.map)) if r["nih_image"]}
    ann = {sp: json.load(open(os.path.join(a.cache, f"{sp}_{a.size}.json")))["images"] for sp in ("train", "test")}
    res = {}

    # 1. patients
    train_p = {m[x["image_id"]]["patient_id"] for x in ann["train"] if x["image_id"] in m}
    test_ids = [x["image_id"] for x in ann["test"] if x["image_id"] in m]
    shared = [i for i in test_ids if m[i]["patient_id"] in train_p]
    new = [i for i in test_ids if m[i]["patient_id"] not in train_p]
    test_p = {m[i]["patient_id"] for i in test_ids}
    res["patients"] = {"train_images": len(ann["train"]), "train_patients": len(train_p),
                       "test_images": len(test_ids), "test_patients": len(test_p),
                       "test_patients_also_in_train": len(test_p & train_p),
                       "test_images_of_patients_also_in_train": len(shared), "test_images_of_new_patients": len(new)}
    os.makedirs(a.subsets, exist_ok=True)
    for name, ids in (("test_new_patients", new), ("test_shared_patients", shared)):
        open(os.path.join(a.subsets, name + ".txt"), "w").write("\n".join(ids) + "\n")

    # 2. views
    res["views"] = {}
    for sp in ("train", "test"):
        v = [m[x["image_id"]]["view"] for x in ann[sp] if x["image_id"] in m]
        res["views"][sp] = {k: v.count(k) for k in sorted(set(v))}
    for view in ("PA", "AP"):
        open(os.path.join(a.subsets, f"test_{view}.txt"), "w").write(
            "\n".join(i for i in test_ids if m[i]["view"] == view) + "\n")

    # 3. report-mined labels against radiologist boxes, all 3,578 images
    rows = [x for sp in ("train", "test") for x in ann[sp] if x["image_id"] in m]
    pids = np.array([m[x["image_id"]]["patient_id"] for x in rows])
    _, inv = np.unique(pids, return_inverse=True)
    k = inv.max() + 1
    rng = np.random.default_rng(0)
    weights = [np.ones(len(rows))] + [np.bincount(rng.integers(0, k, k), minlength=k)[inv].astype(float)
                                      for _ in range(a.boot)]
    res["labels"] = {"images": len(rows), "patients": int(k), "findings": {}}
    nolab = np.array([m[x["image_id"]]["nih_labels"] == "No Finding" for x in rows], float)
    nobox = np.array([len(x["labels"]) == 0 for x in rows], float)
    res["labels"]["no_finding"] = {"report_says_no_finding": int(nolab.sum()), "no_radiologist_box": int(nobox.sum()),
                                   "both": int((nolab * nobox).sum())}
    for c, nih in SHARED.items():
        ci = CLASSES.index(c)
        r = np.array([ci in x["labels"] for x in rows], float)
        n = np.array([nih in m[x["image_id"]]["nih_labels"].split("|") for x in rows], float)
        boot = [table_stats(r, n, w) for w in weights]
        out = {"radiologist_only": int((r * (1 - n)).sum()), "report_only": int(((1 - r) * n).sum()),
               "both": int((r * n).sum()), "neither": int(((1 - r) * (1 - n)).sum())}
        for key in boot[0]:
            vals = np.array([b[key] for b in boot[1:]], float)
            out[key] = boot[0][key]
            out[key + "_ci"] = list(np.nanpercentile(vals, [2.5, 97.5]))
        res["labels"]["findings"][c] = out
    json.dump(res, open(a.out, "w"), indent=1, default=float)

    p = res["patients"]
    print(f"Test: {p['test_images']} images from {p['test_patients']} patients; {p['test_patients_also_in_train']} of "
          f"those patients also have training images, covering {p['test_images_of_patients_also_in_train']} test images.")
    print("Views:", res["views"])
    print(f"No finding: report says so for {res['labels']['no_finding']['report_says_no_finding']} images, "
          f"no radiologist box on {res['labels']['no_finding']['no_radiologist_box']}, both {res['labels']['no_finding']['both']}.")
    print("| Finding | Box and report | Box only | Report only | Kappa | Report finds a boxed finding | Report confirmed by a box |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for c, o in res["labels"]["findings"].items():
        f = lambda key: f"{o[key]:.2f} ({o[key + '_ci'][0]:.2f}-{o[key + '_ci'][1]:.2f})"
        print(f"| {c} | {o['both']} | {o['radiologist_only']} | {o['report_only']} | {f('kappa')} | "
              f"{f('report_sensitivity')} | {f('report_precision')} |")
    print("saved", a.out)


if __name__ == "__main__":
    main()
