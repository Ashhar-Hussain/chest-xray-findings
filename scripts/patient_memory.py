"""How much could a model "remember" from the same patient? A baseline with no model at all.

For every test image whose patient also has training images (results/chestxdet_to_nih.csv), the answer is simply
copied from that patient's training images: the findings they have, and the boxes the radiologists drew on them.
Nothing is learned and no pixel is read, so whatever this baseline gets right is what overlap alone gives away.

- Image level, per finding: of the test images with the finding, how many have it on the same patient's training
  images too; of those whose training images have it, how many have it in the test image.
- Box level, per finding: the share of test boxes overlapped (IoU >= 0.3) by a copied box of the same finding,
  and how many copied boxes there are per image (the false positives a detector would pay).

python scripts/patient_memory.py --cache CACHE --map results/chestxdet_to_nih.csv --out results/patient_memory.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402
from scripts.evaluate import iou  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pid = {r["image_id"]: r["patient_id"] for r in csv.DictReader(open(a.map)) if r["nih_image"]}
    ann = {sp: json.load(open(os.path.join(a.cache, f"{sp}_{a.size}.json")))["images"] for sp in ("train", "test")}
    by_patient = {}
    for x in ann["train"]:
        by_patient.setdefault(pid[x["image_id"]], []).append(x)
    shared = [x for x in ann["test"] if pid[x["image_id"]] in by_patient]
    res = {"test_images_of_shared_patients": len(shared), "findings": {}}
    for ci, c in enumerate(CLASSES):
        t_has = np.array([ci in x["labels"] for x in shared])
        p_has = np.array([any(ci in y["labels"] for y in by_patient[pid[x["image_id"]]]) for x in shared])
        hit, n_box, copied = 0, 0, 0
        for x in shared:
            gb = np.array([b for b, l in zip(x["boxes"], x["labels"]) if l == ci], float).reshape(-1, 4)
            cb = np.array([b for y in by_patient[pid[x["image_id"]]] for b, l in zip(y["boxes"], y["labels"]) if l == ci],
                          float).reshape(-1, 4)
            n_box += len(gb)
            copied += len(cb)
            if len(gb) and len(cb):
                hit += int((iou(gb, cb).max(axis=1) >= 0.3).sum())
        res["findings"][c] = {
            "test_images_with_it": int(t_has.sum()),
            "also_on_same_patients_training_images": int((t_has & p_has).sum()),
            "carried_over": float((t_has & p_has).sum() / t_has.sum()) if t_has.sum() else None,
            "training_images_have_it": int(p_has.sum()),
            "confirmed_in_test_image": float((t_has & p_has).sum() / p_has.sum()) if p_has.sum() else None,
            "test_boxes": n_box, "test_boxes_found_by_copying": hit,
            "box_sensitivity": hit / n_box if n_box else None,
            "copied_boxes_per_image": copied / len(shared)}
    tb = sum(v["test_boxes"] for v in res["findings"].values())
    th = sum(v["test_boxes_found_by_copying"] for v in res["findings"].values())
    ti = sum(v["test_images_with_it"] for v in res["findings"].values())
    tc = sum(v["also_on_same_patients_training_images"] for v in res["findings"].values())
    res["overall"] = {"findings_carried_over": tc / ti, "boxes_found_by_copying": th / tb,
                      "copied_boxes_per_image": sum(v["copied_boxes_per_image"] for v in res["findings"].values())}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{len(shared)} test images of patients who also have training images.")
    print(f"Copying from the same patient's training images: {100 * tc / ti:.0f}% of the (image, finding) pairs are "
          f"already there, and {100 * th / tb:.0f}% of the test boxes are overlapped (IoU >= 0.3) by a copied box, "
          f"with {res['overall']['copied_boxes_per_image']:.1f} copied boxes per image.")
    print("| Finding | Test images with it | Same patient's training images have it too | Their findings confirmed in the test image | Test boxes | Found by copying boxes |")
    print("| --- | --- | --- | --- | --- | --- |")
    for c, v in sorted(res["findings"].items(), key=lambda kv: -kv[1]["test_boxes"]):
        f = lambda x: "-" if x is None else f"{100 * x:.0f}%"
        print(f"| {c} | {v['test_images_with_it']} | {v['also_on_same_patients_training_images']} ({f(v['carried_over'])}) | "
              f"{f(v['confirmed_in_test_image'])} | {v['test_boxes']} | {v['test_boxes_found_by_copying']} ({f(v['box_sensitivity'])}) |")
    print("saved", a.out)


if __name__ == "__main__":
    main()
