"""A second team of radiologists: the detector, and ChestX-Det's readers, against NIH's own boxes.

NIH ChestX-ray14 ships 984 boxes on 880 images (BBox_List_2017), drawn at the NIH Clinical Center for 8 findings,
6 of which ChestX-Det also has. NIH drew boxes only for the findings it was asked about, so a detection without an
NIH box is not necessarily wrong; this script therefore measures sensitivity, not false positives.

1. Detector: on NIH images of patients the detector never saw in training, how many NIH boxes does it find at the
   per-finding threshold chosen on the ChestX-Det test set (1 false positive per image there)? A box is found when a
   detection of the same finding at or above the threshold overlaps it with IoU >= 0.3. Compared with the
   sensitivity at the same threshold on the ChestX-Det test set; 95% intervals by a bootstrap over patients.
2. Readers: some NIH box images are also in ChestX-Det. On those, does ChestX-Det's team mark the same finding,
   and how well do the two teams' boxes overlap?

python scripts/external_nih_boxes.py --cache CACHE --map results/chestxdet_to_nih.csv \
    --metrics results/test_metrics.json --weights runs/frcnn_mnv3/model.pt --out results/nih_boxes.json
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402
from scripts.evaluate import iou  # noqa: E402

SHARED = ["Atelectasis", "Cardiomegaly", "Effusion", "Mass", "Nodule", "Pneumothorax"]


def detect(imgs, ann, weights, threads, out):
    from scripts.train import build_model
    if os.path.exists(out):
        rows = {json.loads(l)["image_id"]: json.loads(l) for l in open(out)}
        if all(x["image_id"] in rows for x in ann):
            return rows
    torch.set_num_threads(threads)
    model = build_model(size=imgs.shape[1], pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.roi_heads.score_thresh = 0.001
    model.eval()
    rows, t0 = {}, time.time()
    with open(out, "w") as f, torch.inference_mode():
        for x in ann:
            t = torch.from_numpy(imgs[x["index"]].astype(np.float32) / 255.0).unsqueeze(0).expand(3, -1, -1)
            d = model([t])[0]
            r = {"image_id": x["image_id"], "boxes": d["boxes"].round(decimals=1).tolist(),
                 "scores": [round(float(s), 4) for s in d["scores"]], "labels": [int(l) - 1 for l in d["labels"]]}
            f.write(json.dumps(r) + "\n")
            rows[x["image_id"]] = r
    print(f"{len(ann)} NIH images in {(time.time() - t0) / max(len(ann), 1):.2f} s each", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--map", required=True, help="results/chestxdet_to_nih.csv")
    ap.add_argument("--metrics", required=True, help="results/test_metrics.json (thresholds at 1 FP per image)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--detections", default="results/nih_detections.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--train-cache", default=None,
                    help="cache folder whose train split the detector learned from (default: ChestX-Det's official split)")
    a = ap.parse_args()

    imgs = np.load(os.path.join(a.cache, f"nih_bbox_{a.size}.npy"), mmap_mode="r")
    nih = json.load(open(os.path.join(a.cache, f"nih_bbox_{a.size}.json")))["images"]
    cmap = [r for r in csv.DictReader(open(a.map)) if r["nih_image"]]
    if a.train_cache:
        ids = {x["image_id"] for x in json.load(open(os.path.join(a.train_cache, f"train_{a.size}.json")))["images"]}
        train_patients = {int(r["patient_id"]) for r in cmap if r["image_id"] in ids}
    else:
        train_patients = {int(r["patient_id"]) for r in cmap if r["split"] == "train"}
    in_chestxdet = {r["nih_image"]: r for r in cmap}
    metrics = json.load(open(a.metrics))["classes"]
    res = {"nih_images": len(nih)}

    # 1. detector on patients it never saw
    ext = [x for x in nih if x["patient_id"] not in train_patients and x["labels"]]
    res["detector"] = {"images": len(ext), "excluded_images_of_training_patients":
                       sum(x["patient_id"] in train_patients for x in nih), "findings": {}}
    dets = detect(imgs, ext, a.weights, a.threads, a.detections)
    pids = np.array([x["patient_id"] for x in ext])
    _, inv = np.unique(pids, return_inverse=True)
    k = inv.max() + 1
    rng = np.random.default_rng(0)
    weights = [np.ones(len(ext))] + [np.bincount(rng.integers(0, k, k), minlength=k)[inv].astype(float)
                                     for _ in range(a.boot)]
    for c in SHARED:
        ci = CLASSES.index(c)
        thr = metrics[c]["threshold_at_1fp"]
        found = np.zeros(len(ext)); boxes = np.zeros(len(ext))
        for i, x in enumerate(ext):
            gb = np.array([b for b, l in zip(x["boxes"], x["labels"]) if l == ci], float).reshape(-1, 4)
            boxes[i] = len(gb)
            d = dets[x["image_id"]]
            db = np.array([b for b, l, s in zip(d["boxes"], d["labels"], d["scores"]) if l == ci and s >= thr],
                          float).reshape(-1, 4)
            if len(gb) and len(db):
                found[i] = (iou(gb, db).max(axis=1) >= 0.3).sum()
        sens = [(w * found).sum() / (w * boxes).sum() if (w * boxes).sum() else np.nan for w in weights]
        res["detector"]["findings"][c] = {
            "nih_boxes": int(boxes.sum()), "threshold": thr, "sensitivity_nih": sens[0],
            "sensitivity_nih_ci": list(np.nanpercentile(sens[1:], [2.5, 97.5])),
            "sensitivity_chestxdet_test": metrics[c]["sens_at_1fp"]}

    # 2. two teams of radiologists on the same images
    ann = {}
    for sp in ("train", "test"):
        for x in json.load(open(os.path.join(a.cache, f"{sp}_{a.size}.json")))["images"]:
            ann[x["image_id"]] = x
    both = [x for x in nih if x["image_id"] in in_chestxdet]
    res["readers"] = {"images_with_both": len(both), "findings": {}}
    for c in SHARED:
        ci = CLASSES.index(c)
        n_boxes, marked, ious = 0, 0, []
        for x in both:
            gb = np.array([b for b, l in zip(x["boxes"], x["labels"]) if l == ci], float).reshape(-1, 4)
            if not len(gb):
                continue
            y = ann[in_chestxdet[x["image_id"]]["image_id"]]
            cb = np.array([b for b, l in zip(y["boxes"], y["labels"]) if l == ci], float).reshape(-1, 4)
            n_boxes += len(gb)
            if len(cb):
                marked += len(gb)
                ious += list(iou(gb, cb).max(axis=1))
        res["readers"]["findings"][c] = {
            "nih_boxes": n_boxes, "chestxdet_marks_same_finding": marked,
            "median_iou_when_marked": float(np.median(ious)) if ious else None,
            "iou_at_least_0.3": int(sum(v >= 0.3 for v in ious))}
    json.dump(res, open(a.out, "w"), indent=1, default=float)

    print(f"Detector on {res['detector']['images']} NIH images of new patients "
          f"({res['detector']['excluded_images_of_training_patients']} images of training patients left out):")
    print("| Finding | NIH boxes | Found on NIH (IoU >= 0.3) | Same threshold on ChestX-Det test |")
    print("| --- | --- | --- | --- |")
    for c, o in res["detector"]["findings"].items():
        lo, hi = o["sensitivity_nih_ci"]
        print(f"| {c} | {o['nih_boxes']} | {100 * o['sensitivity_nih']:.1f}% ({100 * lo:.0f}-{100 * hi:.0f}) | "
              f"{100 * o['sensitivity_chestxdet_test']:.1f}% |")
    print(f"\nTwo teams of radiologists on the {res['readers']['images_with_both']} images both annotated:")
    print("| Finding | NIH boxes | ChestX-Det marks the finding | Median IoU | IoU >= 0.3 |")
    print("| --- | --- | --- | --- | --- |")
    for c, o in res["readers"]["findings"].items():
        mi = "-" if o["median_iou_when_marked"] is None else f"{o['median_iou_when_marked']:.2f}"
        print(f"| {c} | {o['nih_boxes']} | {o['chestxdet_marks_same_finding']} | {mi} | {o['iou_at_least_0.3']} |")
    print("saved", a.out)


if __name__ == "__main__":
    main()
