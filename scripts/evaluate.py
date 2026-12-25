"""Evaluate chest X-ray detections per finding, with 95% bootstrap intervals over images.

- AP at IoU 0.5 and 0.3 (all-point interpolation; each reference box can be matched once, highest score first).
- FROC: sensitivity per box against the mean number of false positives per image (over all test images, with or
  without findings), at 1/8, 1/4, 1/2, 1, 2, 4 and 8 per image, and their mean (the CPM score). A detection counts
  as a hit at IoU >= 0.3.
- Image-level AUC: the highest score of a finding in an image against whether the image has that finding.
- Operating points: the sensitivity at one false positive per image, and the false positives per image needed to
  reach 80% sensitivity.
Bootstrap: images (or, with --patients, patients with all their images) are resampled with replacement and every
metric is recomputed with the counts as weights; matching is done once, since it never crosses images. ChestX-Det
has no patient IDs of its own; scripts/map_to_nih.py recovers them from the NIH file behind each image.

python scripts/evaluate.py --cache CACHE --detections results/test_detections.jsonl --out results/test_metrics.json
python scripts/evaluate.py ... --patients results/chestxdet_to_nih.csv --subset results/subsets/test_new_patients.txt
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402

FP_RATES = [0.125, 0.25, 0.5, 1, 2, 4, 8]


def iou(a, b):
    """IoU of boxes a (N, 4) against boxes b (M, 4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(det_boxes, det_scores, gt_boxes, thr):
    """Greedy matching by score: a 0/1 hit flag per detection."""
    order = np.argsort(-det_scores)
    hit = np.zeros(len(det_scores), dtype=bool)
    if len(gt_boxes) == 0 or len(det_scores) == 0:
        return hit
    ious = iou(det_boxes[order], gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    for k in range(len(order)):
        cand = np.where(~used & (ious[k] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[k, cand])]
            used[j] = True
            hit[order[k]] = True
    return hit


def per_class_records(gts, dets, c, thr):
    """For class c: per detection (image index, score, hit) and per image the number of reference boxes."""
    img, sc, hit = [], [], []
    n_gt = np.zeros(len(gts))
    for i, (g, d) in enumerate(zip(gts, dets)):
        gb = g["boxes"][g["labels"] == c]
        n_gt[i] = len(gb)
        m = d["labels"] == c
        db, ds = d["boxes"][m], d["scores"][m]
        h = match(db, ds, gb, thr)
        img += [i] * len(ds); sc += list(ds); hit += list(h)
    return np.array(img, int), np.array(sc, float), np.array(hit, bool), n_gt


def ap_weighted(img, sc, hit, n_gt, w):
    total = (n_gt * w).sum()
    if total == 0:
        return np.nan
    o = np.argsort(-sc)
    ww = w[img[o]]
    tp = np.cumsum(ww * hit[o]); fp = np.cumsum(ww * ~hit[o])
    rec = tp / total
    prec = tp / np.maximum(tp + fp, 1e-9)
    # all-point interpolation: precision made non-increasing from the right
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.concatenate([[0.0], rec])
    return float(np.sum((r[1:] - r[:-1]) * prec))


def froc_weighted(img, sc, hit, n_gt, w):
    total = (n_gt * w).sum()
    n_img = w.sum()
    if total == 0:
        return [np.nan] * len(FP_RATES)
    o = np.argsort(-sc)
    ww = w[img[o]]
    sens = np.cumsum(ww * hit[o]) / total
    fppi = np.cumsum(ww * ~hit[o]) / n_img
    out = []
    for r in FP_RATES:
        k = np.searchsorted(fppi, r, side="right") - 1     # the last point at or below r false positives per image
        out.append(float(sens[k]) if k >= 0 else 0.0)
    return out


def fp_for_sensitivity(img, sc, hit, n_gt, w, target=0.8):
    total = (n_gt * w).sum()
    o = np.argsort(-sc)
    ww = w[img[o]]
    sens = np.cumsum(ww * hit[o]) / max(total, 1e-9)
    fppi = np.cumsum(ww * ~hit[o]) / w.sum()
    k = np.searchsorted(sens, target)
    return float(fppi[k]) if k < len(sens) else np.nan


def threshold_at_fp(img, sc, hit, n_gt, w, rate=1.0):
    """The lowest score threshold that keeps the false positives per image at or below `rate`."""
    o = np.argsort(-sc)
    fppi = np.cumsum(w[img[o]] * ~hit[o]) / w.sum()
    k = np.searchsorted(fppi, rate, side="right") - 1
    return float(sc[o][k]) if k >= 0 else float("inf")


def auc_weighted(y, s, w):
    """Weighted ROC AUC (probability a positive outranks a negative; ties count half)."""
    w_pos, w_neg = w[y == 1].sum(), w[y == 0].sum()
    if w_pos == 0 or w_neg == 0:
        return np.nan
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    uniq, start = np.unique(s, return_index=True)
    end = np.append(start[1:], len(s))
    cum_neg, total = 0.0, 0.0
    for a, b in zip(start, end):
        wp = w[a:b][y[a:b] == 1].sum(); wn = w[a:b][y[a:b] == 0].sum()
        total += wp * (cum_neg + 0.5 * wn)
        cum_neg += wn
    return float(total / (w_pos * w_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--split", default="test")
    ap.add_argument("--detections", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--patients", default=None, help="CSV with image_id and patient_id: resample patients, not images")
    ap.add_argument("--subset", default=None, help="file with the image_ids to evaluate, one per line")
    a = ap.parse_args()
    ann = json.load(open(os.path.join(a.cache, f"{a.split}_{a.size}.json")))["images"]
    if a.subset:
        keep = {l.strip() for l in open(a.subset) if l.strip()}
        ann = [x for x in ann if x["image_id"] in keep]
    det = {json.loads(l)["image_id"]: json.loads(l) for l in open(a.detections)}
    gts = [{"boxes": np.array(x["boxes"], float).reshape(-1, 4), "labels": np.array(x["labels"], int)} for x in ann]
    dets = [{"boxes": np.array(det[x["image_id"]]["boxes"], float).reshape(-1, 4),
             "scores": np.array(det[x["image_id"]]["scores"], float),
             "labels": np.array(det[x["image_id"]]["labels"], int)} for x in ann]
    n = len(ann)
    rng = np.random.default_rng(0)
    if a.patients:
        import csv
        pid = {r["image_id"]: r["patient_id"] for r in csv.DictReader(open(a.patients))}
        _, inv = np.unique([pid[x["image_id"]] for x in ann], return_inverse=True)
        k = inv.max() + 1
        weights = [np.ones(n)] + [np.bincount(rng.integers(0, k, k), minlength=k)[inv].astype(float)
                                  for _ in range(a.boot)]
    else:
        k = n
        weights = [np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.boot)]

    res = {"n_images": n, "n_resampled_units": int(k), "resampling": "patients" if a.patients else "images",
           "fp_rates": FP_RATES, "classes": {}}
    summary = {k: [] for k in ("map50", "map30", "cpm", "mean_auc")}
    per_boot = {k: np.zeros((len(weights), len(CLASSES))) for k in ("ap50", "ap30", "cpm", "auc")}
    for c, name in enumerate(CLASSES):
        r50 = per_class_records(gts, dets, c, 0.5)
        r30 = per_class_records(gts, dets, c, 0.3)
        y = np.array([int((g["labels"] == c).any()) for g in gts])
        s = np.array([d["scores"][d["labels"] == c].max() if (d["labels"] == c).any() else 0.0 for d in dets])
        for b, w in enumerate(weights):
            per_boot["ap50"][b, c] = ap_weighted(*r50, w)
            per_boot["ap30"][b, c] = ap_weighted(*r30, w)
            per_boot["cpm"][b, c] = np.mean(froc_weighted(*r30, w))
            per_boot["auc"][b, c] = auc_weighted(y, s, w)
        froc = froc_weighted(*r30, weights[0])
        res["classes"][name] = {
            "test_boxes": int(r30[3].sum()), "test_images": int(y.sum()),
            "ap50": per_boot["ap50"][0, c], "ap50_ci": list(np.nanpercentile(per_boot["ap50"][1:, c], [2.5, 97.5])),
            "ap30": per_boot["ap30"][0, c], "ap30_ci": list(np.nanpercentile(per_boot["ap30"][1:, c], [2.5, 97.5])),
            "froc_sensitivity": froc, "cpm": float(np.mean(froc)),
            "cpm_ci": list(np.nanpercentile(per_boot["cpm"][1:, c], [2.5, 97.5])),
            "sens_at_1fp": froc[FP_RATES.index(1)],
            "fp_per_image_for_80pct_sens": fp_for_sensitivity(*r30, weights[0]),
            "threshold_at_1fp": threshold_at_fp(*r30, weights[0], 1.0),
            "image_auc": per_boot["auc"][0, c], "image_auc_ci": list(np.nanpercentile(per_boot["auc"][1:, c], [2.5, 97.5])),
        }
    for key, col in (("map50", "ap50"), ("map30", "ap30"), ("cpm", "cpm"), ("mean_auc", "auc")):
        vals = np.nanmean(per_boot[col], axis=1)
        res[key] = float(vals[0]); res[key + "_ci"] = list(np.percentile(vals[1:], [2.5, 97.5]))
    json.dump(res, open(a.out, "w"), indent=1, default=float)

    print(f"{n} test images ({res['resampling']} resampled: {k}). mAP@0.5 {res['map50']:.3f} [{res['map50_ci'][0]:.3f}, {res['map50_ci'][1]:.3f}]  "
          f"mAP@0.3 {res['map30']:.3f}  CPM {res['cpm']:.3f} [{res['cpm_ci'][0]:.3f}, {res['cpm_ci'][1]:.3f}]  "
          f"image AUC {res['mean_auc']:.3f} [{res['mean_auc_ci'][0]:.3f}, {res['mean_auc_ci'][1]:.3f}]")
    print("| Finding | Test boxes | AP@0.5 | AP@0.3 | Sensitivity at 1 FP/image | FP/image for 80% sensitivity | Image AUC |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, r in sorted(res["classes"].items(), key=lambda kv: -kv[1]["test_boxes"]):
        fp80 = "not reached" if np.isnan(r["fp_per_image_for_80pct_sens"]) else f"{r['fp_per_image_for_80pct_sens']:.2f}"
        print(f"| {name} | {r['test_boxes']} | {r['ap50']:.3f} ({r['ap50_ci'][0]:.2f}-{r['ap50_ci'][1]:.2f}) | {r['ap30']:.3f} | "
              f"{100 * r['sens_at_1fp']:.1f}% | {fp80} | {r['image_auc']:.3f} ({r['image_auc_ci'][0]:.2f}-{r['image_auc_ci'][1]:.2f}) |")
    print("saved", a.out)


if __name__ == "__main__":
    main()
