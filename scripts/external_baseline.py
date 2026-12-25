"""Reference point from outside: public chest X-ray classifiers trained at other hospitals, scored on the same test images.

ChestX-Det images come from the NIH ChestX-ray14 collection, so only models that never saw NIH images are used:
DenseNet-121 classifiers from TorchXRayVision trained on PadChest (Alicante, Spain), MIMIC-CXR (Boston) or
CheXpert (Stanford) alone. For each finding they share with ChestX-Det, the image-level AUC is computed with the
same weighted bootstrap (same seed, so the same resamples) as scripts/evaluate.py, and, when the detector's
detections are given, the paired difference detector minus classifier with its 95% interval.

Their labels come from report text, ChestX-Det's from boxes drawn by radiologists, so this is a reference point and
not a contest between equals: the classifiers learned from 100,000+ images elsewhere, the detector from 3,025 here.

python scripts/external_baseline.py --cache CACHE --detections results/test_detections.jsonl --out results/external.json \
    [--patients results/chestxdet_to_nih.csv] [--subset results/subsets/test_new_patients.txt]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402
from scripts.evaluate import auc_weighted  # noqa: E402

MODELS = {
    "padchest": ("densenet121-res224-pc", {
        "Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
        "Effusion": "Effusion", "Emphysema": "Emphysema", "Fibrosis": "Fibrosis", "Fracture": "Fracture",
        "Mass": "Mass", "Nodule": "Nodule", "Pleural Thickening": "Pleural_Thickening", "Pneumothorax": "Pneumothorax"}),
    "mimic": ("densenet121-res224-mimic_ch", {
        "Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
        "Effusion": "Effusion", "Fracture": "Fracture", "Mass": "Lung Lesion", "Nodule": "Lung Lesion",
        "Pneumothorax": "Pneumothorax"}),
    "chexpert": ("densenet121-res224-chex", {
        "Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
        "Effusion": "Effusion", "Fracture": "Fracture", "Mass": "Lung Lesion", "Nodule": "Lung Lesion",
        "Pneumothorax": "Pneumothorax"}),
}


def classifier_scores(imgs, ann, weights, batch=16):
    """Scores for every pathology of one TorchXRayVision model; input scaled to [-1024, 1024] at 224 x 224."""
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights=weights).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(ann), batch):
            x = torch.from_numpy(np.stack([imgs[a["index"]] for a in ann[i:i + batch]]).astype(np.float32))
            x = (x / 255.0 * 2048.0 - 1024.0).unsqueeze(1)
            x = F.interpolate(x, size=(224, 224), mode="area")
            out.append(model(x).numpy())
    return np.concatenate(out), list(model.pathologies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--split", default="test")
    ap.add_argument("--detections", default=None, help="detector output, for paired differences")
    ap.add_argument("--models", default="padchest,mimic,chexpert")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N images only (a quick check)")
    ap.add_argument("--patients", default=None, help="CSV with image_id and patient_id: resample patients, not images")
    ap.add_argument("--subset", default=None, help="file with the image_ids to score, one per line")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    imgs = np.load(os.path.join(a.cache, f"{a.split}_{a.size}.npy"), mmap_mode="r")
    ann = json.load(open(os.path.join(a.cache, f"{a.split}_{a.size}.json")))["images"]
    if a.subset:
        keep = {l.strip() for l in open(a.subset) if l.strip()}
        ann = [x for x in ann if x["image_id"] in keep]
    ann = ann[:a.limit]
    n = len(ann)
    rng = np.random.default_rng(0)   # the same resamples as scripts/evaluate.py
    if a.patients:
        import csv
        pid = {r["image_id"]: r["patient_id"] for r in csv.DictReader(open(a.patients))}
        _, inv = np.unique([pid[x["image_id"]] for x in ann], return_inverse=True)
        k = inv.max() + 1
        weights = [np.ones(n)] + [np.bincount(rng.integers(0, k, k), minlength=k)[inv].astype(float)
                                  for _ in range(a.boot)]
    else:
        weights = [np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.boot)]
    y = {c: np.array([int(c in [CLASSES[l] for l in x["labels"]]) for x in ann]) for c in CLASSES}

    det = None
    if a.detections and os.path.exists(a.detections):
        rows = {json.loads(l)["image_id"]: json.loads(l) for l in open(a.detections)}
        det = {}
        for ci, c in enumerate(CLASSES):
            det[c] = np.array([max([s for s, l in zip(rows[x["image_id"]]["scores"], rows[x["image_id"]]["labels"])
                                    if l == ci], default=0.0) for x in ann])

    res = {"n_images": n, "resampling": "patients" if a.patients else "images", "models": {}}
    for name in a.models.split(","):
        wname, mapping = MODELS[name]
        t0 = time.time()
        sc, paths = classifier_scores(imgs, ann, wname)
        print(f"{name}: {n} images in {time.time() - t0:.0f} s", flush=True)
        m = {"weights": wname, "classes": {}}
        for c, p in mapping.items():
            s = sc[:, paths.index(p)]
            boot = np.array([auc_weighted(y[c], s, w) for w in weights])
            r = {"pathology": p, "test_images": int(y[c].sum()), "image_auc": boot[0],
                 "image_auc_ci": list(np.nanpercentile(boot[1:], [2.5, 97.5]))}
            if det is not None:
                d = np.array([auc_weighted(y[c], det[c], w) for w in weights]) - boot
                r.update({"detector_auc": d[0] + boot[0], "difference": d[0],
                          "difference_ci": list(np.nanpercentile(d[1:], [2.5, 97.5]))})
            m["classes"][c] = r
        res["models"][name] = m
    json.dump(res, open(a.out, "w"), indent=1, default=float)

    names = a.models.split(",")
    print("| Finding | Test images with it | Detector | " + " | ".join(names) + " |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in names) + " |")
    for c in CLASSES:
        cells = []
        for name in names:
            r = res["models"][name]["classes"].get(c)
            if r is None:
                cells.append("")
                continue
            cell = f"{r['image_auc']:.3f}"
            if det is not None:
                lo, hi = r["difference_ci"]
                cell += f" ({r['difference']:+.3f}, {lo:+.3f} to {hi:+.3f})"
            cells.append(cell)
        if not any(cells):
            continue
        dauc = f"{auc_weighted(y[c], det[c], weights[0]):.3f}" if det is not None else ""
        print(f"| {c} | {int(y[c].sum())} | {dauc} | " + " | ".join(cells) + " |")
    print("saved", a.out)


if __name__ == "__main__":
    main()
