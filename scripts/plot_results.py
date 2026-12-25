"""Figures for the README, from results/*.json and the test cache.

assets/froc.png      mean FROC over the 13 findings: all test images, new patients, shared patients, and the model
                     trained on the patient-disjoint split (when its results exist)
assets/labels.png    report-mined labels against radiologists' boxes, per finding (kappa, and how often each
                     source's positive is confirmed by the other)
assets/example.png   one test radiograph: radiologists' boxes and the detector's boxes at the 1 FP/image thresholds

python scripts/plot_results.py --cache CACHE
"""
import argparse
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "results"
BLUE, ORANGE, GREEN, GREY, PURPLE = "#2a6fdb", "#e07b39", "#2a9d6f", "#8a96a3", "#7b4fd6"


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def mean_froc(m):
    rates = m["fp_rates"]
    curves = np.array([c["froc_sensitivity"] for c in m["classes"].values()], float)
    return rates, np.nanmean(curves, axis=0)


def froc_figure():
    series = [("All 553 test images", load("test_metrics_by_patient.json") or load("test_metrics.json"), BLUE, "-"),
              ("Test images of new patients", load("metrics_test_new_patients.json"), GREEN, "-"),
              ("Test images of patients also in training", load("metrics_test_shared_patients.json"), ORANGE, "-"),
              ("Patient-disjoint split (retrained)", load("patient_split/test_metrics.json"), PURPLE, "--")]
    series = [s for s in series if s[1]]
    if not series:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, m, col, ls in series:
        rates, sens = mean_froc(m)
        ax.plot(rates, 100 * sens, ls, color=col, lw=2, marker="o", ms=4, label=f"{label} (CPM {m['cpm']:.3f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(rates)
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    ax.set_xlabel("False positives per image")
    ax.set_ylabel("Boxes found, mean over 13 findings (%)")
    ax.set_ylim(0, 100)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("FROC: a box counts as found at IoU 0.3", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig("assets/froc.png", dpi=200)
    plt.close(fig)


def labels_figure():
    pl = load("patients_labels.json")
    if not pl:
        return
    f = pl["labels"]["findings"]
    names = sorted(f, key=lambda c: f[c]["kappa"])
    y = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    k = np.array([f[c]["kappa"] for c in names])
    lo = k - np.array([f[c]["kappa_ci"][0] for c in names])
    hi = np.array([f[c]["kappa_ci"][1] for c in names]) - k
    a1.barh(y, k, color=BLUE, height=0.6)
    a1.errorbar(k, y, xerr=[lo, hi], fmt="none", ecolor="#333", lw=1, capsize=2)
    a1.set_yticks(y)
    a1.set_yticklabels(names)
    a1.set_xlim(0, 1)
    a1.set_xlabel("Cohen's kappa (1 = perfect, 0 = chance)")
    a1.set_title("Agreement of the two label sources", fontsize=10, loc="left")
    sens = np.array([f[c]["report_sensitivity"] for c in names])
    prec = np.array([f[c]["report_precision"] for c in names])
    w = 0.38
    a2.barh(y + w / 2, 100 * sens, w, color=GREEN, label="Report label finds a boxed finding")
    a2.barh(y - w / 2, 100 * prec, w, color=ORANGE, label="Report label confirmed by a box")
    a2.set_yticks(y)
    a2.set_yticklabels([])
    a2.set_xlim(0, 100)
    a2.set_xlabel("%")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    a2.set_title("They fail in different directions", fontsize=10, loc="left")
    for a in (a1, a2):
        a.grid(axis="x", color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.text(0.01, 0.01, f"{pl['labels']['images']:,} ChestX-Det radiographs: labels NIH mined from the reports against "
             "boxes drawn by ChestX-Det's radiologists. 95% intervals from a bootstrap over patients.",
             fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("assets/labels.png", dpi=200)
    plt.close(fig)


def example_figure(cache, size=512):
    m = load("test_metrics.json")
    det_path = os.path.join(R, "test_detections.jsonl")
    if not m or not os.path.exists(det_path):
        return
    from cxr.data import CLASSES
    imgs = np.load(os.path.join(cache, f"test_{size}.npy"), mmap_mode="r")
    ann = json.load(open(os.path.join(cache, f"test_{size}.json")))["images"]
    dets = {json.loads(l)["image_id"]: json.loads(l) for l in open(det_path)}
    thr = {i: m["classes"][c]["threshold_at_1fp"] for i, c in enumerate(CLASSES)}
    # an image with three or more findings, whose patient the model never saw, where most boxes are found
    new = set()
    p = os.path.join(R, "subsets", "test_new_patients.txt")
    if os.path.exists(p):
        new = {l.strip() for l in open(p) if l.strip()}
    from scripts.evaluate import iou
    best, best_score = None, -1
    for a in ann:
        if len(set(a["labels"])) < 3 or (new and a["image_id"] not in new):
            continue
        d = dets[a["image_id"]]
        keep = [(b, l) for b, l, s in zip(d["boxes"], d["labels"], d["scores"]) if s >= thr[l]]
        hit = 0
        for gb, gl in zip(a["boxes"], a["labels"]):
            cand = [b for b, l in keep if l == gl]
            if cand and iou(np.array([gb]), np.array(cand)).max() >= 0.3:
                hit += 1
        score = hit / len(a["boxes"]) - 0.02 * max(0, len(keep) - len(a["boxes"]))
        if score > best_score:
            best, best_score = (a, keep), score
    if best is None:
        return
    a, keep = best
    cols = plt.cm.tab20(np.linspace(0, 1, len(CLASSES)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, title, boxes in ((axes[0], "Radiologists' boxes", list(zip(a["boxes"], a["labels"]))),
                             (axes[1], "Detector, at each finding's 1 FP/image threshold", keep)):
        ax.imshow(imgs[a["index"]], cmap="gray")
        placed = []  # label positions already used, so labels of boxes that share a corner do not overprint
        for b, l in boxes:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.6, color=cols[l]))
            ty = b[1] - 3
            while any(abs(ty - py) < 12 and abs(b[0] - px) < 80 for px, py in placed):
                ty += 13
            placed.append((b[0], ty))
            ax.text(b[0], ty, CLASSES[l], color=cols[l], fontsize=7, va="bottom",
                    bbox=dict(facecolor="black", alpha=0.5, pad=0.5, lw=0))
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.axis("off")
    fig.text(0.01, 0.01, f"ChestX-Det test image {a['image_id']} (NIH ChestX-ray14), a patient the model never saw "
             "in training.", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("assets/example.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    os.makedirs("assets", exist_ok=True)
    froc_figure()
    labels_figure()
    example_figure(a.cache)
    print("figures in assets/")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
