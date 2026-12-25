"""Train a Faster R-CNN (MobileNetV3-Large FPN, COCO-pretrained) on ChestX-Det at 512 x 512, on a CPU.

- Class imbalance: repeat-factor sampling (Gupta et al., LVIS, CVPR 2019): an image is repeated
  max(1, sqrt(t / f)) times per epoch, f being the share of training images with its rarest finding.
- No horizontal flips: left and right matter on a chest radiograph (the heart, the side of an effusion).
- Light intensity augmentation (contrast and brightness), since exposure varies between machines.
- A checkpoint after every epoch, so a stopped run resumes; parameters and losses go to MLflow (./mlruns).

python scripts/train.py --cache CACHE --out runs/frcnn_mnv3 --epochs 5
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cxr.data import CLASSES  # noqa: E402


def build_model(num_classes=len(CLASSES) + 1, size=512, pretrained=True):
    m = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None, min_size=size, max_size=size,
                                          box_detections_per_img=100)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    return m


def repeat_factors(ann, t=0.3):
    n = len(ann)
    freq = np.zeros(len(CLASSES))
    for a in ann:
        for c in set(a["labels"]):
            freq[c] += 1
    freq /= n
    rc = np.maximum(1.0, np.sqrt(t / np.maximum(freq, 1e-9)))
    return np.array([max([rc[c] for c in set(a["labels"])], default=1.0) for a in ann]), rc


def epoch_order(rf, rng):
    """Stochastic rounding of the repeat factors, then a shuffle."""
    idx = []
    for i, r in enumerate(rf):
        k = int(math.floor(r)) + (1 if rng.random() < r - math.floor(r) else 0)
        idx += [i] * k
    rng.shuffle(idx)
    return idx


def to_target(a):
    boxes = torch.tensor(a["boxes"], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor([l + 1 for l in a["labels"]], dtype=torch.int64)
    return {"boxes": boxes, "labels": labels}


def augment(img, rng):
    x = img.astype(np.float32) / 255.0
    gamma = math.exp(rng.uniform(-0.25, 0.25))            # contrast through a gamma curve
    x = np.clip(x ** gamma * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--rfs", type=float, default=0.3, help="repeat-factor threshold t; 0 turns it off")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (to time a run)")
    ap.add_argument("--max-iters", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    imgs = np.load(os.path.join(a.cache, f"train_{a.size}.npy"), mmap_mode="r")
    ann = json.load(open(os.path.join(a.cache, f"train_{a.size}.json")))["images"]
    if a.limit:
        ann = ann[:a.limit]
    rf, rc = repeat_factors(ann, a.rfs) if a.rfs > 0 else (np.ones(len(ann)), np.ones(len(CLASSES)))
    print("repeat factor per class:", {c: round(float(r), 2) for c, r in zip(CLASSES, rc)}, flush=True)
    print(f"{len(ann)} images, about {rf.sum():.0f} per epoch with repeats", flush=True)

    model = build_model(size=a.size)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    iters_per_epoch = int(math.ceil(rf.sum() / a.batch))
    total = iters_per_epoch * a.epochs
    warm = min(300, total // 10)

    def lr_at(it):
        if it < warm:
            return a.lr * (0.1 + 0.9 * it / warm)
        return a.lr * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))

    ckpt = os.path.join(a.out, "last.pt")
    start_epoch, it = 0, 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        start_epoch, it = s["epoch"], s["iter"]
        print(f"resuming after epoch {start_epoch}", flush=True)

    try:
        import mlflow
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")     # a local folder is enough for one machine
        mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns"))
        mlflow.set_experiment("chestx-det")
        run = mlflow.start_run(run_name=os.path.basename(a.out.rstrip("/")))
        mlflow.log_params({k: v for k, v in vars(a).items()})
    except Exception as e:                     # tracking is optional; training goes on without it
        print("mlflow off:", e, flush=True)
        mlflow = None

    model.train()
    for ep in range(start_epoch, a.epochs):
        rng = random.Random(a.seed * 1000 + ep)
        order = epoch_order(rf, rng)
        t0, sums, n = time.time(), {}, 0
        for b in range(0, len(order), a.batch):
            batch = order[b:b + a.batch]
            images = [torch.from_numpy(augment(imgs[ann[i]["index"]], rng)).unsqueeze(0).expand(3, -1, -1).contiguous()
                      for i in batch]
            targets = [to_target(ann[i]) for i in batch]
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            it += 1
            n += 1
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            if it % 50 == 0:
                el = time.time() - t0
                print(f"epoch {ep + 1} iter {n}/{iters_per_epoch} loss {loss.item():.3f} lr {lr_at(it):.4f} "
                      f"({el / n:.2f} s per batch of {a.batch})", flush=True)
            if a.max_iters and n >= a.max_iters:
                break
        avg = {k: v / max(1, n) for k, v in sums.items()}
        print(f"epoch {ep + 1} done in {(time.time() - t0) / 60:.1f} min: " +
              ", ".join(f"{k} {v:.3f}" for k, v in avg.items()), flush=True)
        if mlflow:
            mlflow.log_metrics({k: v for k, v in avg.items()}, step=ep + 1)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "iter": it}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if a.max_iters:
            break
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    if mlflow:
        mlflow.end_run()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
