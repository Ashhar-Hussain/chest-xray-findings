"""Run a trained detector on the ChestX-Det test split and save every box down to a score of 0.001 (FROC needs the
low-scoring boxes too).

python scripts/predict.py --cache CACHE --weights runs/frcnn_mnv3/model.pt --out results/test_detections.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.train import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    imgs = np.load(os.path.join(a.cache, f"{a.split}_{a.size}.npy"), mmap_mode="r")
    ann = json.load(open(os.path.join(a.cache, f"{a.split}_{a.size}.json")))["images"]
    model = build_model(size=a.size, pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.roi_heads.score_thresh = 0.001
    model.eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    with open(a.out, "w") as f, torch.inference_mode():
        for k, an in enumerate(ann):
            x = torch.from_numpy(imgs[an["index"]].astype(np.float32) / 255.0).unsqueeze(0).expand(3, -1, -1)
            d = model([x])[0]
            f.write(json.dumps({"image_id": an["image_id"], "boxes": d["boxes"].round(decimals=1).tolist(),
                                "scores": [round(float(s), 4) for s in d["scores"]],
                                "labels": [int(l) - 1 for l in d["labels"]]}) + "\n")
    print(f"{len(ann)} images in {(time.time() - t0) / len(ann):.2f} s each", flush=True)


if __name__ == "__main__":
    main()
