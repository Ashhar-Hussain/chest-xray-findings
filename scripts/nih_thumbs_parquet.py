"""Thumbnails of NIH ChestX-ray14 images from a resized Parquet copy (for the images not on NIH's test list).

ChestX-Det took most of its images from NIH's train/val list. Reading those 86,524 originals one by one out of the
zip archives is slow, so this reads a 320 x 320 copy of NIH ChestX-ray14 in Parquet shards
(arudaev/chest-xray-14-320 on the Hugging Face Hub, built from the same archives), one shard at a time, and keeps a
32 x 32 thumbnail per image (10 x 10 block means), comparable with scripts/match_images.py: for 300 test images the
thumbnail from this copy and the one from the original correlate at 0.9999 or more. Resumable by shard.

python scripts/nih_thumbs_parquet.py --splits train validation --out cache/nih_trainval_thumbs.npz
"""
import argparse
import io
import os
import time

import numpy as np
from PIL import Image

REPO = "arudaev/chest-xray-14-320"


def thumb320(b, k=10):
    a = np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=np.float32)
    n = a.shape[0] // k
    t = a[:n * k, :n * k].reshape(n, k, n, k).mean(axis=(1, 3)).ravel()
    return ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="nih320")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.endswith(".parquet") and any(f"/{s}-" in f for s in a.splits))
    names, thumbs, done = [], [], []
    if os.path.exists(a.out):
        z = np.load(a.out)
        names, thumbs, done = list(z["names"]), list(z["thumbs"]), list(z["shards"])
        print("resuming;", len(done), "shards done", flush=True)
    t0 = time.time()
    for f in files:
        if f in done:
            continue
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=a.workdir)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=512, columns=["filename", "image"]):
            for r in batch.to_pylist():
                names.append(r["filename"])
                thumbs.append(thumb320(r["image"]["bytes"]))
        os.remove(p)
        done.append(f)
        tmp = a.out + ".tmp.npz"
        np.savez(tmp, names=np.array(names), thumbs=np.stack(thumbs), shards=np.array(done))
        os.replace(tmp, a.out)
        print(f"{f}: {len(names)} images so far, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done:", len(names), "images from", len(done), "shards", flush=True)


if __name__ == "__main__":
    main()
