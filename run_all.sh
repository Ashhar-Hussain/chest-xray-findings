#!/bin/bash
# Train, predict and evaluate on a CPU; every step resumes or is skipped when its output exists.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
CACHE=${CACHE:-cache}
export MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_ALLOW_FILE_STORE=true ONEDNN_PRIMITIVE_CACHE_CAPACITY=8
[ -f runs/frcnn_mnv3/model.pt ] || $PY -u scripts/train.py --cache $CACHE --out runs/frcnn_mnv3 --epochs 5
[ -f results/test_detections.jsonl ] || $PY -u scripts/predict.py --cache $CACHE --weights runs/frcnn_mnv3/model.pt --out results/test_detections.jsonl
$PY -u scripts/evaluate.py --cache $CACHE --detections results/test_detections.jsonl --out results/test_metrics.json
touch results/all.done
