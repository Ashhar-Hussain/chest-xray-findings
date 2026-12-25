#!/bin/bash
# The same detector, trained and tested on a patient-disjoint split (scripts/patient_split.py). Resumable.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
CACHE=${CACHE:-cache}
PCACHE=${PCACHE:-cache_patients}
export MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_ALLOW_FILE_STORE=true ONEDNN_PRIMITIVE_CACHE_CAPACITY=8
mkdir -p results/patient_split
[ -f $PCACHE/test_512.json ] || $PY -u scripts/patient_split.py --cache $CACHE --map results/chestxdet_to_nih.csv --out $PCACHE
[ -f runs/frcnn_mnv3_patients/model.pt ] || $PY -u scripts/train.py --cache $PCACHE --out runs/frcnn_mnv3_patients --epochs 5
[ -f results/patient_split/test_detections.jsonl ] || $PY -u scripts/predict.py --cache $PCACHE --weights runs/frcnn_mnv3_patients/model.pt --out results/patient_split/test_detections.jsonl
$PY -u scripts/evaluate.py --cache $PCACHE --detections results/patient_split/test_detections.jsonl --patients results/chestxdet_to_nih.csv --out results/patient_split/test_metrics.json
[ -f results/patient_split/external.json ] || $PY -u scripts/external_baseline.py --cache $PCACHE --detections results/patient_split/test_detections.jsonl --patients results/chestxdet_to_nih.csv --out results/patient_split/external.json
[ -f results/patient_split/nih_boxes.json ] || $PY -u scripts/external_nih_boxes.py --cache $CACHE --map results/chestxdet_to_nih.csv --metrics results/patient_split/test_metrics.json --weights runs/frcnn_mnv3_patients/model.pt --train-cache $PCACHE --detections results/patient_split/nih_detections.jsonl --out results/patient_split/nih_boxes.json
touch results/patient_split/all.done
