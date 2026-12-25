#!/bin/bash
# After run_all.sh: a reference point from other hospitals, patient-level checks, report-mined labels against
# radiologists' boxes, and a second team of radiologists (NIH). Every step skips itself once its output exists.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
CACHE=${CACHE:-cache}
NIHMETA=${NIHMETA:-nih}            # BBox_List_2017.csv, Data_Entry_2017_v2020.csv, test_list.txt from NIH ChestX-ray14
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=8
mkdir -p results/subsets

[ -f $CACHE/nih_bbox_512.npy ] || $PY -u scripts/fetch_nih_bbox.py --meta $NIHMETA --out $CACHE
if [ ! -f results/chestxdet_to_nih.csv ]; then
  $PY -u scripts/nih_thumbs.py --meta $NIHMETA --list test_list.txt --skip-no-finding --out $CACHE/nih_test_thumbs.npz
  $PY -u scripts/nih_thumbs_parquet.py --splits train validation --out $CACHE/nih_trainval_thumbs.npz --workdir $CACHE/nih320
  $PY -u scripts/map_to_nih.py --cache $CACHE --thumbs $CACHE/nih_test_thumbs.npz $CACHE/nih_trainval_thumbs.npz --meta $NIHMETA --out results/chestxdet_to_nih.csv
fi
[ -f results/patients_labels.json ] || $PY -u scripts/patients_and_labels.py --cache $CACHE --map results/chestxdet_to_nih.csv --out results/patients_labels.json --subsets results/subsets
XB="$PY -u scripts/external_baseline.py --cache $CACHE --detections results/test_detections.jsonl --patients results/chestxdet_to_nih.csv"
[ -f results/external.json ] || $XB --out results/external.json
[ -f results/external_new_patients.json ] || $XB --subset results/subsets/test_new_patients.txt --out results/external_new_patients.json
[ -f results/patient_memory.json ] || $PY -u scripts/patient_memory.py --cache $CACHE --map results/chestxdet_to_nih.csv --out results/patient_memory.json

EV="$PY -u scripts/evaluate.py --cache $CACHE --detections results/test_detections.jsonl --patients results/chestxdet_to_nih.csv"
[ -f results/test_metrics_by_patient.json ] || $EV --out results/test_metrics_by_patient.json
for s in test_new_patients test_shared_patients test_PA test_AP; do
  [ -f results/metrics_$s.json ] || $EV --subset results/subsets/$s.txt --out results/metrics_$s.json
done
[ -f results/nih_boxes.json ] || $PY -u scripts/external_nih_boxes.py --cache $CACHE --map results/chestxdet_to_nih.csv --metrics results/test_metrics.json --weights runs/frcnn_mnv3/model.pt --detections results/nih_detections.jsonl --out results/nih_boxes.json
touch results/extras.done
