# Chest X-ray findings: a detector trained on a CPU, and the checks a clinical product needs

A detector for 13 thoracic findings on frontal chest radiographs, trained on [ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset) on an ordinary 2-core CPU, and evaluated the way a clinical product has to be: per finding, with the trade-off between sensitivity and false positives per image (FROC), with bootstrap intervals by patient, and with the limits of the data measured rather than assumed. A DICOM reader with tests is included, because real radiographs arrive as DICOM, not as PNG.

On the way it found two problems with the benchmark itself. **ChestX-Det's official test set shares patients with its training set:** 379 of the 553 test images (69%) belong to patients who also have images in training, and one radiograph is in both splits. And **labels mined from radiology reports agree poorly with the radiologists' boxes** on the same images (Cohen's kappa 0.05 to 0.46). Both were measured by matching every ChestX-Det image back to its NIH ChestX-ray14 file; the mapping is shared here, so others can split by patient. The overlap matters: on test images of patients it never saw, the detector's mAP@0.5 is 0.210, against 0.346 on patients it saw in training.

## Results

| Test images | Images | mAP@0.5 | CPM (FROC) | Mean image AUC |
| --- | --- | --- | --- | --- |
| All of ChestX-Det's official test split | 553 | 0.311 (0.28-0.35) | 0.614 (0.59-0.64) | 0.822 (0.80-0.84) |
| Patients the model never saw in training | 174 | 0.210 (0.18-0.27) | 0.522 (0.47-0.58) | 0.785 (0.74-0.83) |
| Patients who also have training images | 379 | 0.346 (0.31-0.39) | 0.639 (0.61-0.67) | 0.834 (0.81-0.85) |
| PA views | 375 | 0.309 (0.27-0.36) | 0.612 (0.58-0.65) | 0.826 (0.80-0.85) |
| AP views | 178 | 0.316 (0.27-0.37) | 0.594 (0.54-0.64) | 0.788 (0.75-0.83) |
<!-- PATIENT_SPLIT_ROW -->

In brackets, 95% intervals from 1,000 bootstrap resamples of patients. mAP@0.5 is the mean over the 13 findings of the average precision at IoU 0.5; CPM is the mean sensitivity at 1/8 to 8 false positives per image, a box counting as found at IoU 0.3; the image AUC scores each image by the highest detection of each finding.

![FROC curves: all test images, new patients, and patients also in training](assets/froc.png)

- **At one false positive per image the detector finds 64% of the radiologists' boxes** (mean over the 13 findings). Large findings with clear edges work best: cardiomegaly (AP@0.5 0.80; all 70 boxes found at one false positive per image), emphysema (0.67), consolidation (0.57) and effusion (0.47). Small findings do not work at 512 x 512: nodules (0.02), calcifications (0.00), fractures (0.06) and masses (0.09).
- **Test images of patients the model never saw score clearly lower:** mAP@0.5 0.210 against 0.346 for patients it saw in training, and CPM 0.522 against 0.639; neither pair of intervals overlaps. The largest drops are in chronic findings, which tend to stay in the same place from one radiograph of a patient to the next: emphysema (0.14 against 0.76), fibrosis (0.11 against 0.34) and pleural thickening (0.08 against 0.28). Cardiomegaly does not drop (0.82 against 0.81). The two groups also differ in their mix of findings, and some counts are small (10 emphysema and 3 pneumothorax boxes on new patients), so the retrain on a patient-disjoint split is the cleaner test.
- PA and AP views score about the same.

![A test radiograph of a new patient: the radiologists' boxes and the detector's](assets/example.png)

<details>
<summary>Per finding, all 553 test images</summary>

| Finding | Test boxes | AP@0.5 | AP@0.3 | Sensitivity at 1 FP/image | FP/image for 80% sensitivity | Image AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Consolidation | 453 | 0.573 (0.52-0.64) | 0.718 | 86.3% | 0.48 | 0.888 (0.86-0.91) |
| Effusion | 378 | 0.472 (0.41-0.53) | 0.638 | 82.0% | 0.86 | 0.915 (0.89-0.94) |
| Nodule | 170 | 0.022 (0.01-0.06) | 0.041 | 21.2% | not reached | 0.728 (0.66-0.79) |
| Fibrosis | 120 | 0.295 (0.16-0.42) | 0.368 | 66.7% | 7.04 | 0.794 (0.72-0.85) |
| Fracture | 115 | 0.064 (0.03-0.11) | 0.122 | 30.4% | not reached | 0.770 (0.70-0.84) |
| Pleural Thickening | 105 | 0.244 (0.14-0.36) | 0.346 | 61.0% | 3.54 | 0.847 (0.80-0.89) |
| Cardiomegaly | 70 | 0.802 (0.71-0.89) | 0.810 | 100.0% | 0.05 | 0.955 (0.93-0.98) |
| Calcification | 67 | 0.001 (0.00-0.00) | 0.038 | 19.4% | not reached | 0.682 (0.58-0.77) |
| Emphysema | 66 | 0.666 (0.48-0.80) | 0.670 | 89.4% | 0.21 | 0.921 (0.85-0.97) |
| Diffuse Nodule | 63 | 0.398 (0.23-0.56) | 0.414 | 88.9% | 0.62 | 0.853 (0.77-0.92) |
| Atelectasis | 51 | 0.275 (0.16-0.41) | 0.372 | 82.4% | 0.88 | 0.827 (0.75-0.89) |
| Pneumothorax | 42 | 0.150 (0.01-0.32) | 0.174 | 45.2% | not reached | 0.774 (0.69-0.85) |
| Mass | 34 | 0.086 (0.03-0.21) | 0.149 | 58.8% | not reached | 0.733 (0.64-0.83) |

</details>

<details>
<summary>Per finding, new patients against patients also in training (AP@0.5; test boxes in brackets)</summary>

| Finding | All test images | New patients | Patients also in training |
| --- | --- | --- | --- |
| Consolidation | 0.573 (453) | 0.533 (121) | 0.591 (332) |
| Effusion | 0.472 (378) | 0.315 (89) | 0.524 (289) |
| Nodule | 0.022 (170) | 0.019 (74) | 0.030 (96) |
| Fibrosis | 0.295 (120) | 0.109 (25) | 0.343 (95) |
| Fracture | 0.064 (115) | 0.008 (30) | 0.084 (85) |
| Pleural Thickening | 0.244 (105) | 0.083 (20) | 0.281 (85) |
| Cardiomegaly | 0.802 (70) | 0.824 (29) | 0.809 (41) |
| Calcification | 0.001 (67) | 0.000 (8) | 0.002 (59) |
| Emphysema | 0.666 (66) | 0.139 (10) | 0.763 (56) |
| Diffuse Nodule | 0.398 (63) | 0.269 (28) | 0.509 (35) |
| Atelectasis | 0.275 (51) | 0.218 (15) | 0.309 (36) |
| Pneumothorax | 0.150 (42) | 0.000 (3) | 0.169 (39) |
| Mass | 0.086 (34) | 0.215 (8) | 0.078 (26) |

</details>

## The test set shares patients with the training set

ChestX-Det renamed its images (36199.png, 36200.png and so on) and ships no patient IDs, so its split cannot be checked by patient from its own files. But every image is an NIH ChestX-ray14 image, and NIH's file names carry the patient and the visit (`00000820_015.png`: patient 820, follow-up 15). [`scripts/map_to_nih.py`](scripts/map_to_nih.py) compares a 32 x 32 thumbnail of each ChestX-Det image with thumbnails of 105,177 NIH images (NIH's whole train/val list, and its test list except the images NIH labels "No Finding"): every one of the 3,578 images has an NIH match at a correlation of 0.9998 or more, while every other image stays at or below 0.987. As a check the matching did not use, ChestX-Det's numbers rise in the order of NIH's file names for 3,570 of the 3,577 consecutive pairs. The result, [`results/chestxdet_to_nih.csv`](results/chestxdet_to_nih.csv), gives each ChestX-Det image its NIH file, patient, follow-up number, view (PA or AP), age, sex and the labels NIH mined from its report.

| | Training split | Test split |
| --- | --- | --- |
| Images | 3,025 | 553 |
| Patients | 1,530 | 438 |
| Test patients who also have training images | | **275** |
| Test images of those patients | | **379 (69%)** |
| Test images of new patients | | 174 |
| PA / AP views | 2,091 / 934 | 375 / 178 |

- **Patients repeat.** The 3,578 images come from 1,693 patients; 658 of them have more than one image (up to 24). A model that has seen another radiograph of the same patient, often with the same chronic finding in the same place, is partly being tested on memory.
- **One radiograph is in both splits.** ChestX-Det 41520 (training) and 41518 (test) are pixel-identical: NIH stores the image twice, as follow-ups 15 and 16 of patient 820. The radiologists annotated the two copies differently: 5 boxes on the training copy, 8 on the test copy, with two nodules and a second fracture that only the test copy has.
- **The images mix NIH's own splits:** 685 come from NIH's official test list and 2,893 from its train/val list. Any model pretrained on NIH ChestX-ray14 has probably seen ChestX-Det test images, which is why the outside reference below uses only models trained at other hospitals.

**How much the overlap gives away, with no model at all** ([`scripts/patient_memory.py`](scripts/patient_memory.py)): for each of the 379 test images of shared patients, copy the answer from the same patient's training images. 85% of their (image, finding) pairs are already on those training images, and the copied boxes overlap 57% of the test boxes at IoU 0.3 or more (95% for emphysema, 76% for cardiomegaly, 73% for consolidation), at the price of 15.6 copied boxes per image. A detector does not need to copy to benefit: it has seen these patients' anatomy and their chronic findings in the same places.

This is why the results above are given for all test images and, separately, for the 174 test images of patients the model never saw, and why the same detector is trained again on a split that keeps every patient on one side ([`scripts/patient_split.py`](scripts/patient_split.py)).

## Two sources of labels for the same images

NIH's labels were mined from the radiology reports by a text program; ChestX-Det's are boxes that radiologists drew on the image. For the 10 findings both use, on all 3,578 images ([`scripts/patients_and_labels.py`](scripts/patients_and_labels.py); intervals from a bootstrap over the 1,693 patients):

![Agreement between report-mined labels and radiologists' boxes, per finding](assets/labels.png)

| Finding | Box and report | Box only | Report only | Cohen's kappa | Report label finds a boxed finding | Report label confirmed by a box |
| --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 170 | 127 | 598 | 0.23 (0.18 to 0.27) | 57% (50-64) | 22% (18-26) |
| Cardiomegaly | 70 | 223 | 40 | 0.32 (0.25 to 0.39) | 24% (18-30) | 64% (53-74) |
| Consolidation | 257 | 1385 | 142 | 0.09 (0.06 to 0.12) | 16% (14-18) | 64% (58-70) |
| Effusion | 595 | 846 | 183 | 0.35 (0.32 to 0.39) | 41% (38-45) | 76% (72-80) |
| Emphysema | 12 | 164 | 102 | 0.05 (-0.01 to 0.10) | 7% (2-12) | 11% (4-18) |
| Fibrosis | 107 | 393 | 217 | 0.17 (0.12 to 0.22) | 21% (17-26) | 33% (27-39) |
| Mass | 83 | 65 | 307 | 0.26 (0.19 to 0.34) | 56% (44-67) | 21% (16-27) |
| Nodule | 175 | 217 | 413 | 0.26 (0.21 to 0.31) | 45% (39-50) | 30% (25-35) |
| Pleural Thickening | 142 | 357 | 269 | 0.21 (0.16 to 0.27) | 28% (23-34) | 35% (28-41) |
| Pneumothorax | 151 | 38 | 269 | 0.46 (0.38 to 0.53) | 80% (72-87) | 36% (29-43) |

- Agreement is low for every finding: kappa 0.05 to 0.46, where 1 is perfect and 0 is chance.
- **The two sources fail in different directions.** Reports mention atelectasis, nodules, masses and pneumothorax far more often than the radiologists boxed them (a report label is confirmed by a box only 21 to 36% of the time). For consolidation, effusion and cardiomegaly it is the other way round: the radiologists boxed many more than the reports name (the report label finds only 16 to 41% of the boxed findings).
- None of these 3,578 images is labelled "No Finding" by NIH, yet 611 have no radiologist box: ChestX-Det chose images whose reports mention something, and for 611 of them the radiologists saw none of the 13 findings.

Report-mined labels are what most large chest X-ray datasets offer. Training on them is training on a second, noisier reader, so the noise is worth measuring before it is trusted.


## A second team of radiologists: NIH's own boxes

NIH ChestX-ray14 includes boxes drawn by its own radiologists: 984 boxes on 880 images, for 8 findings, 6 of which ChestX-Det also has. They test the detector against a different team's reference standard. NIH boxed only the findings it was asked about, so a detection without an NIH box cannot be called a false positive; what is measured is how many NIH boxes the detector finds at the per-finding thresholds that gave one false positive per image on ChestX-Det's test set ([`scripts/external_nih_boxes.py`](scripts/external_nih_boxes.py); 602 images of patients the detector never saw, after leaving out 136 images of its training patients).

| Finding | NIH boxes | Found by the detector (IoU >= 0.3) | Same threshold on ChestX-Det's test set |
| --- | --- | --- | --- |
| Atelectasis | 153 | 39% (31-46) | 82% |
| Cardiomegaly | 124 | 97% (93-99) | 100% |
| Effusion | 134 | 56% (48-64) | 82% |
| Mass | 73 | 64% (52-75) | 59% |
| Nodule | 73 | 33% (22-44) | 21% |
| Pneumothorax | 86 | 51% (40-62) | 45% |

- Cardiomegaly, masses, nodules and pneumothoraces carry over to the second team's boxes, at about the rate on ChestX-Det's own test set or higher.
- Atelectasis and effusion do not (39% against 82%, and 56% against 82%). On the 77 images that both teams annotated, the teams themselves often disagree: ChestX-Det's radiologists boxed atelectasis anywhere on the image for only 3 of NIH's 13 atelectasis boxes, and only 1 of NIH's 4 effusion boxes overlaps a ChestX-Det effusion box at IoU 0.3 or more. Over the 6 findings, ChestX-Det marks the same finding for 20 of NIH's 37 boxes, and 14 overlap at IoU 0.3 or more. The counts are small, but they point one way: part of what looks like a model failing on new data is two teams drawing the same findings differently, and a detector learns one team's way of drawing.

| Finding | NIH boxes on the 77 images | ChestX-Det marks the same finding | Median IoU when it does | IoU >= 0.3 |
| --- | --- | --- | --- | --- |
| Atelectasis | 13 | 3 | 0.52 | 3 |
| Cardiomegaly | 6 | 4 | 0.53 | 4 |
| Effusion | 4 | 4 | 0.15 | 1 |
| Mass | 5 | 1 | 0.70 | 1 |
| Nodule | 3 | 3 | 0.38 | 2 |
| Pneumothorax | 6 | 5 | 0.37 | 3 |

## Classifiers trained at other hospitals

As a reference point, three public DenseNet-121 classifiers from TorchXRayVision, each trained on one dataset from another hospital system (PadChest, Alicante; MIMIC-CXR, Boston; CheXpert, Stanford), score the same test images for the findings they share with ChestX-Det ([`scripts/external_baseline.py`](scripts/external_baseline.py)). Models trained on NIH ChestX-ray14 are left out, because they have probably seen ChestX-Det's test images. The classifiers learned from report-mined labels on more than 100,000 images each, with their own definitions; the detector learned from 3,025 images with this dataset's boxes. So this checks that the detector is in a sensible range; it does not say which approach is better.

On the 174 test images of new patients (image AUC; in brackets, the detector minus the classifier and its 95% interval, resampling patients):

| Finding | Test images with it | Detector | PadChest | MIMIC-CXR | CheXpert |
| --- | --- | --- | --- | --- | --- |
| Atelectasis | 14 | 0.832 | 0.779 (+0.053; -0.08 to +0.19) | 0.633 (+0.198; -0.06 to +0.46) | 0.596 (+0.236; -0.04 to +0.52) |
| Cardiomegaly | 29 | 0.953 | 0.897 (+0.056; +0.01 to +0.12) | 0.715 (+0.237; +0.15 to +0.33) | 0.830 (+0.123; +0.04 to +0.21) |
| Consolidation | 78 | 0.900 | 0.866 (+0.034; -0.01 to +0.09) | 0.738 (+0.163; +0.09 to +0.24) | 0.822 (+0.078; +0.01 to +0.15) |
| Effusion | 62 | 0.928 | 0.840 (+0.088; +0.02 to +0.15) | 0.831 (+0.096; +0.03 to +0.17) | 0.831 (+0.096; +0.02 to +0.18) |
| Emphysema | 7 | 0.824 | 0.677 (+0.147; -0.10 to +0.40) |  |  |
| Fibrosis | 17 | 0.686 | 0.638 (+0.048; -0.07 to +0.17) |  |  |
| Fracture | 16 | 0.769 | 0.605 (+0.164; -0.08 to +0.37) | 0.649 (+0.120; -0.11 to +0.36) | 0.625 (+0.144; -0.05 to +0.31) |
| Mass | 7 | 0.677 | 0.848 (-0.171; -0.49 to +0.13) | 0.691 (-0.014; -0.34 to +0.31) | 0.626 (+0.051; -0.29 to +0.41) |
| Nodule | 30 | 0.711 | 0.545 (+0.165; +0.02 to +0.31) | 0.575 (+0.136; +0.01 to +0.26) | 0.419 (+0.292; +0.13 to +0.46) |
| Pleural Thickening | 20 | 0.810 | 0.451 (+0.359; +0.19 to +0.52) |  |  |
| Pneumothorax | 3 | 0.776 | 0.694 (+0.082; -0.10 to +0.25) | 0.719 (+0.057; -0.04 to +0.15) | 0.548 (+0.228; -0.03 to +0.40) |

- The detector's image AUC is higher than all three classifiers for cardiomegaly, effusion and nodules, higher than PadChest's for pleural thickening, and higher than MIMIC's and CheXpert's for consolidation, with intervals that exclude zero.
- For the findings with 17 or fewer such images every interval includes zero, and for masses PadChest's classifier is ahead (0.848 against 0.677, on 7 images).
- On all 553 test images the detector is ahead for every finding against every classifier, with intervals that exclude zero, except masses against PadChest; but those images include the patients it saw in training ([`results/report.md`](results/report.md)).

## Related work

- NIH's own split of ChestX-ray14 keeps patients apart (its 28,008 train/val patients and 2,797 test patients share none); ChestX-Det drew images from both lists and split them again without patients.
- NIH's labels were mined from reports. A radiologist who reviewed about 700 images found their positive predictive values mostly 10 to 30% lower than documented (Oakden-Rayner, Academic Radiology 2020), and Google re-labelled four findings with adjudicated radiologist panels (Majkowska et al., Radiology 2020). The section on report-mined labels above measures the same gap on ChestX-Det's images, against radiologists' boxes, for 10 findings.
- The outside classifiers come from TorchXRayVision (Cohen et al., MIDL 2022).

## Data

ChestX-Det: 3,578 frontal radiographs from NIH ChestX-ray14 (1024 x 1024, 8-bit), with 9,639 boxes and contours for 13 findings drawn by three board-certified radiologists, in the official split (train 3,025 images and 7,905 boxes; test 553 images and 1,734 boxes; 611 images have no finding). Images are read from the Hugging Face copy [`MedOtter/ChestX-Det`](https://huggingface.co/datasets/MedOtter/ChestX-Det) (annotations Apache-2.0, images from NIH ChestX-ray14).

## Method

- **Model:** Faster R-CNN with a MobileNetV3-Large FPN backbone (torchvision, COCO-pretrained), 14 outputs (13 findings and background), at 512 x 512 (half the original size, to train on a CPU).
- **Class imbalance:** repeat-factor sampling (Gupta et al., LVIS, CVPR 2019): an image is repeated max(1, sqrt(0.3 / f)) times per epoch, where f is the share of training images with its rarest finding, so masses and pneumothoraces are seen two to three times as often as consolidations.
- **Augmentation:** gamma, contrast and brightness only. No horizontal flips: left and right matter on a chest radiograph (the heart, the side of an effusion).
- **Training:** 5 epochs of SGD (momentum 0.9, learning rate 0.01 with warm-up and cosine decay, batch 4); a checkpoint after every epoch and parameters and losses logged to MLflow.
- **Evaluation** (`scripts/evaluate.py`): AP at IoU 0.5 and 0.3 per finding; FROC, the sensitivity per box at 1/8 to 8 false positives per image over all 553 test images (a hit at IoU 0.3), and its mean (CPM); image-level AUC from the highest score of each finding; the sensitivity at one false positive per image and the false positives needed for 80% sensitivity; 95% bootstrap intervals (1,000 resamples) over patients, using the patient IDs recovered above, so that images of one patient are drawn together.

## DICOM

`cxr/dicom_io.py` turns a DICOM radiograph into an image in the order of the standard's grayscale pipeline: Rescale Slope and Intercept (or a Modality LUT), then the VOI LUT or the first Window Center and Width with the file's VOI LUT Function (LINEAR, LINEAR_EXACT or SIGMOID), else the 0.5-99.5th percentile; MONOCHROME1 images are inverted so bone is bright in every image; Pixel Spacing or Imager Pixel Spacing allows resampling to a fixed size in millimetres. `tests/test_dicom.py` writes DICOM files with known values and checks each case: MONOCHROME1 against MONOCHROME2, rescale plus window, the three window functions, multi-valued windows, a VOI LUT sequence, signed 16-bit pixels, imager pixel spacing, a colour image that must be refused, and a round trip through a file. A tenth test reads three real computed radiography files from an Agfa CR system that ship with pydicom (MONOCHROME1, 12-bit, rescale and window) and checks that the output equals pydicom's own modality and VOI LUT functions exactly.

## Limitations

- Patient IDs come from matching images to NIH's files. The match is exact for all 3,578 images, but it relies on NIH's file names: two NIH files can hold the same radiograph (one such pair is in ChestX-Det), so a patient could in principle appear under two IDs. Intervals are by patient throughout.
- The images are 8-bit PNGs already windowed by NIH, so the DICOM code is tested on files written for the tests and on three real CR files, not on this dataset.
- ChestX-Det's labels are its radiologists' merged boxes, so agreement among its own readers cannot be measured; the 77 images that NIH's radiologists also boxed give only a small view of agreement between two teams.
- One small model trained for 5 epochs on a CPU at half resolution: a baseline, not a product model. Small findings (nodules, calcifications, fractures) suffer most at 512 x 512.

## Run it

```bash
pip install -r requirements.txt
python -m cxr.data --root CHESTX_DET_DIR --out cache --size 512     # decode and resize once
./run_all.sh                                                       # train, predict, evaluate; resumable
NIHMETA=NIH_METADATA_DIR ./run_extras.sh      # NIH mapping, patients and views, report labels, NIH boxes, outside models
./run_patient_split.sh                        # the same detector on a patient-disjoint split
python scripts/report.py                      # the tables of this README, from results/
python tests/test_dicom.py                    # or: python -m pytest tests
```

`NIH_METADATA_DIR` holds `Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv`, `test_list.txt` and `train_val_list.txt` from NIH ChestX-ray14. The NIH images are read straight from the archives (the official ones, or copies on the Hugging Face Hub); only 32 x 32 thumbnails are kept, apart from the 880 images with NIH boxes.

## Licences

Code: MIT. ChestX-Det annotations: Apache-2.0 (Deepwise AI Lab; Lian et al., "A Structure-Aware Relation Network for Thoracic Diseases Detection and Segmentation", IEEE TMI 2021; Liu et al., "ChestX-Det10: Chest X-ray Dataset on Detection of Thoracic Abnormalities", 2020).

Images: NIH ChestX-ray14 (Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", CVPR 2017), downloadable from https://nihcc.app.box.com/v/ChestXray-NIHCC. The NIH Clinical Center is the data provider.
