# Chest X-ray findings: a detector trained on a CPU, and the checks a clinical product needs

A detector for 13 thoracic findings on frontal chest radiographs, trained on [ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset) on an ordinary 2-core CPU, and evaluated the way a clinical product has to be: per finding, with the trade-off between sensitivity and false positives per image (FROC), with bootstrap intervals by patient, and with the limits of the data measured rather than assumed. A DICOM reader with tests is included, because real radiographs arrive as DICOM, not as PNG.

On the way it found two problems with the benchmark itself. **ChestX-Det's official test set shares patients with its training set:** 379 of the 553 test images (69%) belong to patients who also have images in training, and one radiograph is in both splits. And **labels mined from radiology reports agree poorly with the radiologists' boxes** on the same images (Cohen's kappa 0.05 to 0.46). Both were measured by matching every ChestX-Det image back to its NIH ChestX-ray14 file; the mapping is shared here, so others can split by patient.

RESULTS_PLACEHOLDER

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

So results on the official split are reported twice below: for all test images, and for the 174 test images of patients the model never saw; and the same detector is trained again on a split that keeps every patient on one side ([`scripts/patient_split.py`](scripts/patient_split.py)).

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


## Related work

- NIH's own split of ChestX-ray14 keeps patients apart (its 28,008 train/val patients and 2,797 test patients share none); ChestX-Det drew images from both lists and split them again without patients.
- NIH's labels were mined from reports. A radiologist who reviewed about 700 images found their positive predictive values mostly 10 to 30% lower than documented (Oakden-Rayner, Academic Radiology 2020), and Google re-labelled four findings with adjudicated radiologist panels (Majkowska et al., Radiology 2020). The table above measures the same gap on ChestX-Det's images, against a second team's boxes, for 10 findings.
- The outside classifiers come from TorchXRayVision (Cohen et al., MIDL 2022).

## Data

ChestX-Det: 3,578 frontal radiographs from NIH ChestX-ray14 (1024 x 1024, 8-bit), with 9,639 boxes and contours for 13 findings drawn by three board-certified radiologists, in the official split (train 3,025 images and 7,905 boxes; test 553 images and 1,734 boxes; 611 images have no finding). Images are read from the Hugging Face copy [`MedOtter/ChestX-Det`](https://huggingface.co/datasets/MedOtter/ChestX-Det) (annotations Apache-2.0, images from NIH ChestX-ray14).

## Method

- **Model:** Faster R-CNN with a MobileNetV3-Large FPN backbone (torchvision, COCO-pretrained), 14 outputs (13 findings and background), at 512 x 512 (half the original size, to train on a CPU).
- **Class imbalance:** repeat-factor sampling (Gupta et al., LVIS, CVPR 2019): an image is repeated max(1, sqrt(0.3 / f)) times per epoch, where f is the share of training images with its rarest finding, so masses and pneumothoraces are seen two to three times as often as consolidations.
- **Augmentation:** gamma, contrast and brightness only. No horizontal flips: left and right matter on a chest radiograph (the heart, the side of an effusion).
- **Training:** 5 epochs of SGD (momentum 0.9, learning rate 0.01 with warm-up and cosine decay, batch 4); a checkpoint after every epoch and parameters and losses logged to MLflow.
- **Evaluation** (`scripts/evaluate.py`): AP at IoU 0.5 and 0.3 per finding; FROC, the sensitivity per box at 1/8 to 8 false positives per image over all 553 test images (a hit at IoU 0.3), and its mean (CPM); image-level AUC from the highest score of each finding; the sensitivity at one false positive per image and the false positives needed for 80% sensitivity; 95% bootstrap intervals (1,000 resamples) over patients, using the patient IDs recovered below, so that images of one patient are drawn together.

## DICOM

`cxr/dicom_io.py` turns a DICOM radiograph into an image in the order of the standard's grayscale pipeline: Rescale Slope and Intercept (or a Modality LUT), then the VOI LUT or the first Window Center and Width with the file's VOI LUT Function (LINEAR, LINEAR_EXACT or SIGMOID), else the 0.5-99.5th percentile; MONOCHROME1 images are inverted so bone is bright in every image; Pixel Spacing or Imager Pixel Spacing allows resampling to a fixed size in millimetres. `tests/test_dicom.py` writes DICOM files with known values and checks each case: MONOCHROME1 against MONOCHROME2, rescale plus window, the three window functions, multi-valued windows, a VOI LUT sequence, signed 16-bit pixels, imager pixel spacing, a colour image that must be refused, and a round trip through a file. A tenth test reads three real computed radiography files from an Agfa CR system that ship with pydicom (MONOCHROME1, 12-bit, rescale and window) and checks that the output equals pydicom's own modality and VOI LUT functions exactly.

## Limitations

- Patient IDs come from matching images to NIH's files. The match is exact for all 3,578 images, but it relies on NIH's file names: two NIH files can hold the same radiograph (one such pair is in ChestX-Det), so a patient could in principle appear under two IDs. Intervals are by patient throughout.
- The images are 8-bit PNGs already windowed by NIH, so the DICOM code is tested on files written for the tests and on three real CR files, not on this dataset.
- Labels are the radiologists' merged boxes; reader agreement cannot be measured from this release.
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
