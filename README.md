# Chest X-ray findings: a detector trained on a CPU, and the evaluation a product would need

A detector for 13 thoracic findings on frontal chest radiographs, trained on [ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset) on an ordinary 2-core CPU, and evaluated the way a clinical product has to be: per finding, with the trade-off between sensitivity and false positives per image (FROC), with bootstrap intervals, and with the limits of the data stated. A DICOM reader with tests is included, because real radiographs arrive as DICOM, not as PNG.

RESULTS_PLACEHOLDER

## Data

ChestX-Det: 3,578 frontal radiographs from NIH ChestX-ray14 (1024 x 1024, 8-bit), with 9,639 boxes and contours for 13 findings drawn by three board-certified radiologists, in the official split (train 3,025 images and 7,905 boxes; test 553 images and 1,734 boxes; 611 images have no finding). Images are read from the Hugging Face copy [`MedOtter/ChestX-Det`](https://huggingface.co/datasets/MedOtter/ChestX-Det) (annotations Apache-2.0, images from NIH ChestX-ray14).

## Method

- **Model:** Faster R-CNN with a MobileNetV3-Large FPN backbone (torchvision, COCO-pretrained), 14 outputs (13 findings and background), at 512 x 512 (half the original size, to train on a CPU).
- **Class imbalance:** repeat-factor sampling (Gupta et al., LVIS, CVPR 2019): an image is repeated max(1, sqrt(0.3 / f)) times per epoch, where f is the share of training images with its rarest finding, so masses and pneumothoraces are seen two to three times as often as consolidations.
- **Augmentation:** gamma, contrast and brightness only. No horizontal flips: left and right matter on a chest radiograph (the heart, the side of an effusion).
- **Training:** 5 epochs of SGD (momentum 0.9, learning rate 0.01 with warm-up and cosine decay, batch 4); a checkpoint after every epoch and parameters and losses logged to MLflow.
- **Evaluation** (`scripts/evaluate.py`): AP at IoU 0.5 and 0.3 per finding; FROC, the sensitivity per box at 1/8 to 8 false positives per image over all 553 test images (a hit at IoU 0.3), and its mean (CPM); image-level AUC from the highest score of each finding; the sensitivity at one false positive per image and the false positives needed for 80% sensitivity; 95% bootstrap intervals over images (1,000 resamples).

## DICOM

`cxr/dicom_io.py` turns a DICOM radiograph into an image in the order of the standard's grayscale pipeline: Rescale Slope and Intercept (or a Modality LUT), then the VOI LUT or the first Window Center and Width with the file's VOI LUT Function (LINEAR, LINEAR_EXACT or SIGMOID), else the 0.5-99.5th percentile; MONOCHROME1 images are inverted so bone is bright in every image; Pixel Spacing or Imager Pixel Spacing allows resampling to a fixed size in millimetres. `tests/test_dicom.py` writes DICOM files with known values and checks each case: MONOCHROME1 against MONOCHROME2, rescale plus window, the three window functions, multi-valued windows, a VOI LUT sequence, signed 16-bit pixels, imager pixel spacing, a colour image that must be refused, and a round trip through a file.

## Limitations

- ChestX-Det has no patient IDs, so the official train and test splits may share patients, and the bootstrap treats images as independent. With patient IDs, the split and the bootstrap should both be by patient.
- The images are 8-bit PNGs already windowed by NIH, so the DICOM code is tested on files written for the tests, not on this dataset.
- Labels are the radiologists' merged boxes; reader agreement cannot be measured from this release.
- One small model trained for 5 epochs on a CPU at half resolution: a baseline, not a product model. Small findings (nodules, calcifications, fractures) suffer most at 512 x 512.

## Run it

```bash
pip install -r requirements.txt
python -m cxr.data --root CHESTX_DET_DIR --out cache --size 512     # decode and resize once
./run_all.sh                                                       # train, predict, evaluate; resumable
python tests/test_dicom.py                                         # or: python -m pytest tests
```

## Licences

Code: MIT. ChestX-Det annotations: Apache-2.0 (Deepwise AI Lab; Lian et al., "A Structure-Aware Relation Network for Thoracic Diseases Detection and Segmentation", IEEE TMI 2021; Liu et al., "ChestX-Det10: Chest X-ray Dataset on Detection of Thoracic Abnormalities", 2020).

Images: NIH ChestX-ray14 (Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", CVPR 2017), downloadable from https://nihcc.app.box.com/v/ChestXray-NIHCC. The NIH Clinical Center is the data provider.
