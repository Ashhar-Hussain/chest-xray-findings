### Per finding, official test set (553 images; intervals resample patients)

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

### By patient and by view (intervals resample patients)

| Test images | n | mAP@0.5 | CPM (FROC) | Mean image AUC |
| --- | --- | --- | --- | --- |
| All test images | 553 | 0.311 (0.28-0.35) | 0.614 (0.59-0.64) | 0.822 (0.80-0.84) |
| Patients not in training | 174 | 0.210 (0.18-0.27) | 0.522 (0.47-0.58) | 0.785 (0.74-0.83) |
| Patients also in training | 379 | 0.346 (0.31-0.39) | 0.639 (0.61-0.67) | 0.834 (0.81-0.85) |
| PA view | 375 | 0.309 (0.27-0.36) | 0.612 (0.58-0.65) | 0.826 (0.80-0.85) |
| AP view | 178 | 0.316 (0.27-0.37) | 0.594 (0.54-0.64) | 0.788 (0.75-0.83) |

### Per finding: test images of new patients against patients also in training (AP@0.5, test boxes)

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

Patients: 553 test images from 438 patients; 275 of these patients also have training images, covering 379 test images. Views: {'train': {'AP': 934, 'PA': 2091}, 'test': {'AP': 178, 'PA': 375}}.

### Report-mined labels (NIH) against radiologists' boxes (ChestX-Det), all images

| Finding | Box and report | Box only | Report only | Kappa | Report finds a boxed finding | Report confirmed by a box |
| --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 170 | 127 | 598 | 0.23 (0.18-0.27) | 57.2% (50-64) | 22.1% (18-26) |
| Cardiomegaly | 70 | 223 | 40 | 0.32 (0.25-0.39) | 23.9% (18-30) | 63.6% (53-74) |
| Consolidation | 257 | 1385 | 142 | 0.09 (0.06-0.12) | 15.7% (14-18) | 64.4% (58-70) |
| Effusion | 595 | 846 | 183 | 0.35 (0.32-0.39) | 41.3% (38-45) | 76.5% (72-80) |
| Emphysema | 12 | 164 | 102 | 0.05 (-0.01-0.10) | 6.8% (2-12) | 10.5% (4-18) |
| Fibrosis | 107 | 393 | 217 | 0.17 (0.12-0.22) | 21.4% (17-26) | 33.0% (27-39) |
| Mass | 83 | 65 | 307 | 0.26 (0.19-0.34) | 56.1% (44-67) | 21.3% (16-27) |
| Nodule | 175 | 217 | 413 | 0.26 (0.21-0.31) | 44.6% (39-50) | 29.8% (25-35) |
| Pleural Thickening | 142 | 357 | 269 | 0.21 (0.16-0.27) | 28.5% (23-34) | 34.5% (28-41) |
| Pneumothorax | 151 | 38 | 269 | 0.46 (0.38-0.53) | 79.9% (72-87) | 36.0% (29-43) |

### NIH's radiologist boxes: 602 images of patients the detector did not see (136 left out)

| Finding | NIH boxes | Found (IoU >= 0.3) at the 1 FP/image threshold | Same threshold, ChestX-Det test |
| --- | --- | --- | --- |
| Atelectasis | 153 | 38.6% (31-46) | 82.4% |
| Cardiomegaly | 124 | 96.8% (93-99) | 100.0% |
| Effusion | 134 | 56.0% (48-64) | 82.0% |
| Mass | 73 | 64.4% (52-75) | 58.8% |
| Nodule | 73 | 32.9% (22-44) | 21.2% |
| Pneumothorax | 86 | 51.2% (40-62) | 45.2% |

### Two teams of radiologists on the same 77 images

| Finding | NIH boxes | ChestX-Det marks the same finding | Median IoU when it does | IoU >= 0.3 |
| --- | --- | --- | --- | --- |
| Atelectasis | 13 | 3 | 0.52 | 3 |
| Cardiomegaly | 6 | 4 | 0.53 | 4 |
| Effusion | 4 | 4 | 0.15 | 1 |
| Mass | 5 | 1 | 0.70 | 1 |
| Nodule | 3 | 3 | 0.38 | 2 |
| Pneumothorax | 6 | 5 | 0.37 | 3 |

### Classifiers trained at other hospitals, official split, all test images (553 test images; image AUC; in brackets the detector minus the classifier, 95% interval, resampling patients)

| Finding | Test images with it | Detector | PadChest | MIMIC-CXR | CheXpert |
| --- | --- | --- | --- | --- | --- |
| Atelectasis | 48 | 0.827 | 0.723 (+0.104; +0.04 to +0.18) | 0.565 (+0.263; +0.16 to +0.37) | 0.594 (+0.234; +0.13 to +0.35) |
| Cardiomegaly | 70 | 0.955 | 0.877 (+0.078; +0.04 to +0.12) | 0.708 (+0.247; +0.19 to +0.31) | 0.797 (+0.158; +0.10 to +0.21) |
| Consolidation | 293 | 0.888 | 0.773 (+0.114; +0.08 to +0.16) | 0.700 (+0.188; +0.14 to +0.23) | 0.758 (+0.130; +0.09 to +0.17) |
| Effusion | 256 | 0.915 | 0.835 (+0.080; +0.05 to +0.11) | 0.792 (+0.123; +0.09 to +0.16) | 0.790 (+0.125; +0.08 to +0.17) |
| Emphysema | 39 | 0.921 | 0.777 (+0.144; +0.06 to +0.24) |  |  |
| Fibrosis | 82 | 0.794 | 0.533 (+0.261; +0.19 to +0.33) |  |  |
| Fracture | 76 | 0.770 | 0.598 (+0.172; +0.09 to +0.26) | 0.587 (+0.183; +0.07 to +0.31) | 0.640 (+0.130; +0.03 to +0.22) |
| Mass | 33 | 0.733 | 0.684 (+0.049; -0.07 to +0.17) | 0.608 (+0.126; +0.00 to +0.26) | 0.553 (+0.181; +0.05 to +0.31) |
| Nodule | 79 | 0.728 | 0.597 (+0.131; +0.05 to +0.22) | 0.520 (+0.209; +0.12 to +0.29) | 0.398 (+0.331; +0.23 to +0.43) |
| Pleural Thickening | 87 | 0.847 | 0.534 (+0.314; +0.24 to +0.39) |  |  |
| Pneumothorax | 35 | 0.774 | 0.663 (+0.112; +0.03 to +0.20) | 0.571 (+0.203; +0.12 to +0.30) | 0.631 (+0.143; +0.04 to +0.24) |

### Classifiers trained at other hospitals, official split, test images of new patients (174 test images; image AUC; in brackets the detector minus the classifier, 95% interval, resampling patients)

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

