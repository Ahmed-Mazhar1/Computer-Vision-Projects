# Pneumonia Screening from Chest X-Rays — Transfer Learning + Interpretability

**CSE381 / CSE5635 Computer Vision — Capstone Project 18 (Medical Imaging Screening Classifier)**, MSA University
Instructor: Prof. Ghada Abdelhady · TA: Eng. Youmna Ahmed

Classifies pediatric chest X-rays as **NORMAL** or **PNEUMONIA** with a transfer-learned ResNet-18, reports metrics suited to imbalanced medical data, explains predictions with occlusion maps, and breaks results down by pneumonia subtype (bacterial vs. viral).

## Results (held-out test set, 624 images)

| Metric | Value |
|---|---|
| Accuracy | **0.893** |
| ROC-AUC | **0.979** |
| Pneumonia recall (sensitivity) | **0.995** (2 missed out of 390) |
| Normal recall (specificity) | 0.722 (65 false alarms out of 234) |
| Pneumonia precision | 0.857 |
| Macro F1 | 0.878 |
| Decision threshold | 0.65 (chosen on validation, never on test) |

The model catches 99.5% of pneumonia cases at the cost of some false alarms on normal X-rays. That trade-off suits a screening tool: a false alarm costs a second look by a doctor, while a missed case costs much more.

### Training: frozen head vs. fine-tuning
| Stage | Best val accuracy | Best val macro-F1 |
|---|---|---|
| Stage 1: frozen backbone, train head only (6 epochs) | 0.889 | 0.870 |
| Stage 2: + fine-tune `layer4` (4 epochs) | **0.977** | **0.970** |

Training only the head plateaued at about 0.89 validation accuracy. Fine-tuning the last residual block raised it to 0.977, and the train–val gap stayed under 1%, so there is no sign of overfitting.

![Training curves](outputs/training_curves.png)

### Confusion matrix and ROC
![Confusion matrices and ROC curve](outputs/confusion_and_roc.png)

Tuning the threshold on validation (0.5 → 0.65) cut false alarms from 73 to 65 without adding any missed cases.

### Stretch goal: results by pneumonia subtype
| Group | n | Correct | Rate |
|---|---|---|---|
| Normal | 234 | 169 | 0.722 (specificity) |
| Bacterial pneumonia | 242 | 240 | 0.992 (recall) |
| Viral pneumonia | 148 | 148 | 1.000 (recall) |

We expected viral pneumonia, which usually looks more diffuse on X-ray, to be harder to detect. The model nevertheless found viral cases as reliably as bacterial ones.

![Per-subgroup results](outputs/subtype_results.png)

### Interpretability: occlusion maps
![Occlusion maps](outputs/occlusion_maps.png)

- **Correct pneumonia cases:** the important regions sit on the lung fields, where the opacities are. This is the evidence we want the model to use.
- **Normal case:** the important regions fall on the image border and a corner, outside the lungs. The model may partly rely on non-anatomical cues (borders, the "R" marker, framing). This is a known risk with this dataset.
- **Missed case:** the model gave it P(pneumonia) = 0.01, so covering any region cannot lower the score further and the map is empty. Occlusion maps carry little information for very confident negative predictions.

## Pipeline
1. **Data:** merge the official train set with the official val set (only 16 images), then make a stratified 90/10 train/val split. The official test set is never touched during training.
2. **Preprocessing:** grayscale → 3 channels, resize to 224, light augmentation (±10° rotation, small crops, brightness/contrast). No horizontal flip, because the heart sits on the left.
3. **Model:** ResNet-18 with ImageNet weights, backbone frozen, new head `Dropout(0.3) → Linear(512, 2)`.
4. **Imbalance:** class-weighted cross-entropy (about 3 pneumonia : 1 normal).
5. **Stage 2:** unfreeze `layer4` and fine-tune with LR 1e-4. Keep the best epoch by validation macro-F1.
6. **Threshold:** the highest threshold on validation that keeps pneumonia recall ≥ 95%.
7. **Evaluation:** confusion matrix, precision / recall / F1, ROC-AUC, per-subtype rates, occlusion maps.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia): Kermany et al., *Cell* 2018, CC BY 4.0. About 5,860 pediatric chest X-rays. Not included in this repository: download it from Kaggle and extract `chest_xray/` into this folder.

| Split | Normal | Pneumonia | Total |
|---|---|---|---|
| Train | 1214 | 3494 | 4708 |
| Validation | 135 | 389 | 524 |
| Test | 234 | 390 | 624 |

## How to run
```bash
git clone https://github.com/Ahmed-Mazhar1/computer-vision-projects.git
cd computer-vision-projects/Medical_Screening_Classifier
pip install -r requirements.txt
jupyter notebook pneumonia_classifier.ipynb
```
Put the extracted `chest_xray/` folder next to the notebook, or set `DATA_DIR` in the config cell.
**On Kaggle:** create a notebook, add the "chest-xray-pneumonia" dataset and enable the GPU. The path is detected automatically.

Training took about 45 minutes on a laptop CPU (about 3–4 minutes per epoch, 10 epochs). On a GPU it takes about 5–10 minutes.

## Project structure
```
Medical_Screening_Classifier/
├── pneumonia_classifier.ipynb   # full pipeline
├── requirements.txt
├── outputs/                     # figures + summary.txt (model weights not committed: re-create them by running the notebook)
└── chest_xray/                  # dataset (not committed, download from Kaggle)
```

## Limitations
- All patients are children from a single hospital, so results may not generalise to adults or other scanners.
- The test set is small (624 images) and is known to differ from the training data, which explains part of the gap between validation (0.977) and test (0.893) accuracy.
- Occlusion maps suggest the model may sometimes use cues outside the lungs.
- This is a screening aid for a course project, **not a diagnostic tool**.

## Possible improvements
- Crop the lungs before classification to remove border and marker cues.
- Use a larger backbone (ResNet-50, EfficientNet) or unfreeze more layers.
- Add Grad-CAM and compare it with the occlusion maps.
- Deploy as a Hugging Face Spaces demo.
