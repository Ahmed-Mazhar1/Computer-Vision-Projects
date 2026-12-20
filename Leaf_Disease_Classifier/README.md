# Crop Leaf-Disease Classifier — Classical Features vs Transfer Learning

**CSE381 / CSE5635 Computer Vision — Project 13 (Tier 3)**, MSA University

Classifies tomato leaf photos into 10 classes (9 diseases + healthy). It builds a **classical baseline** first (hand-made colour and texture features + k-nearest neighbours, Week 11), then a **transfer-learned CNN** (ResNet-18, Week 12), and compares the two on the same test set.

## Pipeline
1. **Data:** the tomato classes of PlantVillage, up to 600 images per class (to keep CPU training short), split 70 / 15 / 15 (stratified).
2. **Classical baseline:**
   - **Colour:** HSV histograms (hue 18 bins, saturation 8, value 8) + mean / std of each HSV channel.
   - **Texture:** uniform LBP histograms (radius 1 and 3) + GLCM contrast, homogeneity, energy and correlation (2 distances × 4 angles).
   - Standardised, then **kNN** (distance-weighted), with `k` chosen on the validation set. Colour-only, texture-only and combined features are compared.
3. **CNN:** ImageNet ResNet-18, backbone frozen + new head (Dropout + Linear 512→10), then `layer4` fine-tuned with a small learning rate. Augmentation: flips, rotation, crops, slight colour jitter.
4. **Comparison:** accuracy, macro-F1, per-disease F1, normalised confusion matrices, prediction time, and the CNN's most confident mistakes.
5. **Stretch goal:** top-3 predictions on your own leaf photos in `my_leaves/`.

## Dataset
[PlantVillage (Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease) — Hughes & Salathé, 2015. Lab photos of single leaves on a plain background. It is **not included** in this repository.

Download it and extract it into `data/`. Any folder layout works: the notebook searches `data/` for folders starting with `Tomato` (e.g. `Tomato_Bacterial_spot`, `Tomato__Target_Spot`, `Tomato___healthy`), cleans the names, skips other crops, and ignores duplicate copies of the dataset inside the zip.

Classes: Bacterial spot, Early blight, Healthy, Late blight, Leaf Mold, Mosaic virus, Septoria leaf spot, Spider mites, Target Spot, Yellow Leaf Curl Virus.

## How to run
```bash
git clone https://github.com/Ahmed-Mazhar1/computer-vision-projects.git
cd computer-vision-projects/Leaf_Disease_Classifier
pip install -r requirements.txt
# extract the Kaggle zip into data/, then:
jupyter notebook leaf_disease_classifier.ipynb     # Run All
```
`results/` is empty until you run the notebook. It then holds the figures, `summary.txt` and the trained model (`resnet18_leaf.pt`, not committed).

Settings are in the first code cell: `MAX_PER_CLASS` (600; 0 = all ~16,000 tomato images), `EPOCHS_HEAD` (4), `EPOCHS_FT` (3), `CROP` (`"tomato"`; `"potato"` or `"pepper"` also work).

| Hardware | Approx. time (600 per class) |
|---|---|
| Kaggle / Colab GPU | ~5 min |
| Laptop CPU | ~30–45 min (set `EPOCHS_FT = 0` to halve it) |

## Results
Test set: 866 images (about 90 per class; Mosaic virus 56). Trained on a laptop CPU.

### Overall
| Model | Accuracy | Macro-F1 | Test mistakes | Time per image |
|---|---|---|---|---|
| kNN — colour only | 0.897 | 0.898 | | |
| kNN — texture only | 0.658 | 0.656 | | |
| kNN — colour + texture (k = 1) | 0.908 | 0.910 | 80 / 866 | ~7 ms (feature extraction) |
| **ResNet-18 (fine-tuned)** | **0.942** | **0.943** | **50 / 866** | ~18 ms |

- **The CNN makes 37% fewer mistakes** (50 vs 80), but it is about 2.5× slower per image on CPU and needs 10 minutes of training. kNN needs 42 s of feature extraction and no training.
- **Colour does most of the work for kNN** (0.897 alone). Texture alone is weak (0.658) but adds about 1 point on top of colour.
- **`k = 1` was the best kNN setting.** The single closest training photo predicting best suggests near-duplicate photos across the split (PlantVillage often has several photos of the same leaf, and the split is per photo, not per leaf). Both models' scores are probably somewhat optimistic for this reason.

### Training: frozen head vs fine-tuning
| Stage | Best val accuracy | Best val macro-F1 |
|---|---|---|
| Stage 1: frozen backbone, train head only (4 epochs) | 0.807 | 0.810 |
| Stage 2: + fine-tune `layer4` (3 epochs) | **0.960** | **0.960** |

With a frozen backbone, the CNN (0.807) was **worse than the kNN baseline** (0.917 on validation): generic ImageNet features plus a linear layer do not separate these diseases as well as simple colour statistics. Fine-tuning the last block was what made the CNN win. Accuracy was still rising at the last epoch, so more fine-tune epochs would probably help a little.

![Training curves](results/training_curves.png)

### Per disease (F1)
| Disease | kNN (colour + texture) | ResNet-18 |
|---|---|---|
| Bacterial spot | 0.950 | 0.955 |
| Early blight | 0.846 | 0.859 |
| Healthy | 0.989 | 0.989 |
| Late blight | 0.839 | **0.916** |
| Leaf Mold | 0.925 | **0.972** |
| Mosaic virus | **0.973** | 0.966 |
| Septoria leaf spot | 0.908 | 0.927 |
| Spider mites | 0.886 | **0.946** |
| Target Spot | 0.888 | 0.914 |
| Yellow Leaf Curl Virus | 0.894 | **0.984** |

- **Biggest CNN gains:** Yellow Leaf Curl Virus (+0.09), Late blight (+0.08), Spider mites (+0.06), Leaf Mold (+0.05). Leaf curl changes the leaf's *shape*, which colour and texture histograms cannot see.
- **Equal:** Healthy (0.989 both). Mosaic virus is slightly better with kNN, on only 56 test images.
- **Hardest for both: Early blight** (F1 0.85–0.86). Its brown ring spots get confused with Late blight, Target Spot and Septoria.

![Per-disease F1](results/per_class_f1.png)

### Confusion matrices
![Confusion matrices](results/confusion_matrices.png)

The same pairs confuse both models: **Late blight → Early blight** (7% of Late blight in both) and **Target Spot → Spider mites** (6% in both). The CNN removes most other confusions: Yellow Leaf Curl Virus and Mosaic virus reach 100% recall, Spider mites 98%.

![Most confident CNN mistakes](results/cnn_mistakes.png)

## Project structure
```
Leaf_Disease_Classifier/
├── leaf_disease_classifier.ipynb   # full pipeline: kNN baseline, ResNet-18, comparison
├── data/                           # PlantVillage goes here (not committed)
├── results/                        # empty until you run the notebook
├── my_leaves/                      # optional: your own leaf photos (stretch goal)
├── requirements.txt
└── README.md
```

## Limitations
- PlantVillage photos are taken in a lab (one leaf, plain background, even light), so scores on it are much higher than on real field photos. The `my_leaves/` cell shows how the model handles real photos; it was not run for these results.
- The background colour is not the same for every class (for example, some Late blight photos have a bluish background), so colour features, and possibly the CNN, may partly learn the background instead of the disease.
- The split is per photo, not per leaf, so near-duplicates of training photos can end up in the test set (see `k = 1`).
- Only tomato classes are used, at most 600 images per class, and the CNN was trained for only 7 epochs on CPU.
