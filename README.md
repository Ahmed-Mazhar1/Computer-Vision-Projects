# Computer Vision Projects

A collection of classical and learned computer vision projects in Python, built for the CSE381 / CSE5635 Computer Vision course at MSA University. The classical projects use OpenCV and NumPy; the deep-learning project uses PyTorch, and the ISP demo is a Streamlit web app.

---

## Project Roadmap

| Catalog # | Project | Tier | Status | Directory |
| :-: | :--- | :-: | :-: | :--- |
| 4 | **Egyptian Currency Coin Counter & Sorter** | 1 | Done | [`Coin_Counter/`](./Coin_Counter) |
| 1 | **Automatic Document & ID Scanner** | 1 | Done | [`Document_Scanner/`](./Document_Scanner) |
| 5 | **Automated Bubble-Sheet Exam Grader** | 1 | Done | [`Bubble_Sheet_Grader/`](./Bubble_Sheet_Grader) |
| 3 | **Landmark & Campus Panorama Stitcher** | 1 | Done | [`Panorama_Stitcher/`](./Panorama_Stitcher) |
| 2 | **Ring-Road Lane & Vehicle-Edge Detector** | 1 | Done | [`Lane_Detector/`](./Lane_Detector) |
| 6 | **Sports Court Line Detector & Top-Down View** | 1 | Done | [`Court_Line_Detector/`](./Court_Line_Detector) |
| 18 | **Medical Imaging Screening Classifier** | 3 | Done | [`Medical_Screening_Classifier/`](./Medical_Screening_Classifier) |
| 11 | **Build-Your-Own-ISP Demo** | 2 | Done | [`ISP_Demo/`](./ISP_Demo) |
| 10 | **Multi-Exposure HDR Fusion** | 2 | Done | [`HDR_Fusion/`](./HDR_Fusion) |
| 13 | **Crop Leaf-Disease Classifier** | 3 | Done | [`Leaf_Disease_Classifier/`](./Leaf_Disease_Classifier) |

---

## Project Summaries

| Project | Main techniques | Headline result |
| :--- | :--- | :--- |
| [`Coin_Counter/`](./Coin_Counter) | Hough circles, reference card for scale, diameter classification | 14 of 14 coins detected, 9.00 EGP predicted vs 9.25 EGP actual (97.3%) |
| [`Document_Scanner/`](./Document_Scanner) | Canny, contours, homography, adaptive threshold | Flat scan from a tilted phone photo of a page or ID card |
| [`Bubble_Sheet_Grader/`](./Bubble_Sheet_Grader) | Corner-marker homography, per-bubble darkness, answer key, manual review | 9 graded sheets, average 18.4 / 20; 174 of 180 answers read directly, 6 flagged and fixed by hand. A sheet photographed upside down is not graded (documented limitation) |
| [`Panorama_Stitcher/`](./Panorama_Stitcher) | SIFT/ORB, ratio test, RANSAC homography, automatic ordering, gain compensation, feather blending | 4 of 4 door photos linked and ordered correctly into one panorama |
| [`Lane_Detector/`](./Lane_Detector) | Canny, trapezoidal ROI, HoughLinesP, slope-based left/right split, temporal smoothing, departure warning | Works on synthetic road clips with ground truth (line error about 10-15 px of 960, offset error 0.05 m mean). On two real clips it is much weaker: both lines are measured on only about 25-31% of frames, and the departure warning is not reliable. See its README |
| [`Court_Line_Detector/`](./Court_Line_Detector) | Top-hat line mask, HoughLinesP, template fit, homography, top-down warp, tactical diagram | Court type chosen by the user (basketball, football or table tennis). On synthetic photos the corners are found within 3 px on five of six photos (one fails), and corners clicked 6-12 px off are pulled back to within 4 px. Not yet measured on real photos |
| [`Medical_Screening_Classifier/`](./Medical_Screening_Classifier) | ResNet-18 transfer learning (frozen backbone + new head, then fine-tuned `layer4`), class-weighted loss, threshold tuned on validation, occlusion maps | On 624 held-out chest X-rays: 89.3% accuracy, ROC-AUC 0.979, 388 of 390 pneumonia cases caught (99.5% recall) at the cost of 65 false alarms out of 234 normal X-rays (72.2% specificity). Occlusion maps show the model sometimes uses cues outside the lungs |
| [`ISP_Demo/`](./ISP_Demo) | Streamlit app: black level, 5 demosaic methods (bilinear, Malvar, OpenCV...), gray-world / white-patch / as-shot white balance, DNG colour matrix, gamma; simulated RAW with ground truth | Stage-by-stage web demo; also tested on a real iPhone 11 Pro DNG (colours close to the phone's own JPEG with as-shot white balance + colour matrix). On 4 simulated RAW images: bilinear matches OpenCV exactly (29.7 dB on noisy RAW) and beats nearest by 3.2 dB; gray-world white balance fails on colourful scenes (20.9 dB vs 29.7 dB with the true gains); the sRGB curve beats Lab 9's 2.2 power (+0.7 dB) |
| [`HDR_Fusion/`](./HDR_Fusion) | Exposure-bracket merge: MTB alignment, sRGB / Debevec linearization, hat weighting, radiance map, ghost removal, local (bilateral) and Reinhard tone mapping, Mertens comparison; synthetic desert scene with ground truth | On a synthetic desert scene: 0.08-0.14 stops radiance error (linearizing cuts error ~3.6x, Debevec beats sRGB); ghost removal cuts error where a person walked from 0.94 to 0.19 stops with 0% false alarms; local tone map leaves no black pixels and doubles highlight detail. On a real handheld iPhone bracket of a sunlit window: 2.8x the highlight detail of the best single shot (window grid recovered) |
| [`Leaf_Disease_Classifier/`](./Leaf_Disease_Classifier) | Classical baseline (HSV colour histograms, LBP and GLCM texture + kNN) vs transfer-learned ResNet-18 (frozen head, then fine-tuned `layer4`) on the 10 PlantVillage tomato classes | On 866 test images: kNN 90.8% accuracy (colour alone 89.7%, texture alone 65.8%), ResNet-18 94.2% (macro-F1 0.943), i.e. 37% fewer mistakes (50 vs 80). Frozen ImageNet features alone (80.7% val) lost to kNN; fine-tuning made the CNN win. Hardest class: Early blight |

Each project's README lists its limitations.

---

## Setup

Each project is self-contained and has its own `README.md` and `requirements.txt`.

```bash
cd <project folder>
pip install -r requirements.txt
python main.py
```

`ISP_Demo/` is a web app: run `streamlit run app.py` instead of `python main.py`.

`Medical_Screening_Classifier/` is a Jupyter notebook instead of a script, and its dataset (about 1.2 GB) is not included. Download it from Kaggle first, then run `pneumonia_classifier.ipynb`. Its README has the steps.

---

## Repository Structure

```text
Computer-Vision-Projects/
├── Coin_Counter/
│   ├── data/
│   ├── results/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Document_Scanner/
│   ├── data/
│   ├── results/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Bubble_Sheet_Grader/
│   ├── data/
│   ├── results/
│   ├── template/
│   ├── answer_key.txt
│   ├── layout.py
│   ├── make_template.py
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Panorama_Stitcher/
│   ├── data/
│   ├── results/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Lane_Detector/
│   ├── data/
│   ├── data_synthetic/
│   ├── results/
│   ├── main.py
│   ├── make_test_clips.py
│   ├── evaluate.py
│   ├── requirements.txt
│   └── README.md
├── Court_Line_Detector/
│   ├── data/
│   ├── data_synthetic/
│   ├── results/
│   ├── main.py
│   ├── make_test_photos.py
│   ├── evaluate.py
│   ├── requirements.txt
│   └── README.md
├── Medical_Screening_Classifier/
│   ├── outputs/
│   ├── pneumonia_classifier.ipynb
│   ├── requirements.txt
│   └── README.md
├── ISP_Demo/
│   ├── samples/
│   ├── results/
│   ├── app.py
│   ├── isp.py
│   ├── make_samples.py
│   ├── evaluate.py
│   ├── requirements.txt
│   └── README.md
├── HDR_Fusion/
│   ├── data/
│   ├── results/
│   ├── hdr.py
│   ├── main.py
│   ├── make_synthetic.py
│   ├── evaluate.py
│   ├── requirements.txt
│   └── README.md
├── Leaf_Disease_Classifier/
│   ├── data/
│   ├── results/
│   ├── leaf_disease_classifier.ipynb
│   ├── requirements.txt
│   └── README.md
├── .gitignore
└── README.md
```
