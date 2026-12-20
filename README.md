<div align="center">

# Computer Vision Projects

**10 computer vision projects, from classical geometry to deep learning, each with measured results**

CSE381 / CSE5635 Computer Vision · MSA University · Fall 2026

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-kNN-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-web%20app-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![Release](https://img.shields.io/github/v/release/Ahmed-Mazhar1/computer-vision-projects)

<img src="assets/social_preview.png" alt="Collage of project results" width="100%">

</div>

## Highlights
- **Pneumonia screening from chest X-rays:** 99.5% of pneumonia cases caught (388 of 390), ROC-AUC 0.979, with occlusion maps showing where the model looks.
- **Build-Your-Own-ISP web app:** turns a raw camera sensor image into a photo step by step. Tested on a RAW photo I took with my iPhone 11 Pro.
- **HDR fusion:** merges handheld exposure brackets; recovers the detail of a sunlit window that is pure white in any single shot (2.8× the highlight detail).
- **Classical vs deep learning on leaf diseases:** colour + texture features with kNN reach 90.8%; a fine-tuned ResNet-18 reaches 94.2%, with 37% fewer mistakes.
- **Every project measures itself:** ground-truth tests (often on synthetic data with known answers), real photos, and an honest *Limitations* section in each README.

## Gallery
<table>
<tr>
<td width="33%"><a href="./Document_Scanner"><img src="assets/gallery/01_document_scanner.jpg" alt="Document scanner"></a><br><b><a href="./Document_Scanner">1 · Document &amp; ID Scanner</a></b><br><sub>Tilted phone photo → flat scan (homography)</sub></td>
<td width="33%"><a href="./Lane_Detector"><img src="assets/gallery/02_lane_detector.jpg" alt="Lane detector"></a><br><b><a href="./Lane_Detector">2 · Lane &amp; Vehicle-Edge Detector</a></b><br><sub>Hough lanes, offset and departure warning</sub></td>
<td width="33%"><a href="./Panorama_Stitcher"><img src="assets/gallery/03_panorama.jpg" alt="Panorama"></a><br><b><a href="./Panorama_Stitcher">3 · Panorama Stitcher</a></b><br><sub>SIFT/ORB, RANSAC, automatic ordering, blending</sub></td>
</tr>
<tr>
<td><a href="./Coin_Counter"><img src="assets/gallery/04_coin_counter.jpg" alt="Coin counter"></a><br><b><a href="./Coin_Counter">4 · Egyptian Coin Counter</a></b><br><sub>Hough circles + card for scale → total in EGP</sub></td>
<td><a href="./Bubble_Sheet_Grader"><img src="assets/gallery/05_bubble_sheet.jpg" alt="Bubble sheet grader"></a><br><b><a href="./Bubble_Sheet_Grader">5 · Bubble-Sheet Exam Grader</a></b><br><sub>Marker homography, bubble darkness, answer key</sub></td>
<td><a href="./Court_Line_Detector"><img src="assets/gallery/06_court_lines.jpg" alt="Court lines"></a><br><b><a href="./Court_Line_Detector">6 · Sports Court Line Detector</a></b><br><sub>Court lines → template fit → top-down view</sub></td>
</tr>
<tr>
<td><a href="./HDR_Fusion"><img src="assets/gallery/10_hdr.jpg" alt="HDR fusion"></a><br><b><a href="./HDR_Fusion">10 · Multi-Exposure HDR Fusion</a></b><br><sub>Align, linearize, merge, tone map, ghost removal</sub></td>
<td><a href="./ISP_Demo"><img src="assets/gallery/11_isp.jpg" alt="ISP demo"></a><br><b><a href="./ISP_Demo">11 · Build-Your-Own-ISP</a></b><br><sub>RAW → demosaic → white balance → gamma (Streamlit)</sub></td>
<td><a href="./Leaf_Disease_Classifier"><img src="assets/gallery/13_leaf.jpg" alt="Leaf disease"></a><br><b><a href="./Leaf_Disease_Classifier">13 · Leaf-Disease Classifier</a></b><br><sub>Colour/texture + kNN vs fine-tuned ResNet-18</sub></td>
</tr>
<tr>
<td><a href="./Medical_Screening_Classifier"><img src="assets/gallery/18_medical.jpg" alt="Medical screening"></a><br><b><a href="./Medical_Screening_Classifier">18 · Medical Screening Classifier</a></b><br><sub>Pneumonia from chest X-rays + occlusion maps</sub></td>
<td></td>
<td></td>
</tr>
</table>

## Projects
Numbers are the project numbers in the course catalog. Tier 1 = foundational (weeks 1–6 tools), Tier 2 = intermediate (adds weeks 8–10), Tier 3 = advanced (adds weeks 11–14 learned methods).

| # | Project | Tier | Main techniques | Headline result |
| :-: | :--- | :-: | :--- | :--- |
| 1 | [**Document & ID Scanner**](./Document_Scanner) | 1 | Canny, contours, homography, adaptive threshold | Flat scan from a tilted phone photo of a page or ID card |
| 2 | [**Ring-Road Lane & Vehicle-Edge Detector**](./Lane_Detector) | 1 | Canny, trapezoidal ROI, HoughLinesP, left/right split, temporal smoothing, departure warning | Synthetic road clips with ground truth: line error about 10–15 px of 960, offset error 0.05 m mean. On two real clips much weaker: both lines found on only 25–31% of frames |
| 3 | [**Landmark & Campus Panorama Stitcher**](./Panorama_Stitcher) | 1 | SIFT/ORB, ratio test, RANSAC homography, automatic ordering, gain compensation, feather blending | 4 of 4 door photos linked and ordered correctly into one panorama |
| 4 | [**Egyptian Currency Coin Counter & Sorter**](./Coin_Counter) | 1 | Hough circles, reference card for scale, diameter classification | 14 of 14 coins detected; 9.00 EGP predicted vs 9.25 EGP actual (97.3%) |
| 5 | [**Automated Bubble-Sheet Exam Grader**](./Bubble_Sheet_Grader) | 1 | Corner-marker homography, per-bubble darkness, answer key, manual review | 9 sheets graded (average 18.4 / 20); 174 of 180 answers read directly, 6 flagged for review. An upside-down sheet is not graded (documented) |
| 6 | [**Sports Court Line Detector & Top-Down View**](./Court_Line_Detector) | 1 | Top-hat line mask, HoughLinesP, template fit, homography, tactical diagram | Synthetic photos: corners within 3 px on 5 of 6 (one fails); hand-clicked corners 6–12 px off pulled back to within 4 px |
| 10 | [**Multi-Exposure HDR Fusion**](./HDR_Fusion) | 2 | MTB alignment, sRGB / Debevec linearization, hat weighting, radiance map, ghost removal, local (bilateral) and Reinhard tone mapping, Mertens comparison | Synthetic desert scene: 0.08–0.14 stops radiance error; ghost removal cuts error where a person walked from 0.94 to 0.19 stops (0% false alarms). Real iPhone bracket: 2.8× the highlight detail of the best single shot |
| 11 | [**Build-Your-Own-ISP Demo**](./ISP_Demo) | 2 | Streamlit app: black level, 5 demosaic methods, gray-world / white-patch / as-shot white balance, DNG colour matrix, gamma | Simulated RAW: bilinear matches OpenCV exactly (29.7 dB) and beats nearest by 3.2 dB; gray-world fails on colourful scenes (20.9 vs 29.7 dB). Real iPhone 11 Pro DNG: colours close to the phone's own JPEG |
| 13 | [**Crop Leaf-Disease Classifier**](./Leaf_Disease_Classifier) | 3 | HSV histograms, LBP and GLCM texture + kNN vs ResNet-18 (frozen head, then fine-tuned `layer4`) | 10 tomato classes, 866 test images: kNN 90.8%, ResNet-18 94.2% (macro-F1 0.943), 50 vs 80 mistakes. Frozen ImageNet features alone lost to kNN; fine-tuning made the CNN win |
| 18 | [**Medical Imaging Screening Classifier**](./Medical_Screening_Classifier) | 3 | ResNet-18 transfer learning, class-weighted loss, threshold tuned on validation, occlusion maps | 624 test X-rays: 89.3% accuracy, ROC-AUC 0.979, 99.5% pneumonia recall at 72.2% specificity (65 false alarms of 234 normal) |

Each project's README explains the method, shows the results and lists its limitations.

## How to run
Every project is self-contained, with its own `README.md` and `requirements.txt`.

```bash
git clone https://github.com/Ahmed-Mazhar1/computer-vision-projects.git
cd computer-vision-projects/<project folder>
pip install -r requirements.txt
```

| Project | Run | Data |
| :--- | :--- | :--- |
| Document_Scanner, Coin_Counter, Bubble_Sheet_Grader, Panorama_Stitcher, Lane_Detector, Court_Line_Detector | `python main.py` | Included (`data/`) |
| HDR_Fusion | `python main.py` (my photos), `python evaluate.py` (synthetic tests) | Included (`data/`) |
| ISP_Demo | `streamlit run app.py` | Included (`samples/`, incl. my iPhone RAW) |
| Medical_Screening_Classifier | Jupyter: `pneumonia_classifier.ipynb` | [Chest X-Ray Pneumonia (Kaggle)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), not included |
| Leaf_Disease_Classifier | Jupyter: `leaf_disease_classifier.ipynb` | [PlantVillage (Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease), not included |

## Repository structure
```text
Computer-Vision-Projects/
├── Document_Scanner/              # 1  · homography scan
├── Lane_Detector/                 # 2  · lanes + departure warning
├── Panorama_Stitcher/             # 3  · feature matching + stitching
├── Coin_Counter/                  # 4  · Hough circles + scale
├── Bubble_Sheet_Grader/           # 5  · exam grading
├── Court_Line_Detector/           # 6  · court lines + top-down view
├── HDR_Fusion/                    # 10 · exposure-bracket HDR
├── ISP_Demo/                      # 11 · RAW-to-photo web app
├── Leaf_Disease_Classifier/       # 13 · kNN vs ResNet-18
├── Medical_Screening_Classifier/  # 18 · pneumonia X-ray classifier
├── assets/                        # images for this README
├── .gitignore
└── README.md
```
Each project folder holds its code, `data/` (or a download link), `results/`, `requirements.txt` and `README.md`.

## Course
**CSE381 / CSE5635 Computer Vision** — MSA University, Fall 2026
Course instructor: Prof. Ghada Abdelhady · TA: Eng. Youmna Ahmed

The projects come from the course's capstone & portfolio catalog: all six Tier 1 projects, plus two Tier 2 and two Tier 3 projects.

## About me
**Ahmed Mazhar (Medo)** — Computer Systems Engineering student at MSA University.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-ahmed--mazhar--ah2004-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ahmed-mazhar-ah2004)
[![GitHub](https://img.shields.io/badge/GitHub-Ahmed--Mazhar1-181717?logo=github&logoColor=white)](https://github.com/Ahmed-Mazhar1)
