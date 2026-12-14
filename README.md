# Computer Vision Projects

A collection of classical and applied computer vision projects implemented in Python using OpenCV and NumPy.

---

## Projects Index

| # | Project | Core Techniques | Directory |
| :-: | :--- | :--- | :--- |
| 01 | **Egyptian Currency Coin Counter & Sorter** | Canny Edge Detection, Contour Filtering, Hough Circle Transform, Reference-Scale Calibration | [`Coin_Counter/`](./Coin_Counter) |

---

## 01. Egyptian Currency Coin Counter & Sorter

A size-calibrated coin detection and classification pipeline that counts scattered Egyptian coins (`1 EGP`, `50 pt`, and `25 pt`) from a single overhead image, converts pixel radii into physical millimeters using an in-frame `85.6 mm` reference card, and computes the total value.

### Visual Results

| Original Input (`Coin_Counter/data/Scatered_Coins.jpeg`) | Annotated Output (`Coin_Counter/results/Scatered_Coins_out.jpg`) |
| :---: | :---: |
| <img src="Coin_Counter/data/Scatered_Coins.jpeg" width="380" alt="Input coins with reference card"/> | <img src="Coin_Counter/results/Scatered_Coins_out.jpg" width="380" alt="Detected coins and total value"/> |

#### Sample Evaluation
* **Ground Truth:** 14 coins (`6 × 1 EGP`, `5 × 50 pt`, `3 × 25 pt`) = **9.25 EGP**
* **Model Output:** **14 coins** (`100%` detection recall, `0` false positives) = **9.00 EGP** (`97.3%` value accuracy)
* **Error Analysis:** One brass `50 pt` coin had bright specular reflection along its rim and measured `20.6 mm` (`0.1 mm` above the `25 pt` coins at `20.5 mm`), accounting for the `0.25 EGP` variance.

### Pipeline & Key Engineering Adjustments
1. **Scale Calibration (`find_card`):** Resizes the image (`max dim = 1200 px`), applies grayscale conversion and Gaussian blur (`7×7`, $\sigma = 1.5$), and runs Canny edge detection (`40, 120`) with morphological dilation to isolate the `85.6 mm` reference card (`aspect ratio 1.45–1.75`, `fill > 0.85`) and compute `mm_per_px`.
2. **Outer-Rim Circle Detection (`cv2.HoughCircles`):** Tuned `minRadius = int(10.2 / mm_per_px)` and `param2 = 36` so bi-metallic `1 EGP` coins lock onto their outer silver edge rather than their inner brass core, while filtering out circles inside the reference card via `cv2.pointPolygonTest`.
3. **Empirical Denomination Binning:** Calibrated reference diameters (`1 EGP: 24.0 mm`, `50 pt: 21.7 mm`, `25 pt: 20.3 mm`, `tolerance: 1.2 mm`) to compensate for minor perspective foreshortening across the capture plane.

### Repository Structure

```text
Computer-Vision-Projects/
├── Coin_Counter/
│   ├── data/
│   │   └── Scatered_Coins.jpeg        # Overhead input image with reference card
│   ├── results/
│   │   └── Scatered_Coins_out.jpg     # Annotated output with detections & total
│   ├── main.py                        # Detection, calibration, and classification script
│   └── requirements.txt               # Project dependencies (opencv-python, numpy)
├── .gitignore
└── README.md