# Egyptian Currency Coin Counter & Sorter

A classical computer vision pipeline built with Python, OpenCV, and NumPy that detects scattered Egyptian coins (`1 EGP`, `50 pt`, and `25 pt`) from a single overhead photo, calibrates physical scale using an in-frame standard reference card (`85.6 mm`), classifies each coin by diameter, and computes the total value.

---

## Visual Results

| Original Input (`data/Scatered_Coins.jpeg`) | Annotated Output (`results/Scatered_Coins_out.jpg`) |
| :---: | :---: |
| <img src="data/Scatered_Coins.jpeg" width="380" alt="Input coins with reference card"/> | <img src="results/Scatered_Coins_out.jpg" width="380" alt="Detected coins and total value"/> |

### Quantitative Evaluation

| Denomination | Real Count | Predicted Count | Real Value (EGP) | Predicted Value (EGP) |
| :--- | :---: | :---: | :---: | :---: |
| **1 EGP** | 6 | 6 | 6.00 | 6.00 |
| **50 pt** | 5 | 4 | 2.50 | 2.00 |
| **25 pt** | 3 | 4 | 0.75 | 1.00 |
| **Total** | **14** | **14** | **9.25** | **9.00** |

* **Detection Recall:** **100%** (14 / 14 coins detected with 0 false positives)
* **Value Accuracy:** **97.3%** (9.00 EGP predicted vs. 9.25 EGP actual)
* **Error Analysis:** One brass `50 pt` coin had bright specular reflection along its outer edge, so its detected circle clipped slightly inside the rim. It measured `20.6 mm`, almost the same as the `25 pt` coins (`20.5 mm`), and was classified as a `25 pt`. This caused the `0.25 EGP` variance.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py                    # processes every image in data/
python main.py path/to/photo.jpg  # or a single image
```

Annotated images are saved to `results/`.

**Photo requirements:**
* Shoot straight from above on a plain, contrasting background.
* Include a bank-card-sized card (`85.6 mm` long side) in the frame, not touching any coin.
* Use a blank card; do not upload photos showing real personal card details.

---

## Pipeline & Engineering Details

1. **Image Preprocessing:**
   * Resizes the input image to a maximum dimension of `1200 px` for consistent processing speed.
   * Converts to grayscale and applies a `7×7` Gaussian blur (sigma = 1.5) to smooth out surface engravings and specular reflections.
2. **Reference Scale Calibration (`find_card`):**
   * Runs Canny edge detection (`40, 120`) followed by `3×3` morphological dilation to close small edge gaps.
   * Filters external contours to locate the `85.6 mm` reference card (`aspect ratio 1.45–1.75`, `fill > 0.85`) and computes the pixel-to-millimeter ratio (`mm_per_px = 85.6 / max(width, height)`).
3. **Outer-Rim Circle Detection (`cv2.HoughCircles`):**
   * Detects circular coin edges using `HOUGH_GRADIENT` (`dp=1.2`, `param1=100`, `param2=36`).
   * Sets `minRadius = int(10.2 / mm_per_px)` and `maxRadius = int(14.0 / mm_per_px)` so bi-metallic `1 EGP` coins lock onto their outer silver rim rather than their inner brass core.
   * Excludes any circles detected inside the reference card's bounding box via `cv2.pointPolygonTest`.
4. **Denomination Binning:**
   * Computes each coin's physical diameter (`2 * r * mm_per_px`) and assigns it to the nearest reference diameter (`1 EGP: 24.0 mm`, `50 pt: 21.7 mm`, `25 pt: 20.3 mm`, `tolerance: 1.2 mm`).

---

## Limitations & Future Work

* **Small test set:** The reference diameters and Hough parameters were tuned on one photo, so the accuracy above is not a general estimate. Testing on more photos with different coin counts, lighting and arrangements is needed.
* **Similar sizes:** `50 pt` and `25 pt` coins differ by only about 1.4 mm, so reflections or a slightly tilted camera can cause misclassification.
* **Perspective:** The scale assumes the camera looks straight down; tilt distorts the measured diameters.
* **Touching coins:** Coins that overlap or touch may be missed or merged.
* **Planned improvement:** Add a colour/texture check (brass vs. silver) to separate similar-sized denominations.

---

## Folder Structure

```text
Coin_Counter/
├── data/
│   └── Scatered_Coins.jpeg        # Overhead input image with reference card
├── results/
│   └── Scatered_Coins_out.jpg     # Annotated output with bounding boxes & totals
├── main.py                        # Detection, scale calibration, and classification script
├── requirements.txt               # Project dependencies (opencv-python, numpy)
└── README.md                      # Project documentation
```
