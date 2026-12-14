# Egyptian Currency Coin Counter & Sorter

A classical computer vision pipeline built with OpenCV and NumPy that detects scattered Egyptian coins (`1 EGP`, `50 pt`, and `25 pt`) from a single overhead photo, calibrates physical scale using an in-frame standard ID/loyalty card (`85.6 mm`), classifies each coin by diameter, and computes the total currency value.

---

## Visual Results

| Original Input (`data/Scatered_Coins.jpeg`) | Annotated Output (`results/Scatered_Coins_out.jpg`) |
| :---: | :---: |
| <img src="data/Scatered_Coins.jpeg" width="380" alt="Input coins with reference card"/> | <img src="results/Scatered_Coins_out.jpg" width="380" alt="Detected coins and total value"/> |

### Evaluation Summary (Sample Test Case)
* **Ground Truth:** 14 coins (`6 × 1 EGP`, `5 × 50 pt`, `3 × 25 pt`) = **9.25 EGP**
* **Detected Output:** **14 coins** (`100%` detection recall, `0` false positives) = **9.00 EGP** (`97.3%` value accuracy)
* **Error Analysis:** One brass `50 pt` coin had specular highlight along its outer rim and measured `20.6 mm` (just `0.1 mm` above the `25 pt` coins at `20.5 mm`), causing a `0.25 EGP` classification variance.

---

## How the Pipeline Works

1. **Preprocessing & Scale Calibration (`find_card`):**
   * Resizes the input image to a max dimension of `1200 px`, converts to grayscale, and applies Gaussian blur (`7×7`, $\sigma = 1.5$).
   * Runs Canny edge detection (`40, 120`) with morphological dilation to locate the largest contour matching a standard card aspect ratio (`1.45`–`1.75`, fill $> 85\%$).
   * Computes the pixel-to-millimeter conversion factor (`mm_per_px = 85.6 / max(width, height)`).
2. **Coin Detection (`cv2.HoughCircles`):**
   * Detects circular coin boundaries using `HOUGH_GRADIENT` (`dp=1.2`, `param1=100`, `param2=36`).
   * Filters out any circles inside the reference card's bounding box using `cv2.pointPolygonTest`.
3. **Parameter Tuning & Calibration Improvements:**
   * **Outer-Rim Locking:** Increased `minRadius` to `10.2 / mm_per_px` and `param2` to `36` so bi-metallic `1 EGP` coins lock onto their outer silver rim rather than their inner brass core.
   * **Empirical Diameter Calibration:** Adjusted reference diameters (`1 EGP: 24.0 mm`, `50 pt: 21.7 mm`, `25 pt: 20.3 mm`, `tolerance: 1.2 mm`) to account for slight camera perspective foreshortening across the plane.

---

## Project Structure

```text
Coin_Counter/
├── data/
│   └── Scatered_Coins.jpeg        # Raw overhead input image with reference card
├── results/
│   └── Scatered_Coins_out.jpg     # Annotated output with bounding boxes & totals
├── main.py                        # Detection, scale calibration, and classification script
├── requirements.txt               # Python dependencies (opencv-python, numpy)
└── README.md                      # Project documentation