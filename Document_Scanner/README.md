# Automatic Document & ID Scanner

A classical computer vision pipeline built with Python, OpenCV, and NumPy that turns a phone photo of a page or ID card, taken at an angle, into a flat and clean scan (the "CamScanner" problem).

---

## Pipeline

1. **Preprocessing:** Resize a copy to `800 px` height for stable detection, convert to grayscale, and apply a `5×5` Gaussian blur.
2. **Edge detection:** Canny (`50, 150`) followed by a morphological close to bridge small gaps in the page outline.
3. **Corner detection (`find_page_corners`):** Find contours, keep the largest ones covering at least `15%` of the image, and use `cv2.approxPolyDP` to find a convex 4-point polygon. The corners are ordered top-left, top-right, bottom-right, bottom-left and mapped back to the full-resolution image.
4. **Homography (`warp_page`):** `cv2.getPerspectiveTransform` and `cv2.warpPerspective` map the page quadrilateral to a flat rectangle. The `--paper` option forces the real aspect ratio (A4 or ID card), because a strongly tilted page cannot be measured exactly from its edge lengths.
5. **Scan look (`scan_look`):** Trim `1%` of the border, then apply Gaussian adaptive thresholding with a block size relative to the page size, which removes shadows and uneven lighting.
6. **Fallback:** If no page is found, `--manual` lets you click the four corners.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py                          # every image in data/
python main.py data/page1.jpg           # one image
python main.py --paper a4               # force A4 portrait proportions
python main.py --paper id               # ID / bank card (landscape)
python main.py --manual                 # click the 4 corners yourself
```

`--paper` choices: `auto` (default), `a4`, `a4-landscape`, `id`, `id-portrait`.

For each input, `results/` gets three images: `*_1_detected.jpg` (outline on the photo), `*_2_warped.jpg` (rectified colour page) and `*_3_scan.jpg` (final scan).

**Photo tips:** Put the page on a darker, plain surface with all four corners visible. Do not use real ID cards in a public repository; use a dummy card or a blank bank-card-sized card.

---

## Visual Results

**Success: strongly rotated page (Image 4)**

| Detected corners | Rectified page | Final scan |
| :---: | :---: | :---: |
| <img src="results/Image%204_1_detected.jpg" width="250"/> | <img src="results/Image%204_2_warped.jpg" width="250"/> | <img src="results/Image%204_3_scan.jpg" width="250"/> |

**Near success: tilted page with a shadow (Image 7)**

| Detected corners | Rectified page | Final scan |
| :---: | :---: | :---: |
| <img src="results/Image%207_1_detected.jpg" width="250"/> | <img src="results/Image%207_2_warped.jpg" width="250"/> | <img src="results/Image%207_3_scan.jpg" width="250"/> |

**Failure: wrong shape detected (Image 10)**

| Detected corners | Rectified page | Final scan |
| :---: | :---: | :---: |
| <img src="results/Image%2010_1_detected.jpg" width="250"/> | <img src="results/Image%2010_2_warped.jpg" width="250"/> | <img src="results/Image%2010_3_scan.jpg" width="250"/> |

### Evaluation

Automatic mode (no `--paper`, no `--manual`) was run on 10 phone photos of A4 pages on a wooden desk, taken at different angles and under indoor lighting with shadows.

| Result | Photos | Images |
| :--- | :---: | :--- |
| A 4-corner outline was returned | 10 / 10 | 1–10 |
| Whole page outlined correctly | 1 / 10 | 4 |
| Almost correct (a thin strip at the bottom is cut off) | 1 / 10 | 7 |
| Bottom part of the page cut off | 7 / 10 | 1, 2, 3, 5, 6, 8, 9 |
| Wrong shape (not the page) | 1 / 10 | 10 |

* **Bottom of the page cut off:** In most portrait photos, the bottom edge of the outline lands above the real bottom of the page, often along a shadow or a fold. A strong line inside the page can make a closed 4-point contour that is smaller than the page. The warp still works, but part of the page is lost.
* **Folded corner (Image 1):** The page's top-left corner is folded, so the outline follows the fold instead of the page corner.
* **Wrong shape (Image 10):** The page is strongly rotated and touches the calculator and other papers. The largest 4-point contour is a thin triangle-like shape across the page, so the scan is unusable. This photo needs `--manual`.
* **Lighting:** Shadows from the phone and the hand cross several pages (Images 3, 5, 7). The adaptive threshold removes most of them in the final scan, but they also add false edges during corner detection.

---

## Limitations & Future Work

* **Contrast with the background:** A white page on a white table has no clear edge, so detection fails.
* **Edges inside the page:** Strong lines inside the page (shadows, folds, printed table borders) can form a smaller 4-point contour that is picked instead of the page outline.
* **Curved or folded pages:** The homography assumes a flat page.
* **Aspect ratio:** Without `--paper`, a very tilted page comes out slightly stretched.
* **Planned improvements:** Automatic corner detection from Hough-line intersections, and batch conversion of a folder of photos into one searchable PDF.

---

## Folder Structure

```text
Document_Scanner/
├── data/            # input photos
├── results/         # detected outline, warped page, final scan
├── main.py
├── requirements.txt
└── README.md
```
