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

| Input photo | Detected corners | Final scan |
| :---: | :---: | :---: |
| <img src="data/YOUR_PHOTO.jpg" width="250"/> | <img src="results/YOUR_PHOTO_1_detected.jpg" width="250"/> | <img src="results/YOUR_PHOTO_3_scan.jpg" width="250"/> |

### Evaluation

| Photo set | Photos | Corners found automatically | Needed `--manual` |
| :--- | :---: | :---: | :---: |
| Documents (varied angles and lighting) | _N_ | _N_ | _N_ |

* **Failure cases:** _describe the photos where detection failed and why (low contrast with the background, a corner outside the frame, and so on)._

---

## Limitations & Future Work

* **Contrast with the background:** A white page on a white table has no clear edge, so detection fails.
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
