# Landmark & Campus Panorama Stitcher

A classical computer vision pipeline built with Python, OpenCV, and NumPy that stitches **3 or more overlapping photos** into one wide panorama. The photos can be given in any order: the program finds which photos overlap and works out the left-to-right order itself.

---

## Pipeline

1. **Features:** SIFT (default) or ORB (`--detector orb`) keypoints and descriptors on each photo, which is first shrunk to at most `1200 px` wide.
2. **Matching:** Brute-force k-NN matching (`k=2`) for every pair of photos, filtered with **Lowe's ratio test** (`0.75`).
3. **RANSAC homography:** `cv2.findHomography(..., cv2.RANSAC, 4.0)` for each pair. A pair counts as overlapping only if it has at least `25` inliers and at least `30%` of its good matches are inliers.
4. **Match graph and automatic ordering:** Overlapping pairs form a graph. The photo with the most total inliers becomes the reference (it sits in the middle, so distortion is spread evenly). Homographies to the reference are chained along the strongest links (a maximum spanning tree). The final order comes from where each photo's centre lands on the canvas. Photos with no link to the others are reported and left out.
5. **Warping:** All photos are warped onto one canvas with `cv2.warpPerspective`, which uses **inverse warping**: each canvas pixel looks up its source pixel, so no holes appear.
6. **Gain compensation:** One brightness gain per photo is solved so overlapping regions match in exposure (Brown & Lowe), which removes visible exposure steps between photos.
7. **Feather blending:** Photos are averaged with weights equal to the distance to each photo's own border (`cv2.distanceTransform`), so seams fade out smoothly.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py                      # every photo in data/
python main.py data/a.jpg data/b.jpg data/c.jpg
python main.py --detector orb       # faster, usually fewer matches
```

The console prints the match counts for every pair, the detected order, and the exposure gains. `results/` gets:

* `panorama.jpg`: the final result (gain compensation + feather blending)
* `panorama_no_blending.jpg`: the same stitch without them, to show what blending fixes
* `matches.jpg`: the inlier matches of the strongest pair

**How to take the photos**
* Stand still and rotate on the spot; do not walk sideways between shots.
* Overlap each photo with the next by about **40%**.
* Lock exposure and focus if your phone allows it, and keep the camera level.
* Avoid moving people and cars in the overlap area, and do not photograph faces or number plates for a public repo.
* Use 3 to 6 photos for the first try.

---

## Visual Results

| Input photos | Panorama |
| :---: | :---: |
| <img src="data/YOUR_PHOTO_1.jpg" width="150"/> <img src="data/YOUR_PHOTO_2.jpg" width="150"/> <img src="data/YOUR_PHOTO_3.jpg" width="150"/> | <img src="results/panorama.jpg" width="450"/> |

| Without blending | With gain compensation + feathering |
| :---: | :---: |
| <img src="results/panorama_no_blending.jpg" width="380"/> | <img src="results/panorama.jpg" width="380"/> |

### Evaluation

| Photo set | Photos | Photos stitched | Order found correctly | Visible seams / ghosting |
| :--- | :---: | :---: | :---: | :--- |
| _e.g. Campus building_ | _N_ | _N_ | _yes / no_ | _describe_ |

Before using real photos, the code was tested on four computer-generated photos of a synthetic scene (about 36% overlap, small random tilts, different exposures, file names shuffled). The order was recovered correctly with both SIFT and ORB, an extra unrelated photo was left out and reported, and a set with no overlap failed with a clear message.

---

## Limitations & Future Work

* **Planar homography:** The camera must rotate about its own centre (or the scene must be far away). For a very wide panorama the edges stretch; a **cylindrical or spherical projection** would fix this.
* **Moving objects:** People and cars in the overlap area cause ghosting, because the blend averages them.
* **Repeated or plain textures:** Windows, tiles, sky and blank walls give too few reliable matches.
* **Parallax:** Close objects shift between photos when the camera moves, so the stitch cannot align both near and far objects.
* **Planned improvements:** Multi-band (Laplacian pyramid) blending, seam finding, and a cylindrical projection.

---

## Folder Structure

```text
Panorama_Stitcher/
├── data/            # your overlapping photos
├── results/         # panorama.jpg, panorama_no_blending.jpg, matches.jpg
├── main.py
├── requirements.txt
└── README.md
```
