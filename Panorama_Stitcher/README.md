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

Four phone photos of a wooden door with painted ship wheels (`data/pic 1.jpeg` to `data/pic 4.jpeg`), taken from left to right:

| `pic 1` | `pic 2` | `pic 3` | `pic 4` |
| :---: | :---: | :---: | :---: |
| <img src="data/pic%201.jpeg" width="170"/> | <img src="data/pic%202.jpeg" width="170"/> | <img src="data/pic%203.jpeg" width="170"/> | <img src="data/pic%204.jpeg" width="170"/> |

**Panorama** (`results/panorama.jpg`, about 3100 x 1900 px):

<img src="results/panorama.jpg" width="750"/>

**Inlier matches of the strongest pair** (`results/matches.jpg`, `pic 2` and `pic 3`):

<img src="results/matches.jpg" width="750"/>

| Without blending | With gain compensation + feathering |
| :---: | :---: |
| <img src="results/panorama_no_blending.jpg" width="380"/> | <img src="results/panorama.jpg" width="380"/> |

The difference is small here, because the four photos have similar exposure: the gains were `0.95`, `0.98`, `1.04` and `1.03`, and only about 1% of the pixels differ visibly between the two versions. Blending matters most when the exposure changes between photos.

### Evaluation

| Photo set | Photos | Photos stitched | Order found correctly | Visible seams / ghosting |
| :--- | :---: | :---: | :---: | :--- |
| Door with painted ship wheels (phone, portrait) | 4 | 4 | yes | The wheels and blue strips line up across the joins. The brown door on the left is stretched, and there are black areas at the top and bottom edges. |

The match graph the program built (a pair is linked only with at least `25` RANSAC inliers and at least `30%` inliers among the good matches):

| Pair | Good matches | RANSAC inliers | Linked |
| :--- | :---: | :---: | :---: |
| `pic 1` - `pic 2` | 256 | 103 | yes |
| `pic 2` - `pic 3` | 596 | 402 | yes |
| `pic 3` - `pic 4` | 533 | 356 | yes |
| `pic 2` - `pic 4` | 190 | 37 | no |
| `pic 1` - `pic 3` | 41 | 8 | no |
| `pic 1` - `pic 4` | 34 | 5 | no |

Only neighbouring photos are linked, as they should be. `pic 3` was chosen as the reference because it has the most inliers in total. The join between `pic 1` and `pic 2` is the weakest (103 inliers against 350 to 400 for the others) because those two photos overlap the least.

These photos were named from left to right, so this set does not test the automatic ordering. When the same photos were given in the order they came off the phone (which was not left to right), the program still found the correct order. It was also tested on four computer-generated photos of a synthetic scene (about 36% overlap, small random tilts, different exposures, file names shuffled): the order was recovered correctly with both SIFT and ORB, an extra unrelated photo was left out and reported, and a set with no overlap failed with a clear message.

---

## Limitations & Future Work

* **Two different surfaces:** Each photo gets one homography, which is only exact for a flat scene. The painted panels are flat, but the brown door in `pic 1` is open at a different angle, so it is stretched in the panorama.
* **Planar homography:** The camera must rotate about its own centre (or the scene must be far away). For a very wide panorama the edges stretch; a **cylindrical or spherical projection** would fix this.
* **Repeated patterns:** The identical wheels and the rows of identical yellow dots can produce false matches. Here the wood grain gave enough unique detail to avoid that, but a set with only repeated patterns could be stitched wrongly.
* **Black borders:** The result is cut to the bounding box of the warped photos, so black wedges remain where the photos do not reach (top and bottom edges). Cropping to the largest inner rectangle would remove them.
* **Moving objects:** People and cars in the overlap area cause ghosting, because the blend averages them.
* **Plain textures:** Sky, blank walls and similar areas give too few reliable matches.
* **Parallax:** Close objects shift between photos when the camera moves, so the stitch cannot align both near and far objects.
* **Planned improvements:** Multi-band (Laplacian pyramid) blending, seam finding, automatic cropping, and a cylindrical projection.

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
