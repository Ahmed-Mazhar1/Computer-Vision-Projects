# Sports Court Line Detector & Top-Down Tactical View

A classical computer vision pipeline built with Python, OpenCV and NumPy. From one photo of a basketball court, a football pitch or a table tennis table it finds the line markings, matches them to a known court template, computes the homography, and warps the photo into a top-down tactical view. Clicked or typed points (a player, the ball) are projected onto the top-down diagram.

---

## Pipeline

| Step | What it does |
|---|---|
| 1. Line segmentation | White top-hat on the grayscale image keeps thin bright strips (the paint). Otsu picks the threshold, a small opening removes specks |
| 2. Hough lines | `HoughLinesP` finds straight segments in the line mask |
| 3. First corner guess | Segments are split into long lines (along the court) and short lines (across it) and grouped when they are collinear. The outermost two lines of each family are intersected to give the 4 court corners. `--corners` or `--manual` give them instead |
| 4. Template matching | The court template (boundary, centre line, centre circle, penalty areas) is projected with the homography. A pattern search then moves the 4 corners until the projected template lines lie on the detected line pixels (mean distance transform value, capped at 12 px) |
| 5. Top-down view | `warpPerspective` with the inverse homography at 25 px per metre |
| 6. Tactical diagram | The template is redrawn flat, and projected `--mark` points are drawn on it |

Templates: basketball (28 x 15 m), football (105 x 68 m) and table tennis (2.74 x 1.525 m). **You choose the court type** with `--court basketball | football | table_tennis`. If you leave it out, the program asks you in the terminal. There is no automatic court-type detection. An earlier version tried every template and kept the best fit, but on a faint football photo it picked a different court, because the fit score is too weak to tell court types apart. Choosing the type yourself avoids a plausible but wrong result. A table photographed from above at an angle uses exactly the same maths as a court, and is much easier to photograph.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py data/court.jpg --court basketball         # you choose the court type
python main.py data/court.jpg --court basketball --mark "640,430;300,520"   # project two points (pixels of the photo)
python main.py data/pitch.jpg --court football --manual --no-refine         # click the 4 corners: clockwise, first side = a LONG side
python main.py data/court.jpg --court basketball --corners "250,300;1010,300;1230,560;40,560"   # corners given as TL;TR;BR;BL
python main.py data/table.jpg --court table_tennis --lines dark --manual
python main.py                                           # no arguments: asks which court, then runs every photo in data/
```

Run photos of different court types separately, because one `--court` applies to all photos in a run.

Other options: `--keep-order`, `--lines dark` (dark paint on a light wood floor, default is bright paint), `--flip` (turn the corner assignment by 180 degrees), `--no-refine`, `--thr` (line threshold), `--max-width`.

Outputs in `results/`: `<photo>_overlay.jpg` (template drawn on the photo), `<photo>_topdown.jpg`, `<photo>_tactical.jpg`, `<photo>_steps.jpg` (all stages), `summary.csv`. The summary column `template_on_lines_pct` tells you how much of the template lies on detected line pixels. A low value (below about 80%) means a wrong court type (check you chose the right `--court`) or a bad fit. On a basketball photo, choosing football gives a much lower value.

---

## Taking good photos

No court nearby? A table tennis table from a chair or stairs works with `--court table_tennis`. Free CC-licensed court photos on Wikimedia Commons also work: credit the author and licence in the README.

From the stands or a raised spot, looking down at the whole court. All four outer lines should be visible. A far sideline that is faint or hidden is the main reason the automatic step fails. Players are fine, but avoid close-ups of faces because the repository is public.

---

## Results

### Synthetic photos with known corners

`make_test_photos.py` draws a football pitch, a basketball court and a table tennis table from the templates, warps each with a perspective camera, and adds players, stands, a shadow, noise and scuffed paint. The true corners are known, so `evaluate.py` can measure the error (mean distance of the 4 fitted corners from the true ones, in pixels of a 1280x720 photo). Automatic = the program finds the corners itself. Clicked = true corners moved by up to 12 px, to imitate hand clicks.

| Photo | Automatic corners | Corners clicked with error, no fit | Clicked + template fit |
|---|---|---|---|
| Football, high side view | 22.4 px (wrong first guess) | 10.2 px | 2.6 px |
| Football, rotated view | 1.3 px | 12.1 px | 1.7 px |
| Football, low view | 2.9 px | 8.4 px | 2.0 px |
| Basketball, high side view | 1.6 px | 7.9 px | 1.3 px |
| Basketball, rotated view | 2.6 px | 8.8 px | 3.7 px |
| Table tennis, from a chair | 1.7 px | 6.5 px | 3.5 px |

On five of six photos the automatic step finds the corners within 3 px. On the football high side view it fails: the far touchline is faint, so a penalty-area line is taken as the top line of the pitch, and the fit cannot recover from that start (22 px). The template fit pulls corners that were clicked 6-12 px off back to within 4 px on all six photos, so `--manual` is the reliable fallback.

![Pipeline stages](results/football_corner_steps.jpg)
![Top-down view](results/football_corner_topdown.jpg)
![Tactical diagram with two projected points](results/football_corner_tactical.jpg)

![Table tennis, fitted template](results/table_tennis_table_overlay.jpg)

### Real photos

*Add after running on your own court photos:* the photo, the `--court` used, `template_on_lines_pct`, the overlay and the top-down view.

| Photo | Court | Mode | Template on lines | Notes |
|---|---|---|---|---|
| | | | | |

---

## Limitations

- Corners must form a convex quadrilateral given clockwise (`--corners`/`--manual`); a twisted order is rejected with a message. The fit may move a corner at most 5% of the photo size from where you put it.

- The football template (touchlines, halfway line, centre circle, penalty and goal areas, penalty arcs) was only tried by hand on one small aerial photo, with manually given corners. There it sat on the penalty areas and centre circle roughly, but faint lines on mown grass gave the automatic step and the fit too little to work with, so use `--manual` and `--no-refine` for such photos. That is a visual check, not a measurement.

- Everything above is measured on synthetic photos. Real courts have faded paint, reflections, several overlapping line sets (for example basketball lines drawn on a sports-hall floor with other courts) and people standing on the lines.
- The automatic corners need all four outer lines. If one is missing, use `--manual` or `--corners`.
- The "long" and "short" lines are split by their angle in the photo (less than 40 degrees from horizontal is "long"). A camera looking along the court from a corner view can confuse them.
- The templates are simplified (no three-point line, no goals or substitution area). The 28 x 15 m basketball, 105 x 68 m football and table tennis sizes are fixed.
- Both templates look the same when turned by 180 degrees, so the two ends of the court cannot be told apart. Marks are therefore placed correctly relative to the court, but left and right may be swapped.
- Projected points are only correct for things touching the floor. A ball in the air lands on the wrong spot.
