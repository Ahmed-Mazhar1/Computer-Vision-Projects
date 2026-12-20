# Multi-Exposure HDR Fusion for Harsh Desert Lighting

**CSE381 / CSE5635 Computer Vision — Project 10 (Tier 2)**, MSA University

Outdoor Egyptian scenes often have blinding sun and deep shadow in the same frame. No single exposure can hold both: a short one blacks out the shadows, a long one blows out the sky. This tool takes 3–5 photos of the same scene at different exposures and merges them into one image with detail in both.

**Pipeline:** load the bracket → align (hand shake) → linearize (undo the camera's gamma) → weighted merge into a radiance map → tone map back to 8-bit. **Stretch goal:** ghost removal for things that move between shots.

![My photos: inputs and outputs](results/comparison.jpg)

## How it works
| Step | What it does |
|---|---|
| **Load** | Exposure time × ISO / 100 from EXIF, or from `exposures.txt`, or estimated from the images |
| **Align** | Median-threshold-bitmap alignment (Ward 2003, OpenCV `AlignMTB`) for small hand shake |
| **Linearize** | `srgb`: undo the standard sRGB curve. `debevec`: learn the camera's own response curve from the bracket (Debevec & Malik 1997) |
| **Weights** | `hat` (triangle peaking at mid-gray), `gaussian`, `uniform`, or `none`. Clipped (≥ 98%) and crushed (≤ 2%) values get zero weight |
| **Merge** | Radiance = Σ w · linear / exposure ÷ Σ w. Pixels clipped in every shot take the darkest shot; pixels black in every shot take the brightest |
| **Ghost removal** | Predict each shot from the best-exposed one (× exposure ratio). Where the prediction is far off, or a pixel should be blown out / black but isn't, something moved: that shot gets zero weight there |
| **Tone map** | `local` (Durand & Dorsey 2002: bilateral base/detail split; compresses the big brightness differences but keeps local texture) — the main result. `Reinhard` global curve and OpenCV's **Mertens** exposure fusion for comparison |

![Which exposure each pixel trusts](results/weights.jpg)

## How to run
```bash
git clone https://github.com/Ahmed-Mazhar1/computer-vision-projects.git
cd computer-vision-projects/HDR_Fusion
pip install -r requirements.txt

python main.py                 # merge my photos in data/ -> results/
python evaluate.py             # synthetic tests with ground truth -> results/evaluation/
python main.py my_folder       # your own bracket (3-5 photos in a folder) -> results/my_folder/
```
`results/` is empty until you run the scripts. In PyCharm you can also just press Run on `main.py`.
Options: `--linearize srgb|debevec|none`, `--weights hat|gaussian|uniform|none`, `--no-align` (tripod shots), `--deghost`, `--max-side 2000` (0 = full size).

Each run writes `radiance.hdr` (opens in GIMP / Photoshop), `hdr_local.jpg` (main result), `hdr_reinhard.jpg`, `mertens.jpg`, `comparison.jpg`, `weights.jpg`, `highlight_closeup.jpg`, `ghost_mask.jpg` (with `--deghost`) and `metrics.txt`.

### Shooting a bracket with a phone
- Pick a scene with both sun and deep shade: a doorway, an arch or a tree's shadow at midday.
- Keep the phone still: rest it on a wall or a table. Alignment only fixes small shifts.
- Take 3–5 shots with different exposure, about 2 EV apart (for example −2, 0, +2). In the Lightroom camera use **Pro** mode and change the shutter speed. The iPhone Camera app can only lock exposure and slide brightness, which also works.
- Send the original JPEGs, not screenshots, so the exposure time stays in the EXIF.

## Synthetic test scene
Real photos have no "true" answer, so `make_synthetic.py` builds a desert scene with a known radiance map: sun (~20,000), sky and sunlit sand (~25), a sandstone wall, a cast shadow, and a doorway in deep shadow (~0.05) with text inside. A simulated phone camera photographs it at −4, −2, 0, +2, +4 EV: sensor noise, then the sRGB curve, then an extra S-shaped contrast curve like a phone's, then 8-bit JPEG. A second version has a person walking across the sand between shots, for the ghost test. These scenes are not stored in the repository: `evaluate.py` creates them in `synthetic/` (ignored by git) in a few seconds, and the numbers below come from them.

## Results
`python evaluate.py`. Radiance error = RMS difference from the true radiance in **stops** (log2), after removing one global scale. 0.1 stops ≈ 7% error.

### 1. Linearization × weighting (5 exposures)
| Linearize | Weights | All | Deep shadow | Highlights |
|---|---|---|---|---|
| none | none | 1.287 | 0.997 | 0.619 |
| none | hat | 0.499 | 0.247 | 0.295 |
| sRGB | none | 0.570 | 0.952 | 0.277 |
| sRGB | uniform | 0.138 | 0.208 | 0.091 |
| **sRGB** | **hat** (default) | 0.139 | 0.175 | 0.076 |
| Debevec | uniform | 0.091 | 0.203 | 0.043 |
| **Debevec** | **hat** | **0.077** | **0.165** | **0.036** |

- **Linearizing matters most.** Skipping it triples to quadruples the error (0.50 → 0.14 stops).
- **Weighting matters next.** Averaging everything, clipped pixels included, gives 0.57 stops. Ignoring clipped and crushed pixels drops that to 0.14.
- **Debevec calibration beats the sRGB assumption** (0.077 vs 0.139), because the simulated phone adds an S-curve on top of sRGB. The learned curve matches the true one almost exactly (see `results/evaluation/camera_response.png` after running `evaluate.py`).

### 2. Number of exposures (sRGB + hat)
| Bracket | All | Deep shadow | Highlights |
|---|---|---|---|
| 2 shots (−2, +2 EV) | 0.314 | 0.691 | 0.427 |
| 3 shots (−4, 0, +4 EV) | 0.173 | 0.185 | 0.175 |
| 5 shots (−4 … +4 EV) | **0.139** | **0.175** | **0.076** |

Two shots cannot cover this scene: the doorway stays nearly black even at +2 EV. Three shots spread over 8 EV get most of the way.

### 3. Ghost removal (person walking between shots)
| | Error in the area the person crossed | Whole image |
|---|---|---|
| No ghost removal | 0.939 | 0.243 |
| **With ghost removal** | **0.186** | **0.148** |

No pixel of the still scene was flagged as motion (0.00% false alarms). `evaluate.py` also saves a close-up of the walking person with and without ghost removal (`results/evaluation/ghost_removal.jpg`).

### 4. Tone mapping
Regions are judged on the best single exposure (0 EV): *highlights* = clipped in it (7.4% of pixels), *shadows* = nearly black in it (12.5%). Detail = mean edge strength inside the region (higher = more visible texture).

| Output | Clipped % | Crushed % | Highlight detail | Shadow detail |
|---|---|---|---|---|
| Best single exposure (0 EV) | 7.45 | 11.14 | 5.23 | 13.56 |
| **HDR + local tone map** | 3.25 | **0.00** | **10.24** | **20.76** |
| HDR + Reinhard (global) | 0.79 | 11.15 | 5.65 | 10.01 |
| Mertens fusion (OpenCV) | 1.55 | 13.96 | 8.84 | 6.88 |

- **The local tone map recovers both ends:** no black pixels left, about 2.0× the highlight detail and 1.5× the shadow detail of the best single shot. The text in the doorway becomes readable.
- **A global curve (Reinhard) cannot:** compressing the sun enough leaves the doorway black.
- **Mertens fusion** looks natural and needs no exposure times, but keeps the doorway dark and shows every position of a moving person.
- The local tone map's 3.3% clipped pixels are the sun and the sky around it. It lets the brightest 3% clip on purpose, as a normal photo does, so the rest of the image isn't pushed to gray. It also lifts the mid-tones automatically (the median brightness goes to 60% of the output range), so a scene with a big bright area doesn't come out too dark.

## Real photos (iPhone 11 Pro, handheld)
I shot a sunlit window next to a dark curtain in my room: 3 handheld photos with the iPhone exposure slider, from dark (the window's frosted grid visible) to bright (curtain and desk visible). They are the photos in `data/`.

```bash
python main.py
```
The figure at the top of this page shows the three inputs and the outputs.

| Output | Clipped % | Crushed % | Highlight detail | Shadow detail |
|---|---|---|---|---|
| Best single exposure (middle shot) | 9.72 | 0.01 | 6.07 | 10.85 |
| **HDR + local tone map** | 9.79 | **0.00** | **17.16** | 10.75 |
| HDR + Reinhard (global) | 10.15 | 0.00 | 6.71 | 8.83 |
| Mertens fusion (OpenCV) | 10.68 | 0.00 | 2.70 | **17.99** |

- **The window comes back:** the HDR + local tone map shows the window's frosted grid, with 2.8× the highlight detail of the best single shot, while keeping the same shadow detail. Mertens fusion leaves the window plain white (2.70).
- **Mertens keeps more texture in the curtain:** it blends the bright shot's pixels directly, while the HDR tone map compresses the curtain's contrast to make room for the window.
- **Alignment was needed:** the three handheld shots were 2–7 px apart. Median-threshold-bitmap alignment fixed that.
- **The top of the window stays white:** it was blown out even in the darkest shot. A darker shot would be needed to recover it.

![Window close-up](results/highlight_closeup.jpg)

**What did not work on these photos:**
- **Exposure times:** the photos were sent through WhatsApp, which removes EXIF, so the exposures were estimated from the images (about 3.6 and 3.2 EV apart).
- **A 4th, brightest shot** was 57% blown out and about 50 px shifted and slightly rotated. It added nothing, so it was left out.
- **Ghost removal** is not used here: nothing moves, but the lens flare (white haze around the window) and the phone's own processing differ between shots, so the detector flags those areas as motion. It now re-measures the exposure ratio from the images, adapts its threshold, and turns itself off for a shot if it would flag more than 25%. On these photos that still left 12% flagged, mostly the flare.

## Project structure
```
HDR_Fusion/
├── hdr.py             # loading, alignment, linearization, weights, merge, ghost removal, tone mapping, metrics
├── main.py            # run the pipeline on one bracket folder
├── make_synthetic.py  # synthetic desert scenes with ground-truth radiance -> synthetic/ (not committed)
├── evaluate.py        # radiance error, exposures, ghosts, tone mapping -> results/evaluation/
├── data/              # my 3 handheld iPhone photos (dark, middle, bright)
├── results/           # empty until you run main.py / evaluate.py
├── .gitignore         # keeps synthetic/ out of git
├── requirements.txt
└── README.md
```

## Limitations
- The measured radiance errors come from a synthetic scene. Real phone JPEGs add local tone mapping (e.g. iPhone Smart HDR), which can differ between exposures and breaks the "one camera curve" assumption. The real bracket has no ground truth, so it is judged by the detail metrics and by eye.
- Lens flare (glare from shooting toward the sun) is baked into each photo differently. HDR cannot remove it, and it confuses ghost removal.
- Alignment handles shifts only, not rotation or parallax, so a tripod or a steady surface is still best.
- Ghost removal keeps the moving object from the reference shot only. If it is clipped or black in that shot, its detail is lost, and a faint halo can remain at the edge of the masked area.
- The sun itself is brighter than even the shortest exposure can record, so its true radiance is unknown.
