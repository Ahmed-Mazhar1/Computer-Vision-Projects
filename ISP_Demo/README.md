# Build-Your-Own ISP — Interactive Demo

**CSE381 / CSE5635 Computer Vision — Project 11 (Tier 2)**, MSA University

A small web app that shows how a camera turns raw sensor numbers into a photo. Pick a RAW image (a bundled sample, a `.dng` from your phone, or a 16-bit Bayer PNG), then move a slider through the image signal processor (ISP) stages and change each stage's settings live:

**RAW mosaic → black level → demosaic → white balance → (colour matrix, DNG only) → gamma**

It packages the Lab 9 mini-ISP (RGGB, black level 64, white level 16383, bilinear demosaic, gray-world white balance, gamma 1/2.2) behind a Streamlit interface. It adds more methods for each stage and measures every option against ground truth.

![Pipeline stages](results/stages_coffee.png)

## Features
- **Stage slider:** see the image after each stage, with a short explanation and an RGB histogram.
- **Demosaic:** nearest, bilinear (Lab 9), Malvar-He-Cutler, OpenCV bilinear, OpenCV edge-aware.
- **White balance:** as shot (camera / true gains), gray-world (Lab 9), white-patch, manual R/B sliders, none.
- **Gamma:** Lab 9 power curve (adjustable) or the real sRGB curve. Exposure slider in EV.
- **Zoom:** enlarge any crop of any stage to see the Bayer pattern and demosaic artefacts. Optional colour-coded mosaic view.
- **Phone RAW (.dng):** reads the black/white levels, Bayer pattern, as-shot white balance and colour matrix from the file.
- **Ground truth:** on the bundled samples the original photo is known, so the app shows the PSNR of your settings.
- **Stretch goal:** upload the phone's own JPEG of the same scene to compare your ISP with the phone's ISP.
- Download the final image as PNG.

## How to run
```bash
git clone https://github.com/Ahmed-Mazhar1/computer-vision-projects.git
cd computer-vision-projects/ISP_Demo
pip install -r requirements.txt
streamlit run app.py          # opens the app in your browser
```
Other scripts:
```bash
python make_samples.py                # re-create the 4 bundled simulated RAW samples
python make_samples.py my_photo.jpg   # turn your own photo into a simulated RAW sample
python evaluate.py                    # score every option, write results/
```

### Shooting RAW on an iPhone 11 Pro
The built-in Camera app cannot save RAW on this model (Apple ProRAW starts with the iPhone 12 Pro). The free **Adobe Lightroom** app can:
1. Open Lightroom → camera icon → set the file format to **DNG**.
2. Use the 1x or 2x lens. The 0.5x ultra-wide cannot save RAW.
3. For the comparison, take the same shot with the normal Camera app.
4. Send the `.dng` file to your computer and upload it in the app.

Apple ProRAW files are already demosaiced, so the app rejects them with a message. Phone RAW files usually look dark: the app sets a starting exposure automatically, and you can change it with the slider. Portrait photos are rotated using the orientation stored in the file.

## Simulated RAW samples
Lab 9 made its RAW by mosaicking a JPEG directly. That skips two things a real sensor does, so the later stages had little to undo: gray-world barely changed the image, and gamma over-brightened it. `make_samples.py` "un-processes" the photo first:

`sRGB photo → undo gamma (linear light) → undo white balance (green cast, gains R 2.0 / B 1.5) → RGGB mosaic → 14-bit with black level 64 → shot + read noise`

The four bundled photos come from scikit-image (`astronaut`, `coffee`, `chelsea`, `rocket`). The original photo is kept as ground truth (`samples/*_gt.png`).

`samples/real/` also holds one **real RAW photo** taken with an iPhone 11 Pro (`APC_0003.dng`) and the iPhone's own JPEG of the same scene (`APC_0003_phone.jpg`). It has no ground truth, so it is judged by eye.

## Results
`python evaluate.py` scores each option on the 4 samples with PSNR (dB, higher = closer to the ground truth) and SSIM. All numbers are averages; the full table is in `results/summary.csv`.

### Demosaic
True white balance and sRGB curve, so only the demosaic changes. "Linear" = PSNR before gamma.

| Method | Clean PSNR | Clean linear PSNR | Noisy PSNR | Noisy SSIM | Time (ms) |
|---|---|---|---|---|---|
| Nearest (2x2 blocks) | 27.14 | 28.23 | 26.55 | 0.747 | ~8 |
| **Bilinear (Lab 9)** | 30.53 | 31.91 | 29.73 | **0.832** | ~11 |
| Malvar-He-Cutler | 30.25 | **34.15** | 28.91 | 0.799 | ~10 |
| OpenCV bilinear | 30.53 | 31.91 | 29.73 | 0.832 | ~8 |
| OpenCV edge-aware | **30.60** | 31.91 | **29.76** | 0.830 | ~8 |

- **Bilinear beats nearest by about 3.4 dB.** Nearest leaves blocky colour edges.
- **Our bilinear matches OpenCV's exactly** (same PSNR to two decimals), which confirms the Lab 9 implementation.
- **Malvar is the most accurate in linear light** (+2.2 dB clean), but loses that lead after gamma, and is worse on noisy RAW. Its sharpening overshoots at strong edges (clipped to black, then strongly brightened by gamma) and amplifies sensor noise. A real ISP runs noise reduction before or with demosaicing for this reason.

![Demosaic close-up](results/demosaic_zoom.png)

### White balance
Bilinear demosaic, noisy RAW. The true gains are R 2.00 / B 1.50.

| Method | PSNR | SSIM | Comment |
|---|---|---|---|
| None | 20.31 | 0.821 | Strong green cast |
| Gray-world (Lab 9) | 20.88 | 0.803 | Fails on scenes that are not gray on average: coffee (mostly red/brown) got R 0.73 / B 3.02 and turned blue |
| White-patch | 26.12 | 0.827 | Better when the scene has something white; fails on rocket (B 2.63) |
| As shot (true gains) | **29.73** | **0.832** | Upper bound: what a camera that records its gains can do |

The gray-world assumption is the weak point of the Lab 9 pipeline. On average it only beats doing nothing by 0.6 dB.

![White balance comparison](results/white_balance_compare.png)

### Real phone RAW (iPhone 11 Pro, Lightroom DNG)
I took this photo myself with my iPhone 11 Pro (Lightroom camera, DNG format), plus the same scene with the normal Camera app. Both are in `samples/real/`, and the app lists the DNG first under **Bundled sample**, with the phone's JPEG shown below it for comparison.

A real 12 MP DNG (4032×3024, RGGB, 12-bit: black level 528, white level 4095) goes through the same pipeline in about 1.3 s. The app reads the Bayer pattern, black/white levels, as-shot white balance (R 2.30 / B 2.17), colour matrix and orientation from the file, and sets the exposure automatically (+1.7 EV).

![Real DNG compared with the iPhone JPEG](results/real_dng_compare.jpg)

- **Lab 9 settings** (gray-world, no colour matrix, gamma 2.2): gray-world picked R 3.20 / B 1.77, far from the camera's R 2.30 / B 2.17, so the image turns warm and the blue notebook looks pale.
- **Best settings** (as-shot white balance, colour matrix, sRGB curve): colours close to the iPhone's own photo.
- **The iPhone's JPEG** still looks punchier and cleaner. It adds tone mapping, local contrast, sharpening, noise reduction and multi-frame merging, none of which this ISP does. (It was a separate shot, so the framing differs slightly.)

To re-create this figure: `python evaluate.py --dng samples/real/APC_0003.dng --phone samples/real/APC_0003_phone.jpg` (or use your own photo).

### Gamma
| Curve | PSNR | SSIM |
|---|---|---|
| Power 1/2.2 (Lab 9) | 29.03 | 0.815 |
| **sRGB curve** | **29.73** | **0.832** |

The real sRGB curve has a straight section near black. A pure 2.2 power curve lifts the darkest tones too much.

## Changes from Lab 9
| Lab 9 | Here | Why |
|---|---|---|
| Mosaic the JPEG directly | Undo gamma and white balance first, add noise | Realistic RAW, so every stage has real work to do |
| Channel masks from `R > 0` | Masks from pixel positions | Real samples that are exactly 0 were treated as missing |
| Bilinear re-blurs measured pixels | Measured pixels kept exactly | Lossless at known samples |
| Gray-world only | + white-patch, manual, as-shot | Gray-world fails on colourful scenes (see results) |
| Gamma 1/2.2 only | + sRGB curve, exposure | Closer to what cameras actually output |

Lab 9's OpenCV call (`COLOR_BayerRG2BGR` on RGGB data) was correct: it is the same OpenCV code as `COLOR_BayerBG2RGB`, which we confirmed is the right one for RGGB by measuring the error for all four codes.

## Project structure
```
ISP_Demo/
├── app.py            # Streamlit web app
├── isp.py            # the ISP: black level, 5 demosaic methods, white balance, colour matrix, gamma, RAW loaders
├── make_samples.py   # simulated RAW from normal photos (with ground truth)
├── evaluate.py       # PSNR/SSIM for every option -> results/
├── samples/          # 4 simulated RAW images (*_bayer.png + .json) and ground truth (*_gt.png)
│   └── real/         # real iPhone 11 Pro RAW (APC_0003.dng) + the phone's JPEG of the same scene
├── results/          # evaluation.txt, summary.csv, figures
├── requirements.txt
└── README.md
```

## Limitations
- The measured results use simulated RAW. Real sensors also have lens shading, hot pixels, colour crosstalk and different noise, so real DNGs look worse than the samples.
- No noise reduction, sharpening or tone mapping. A phone does all of these, plus multi-frame merging (Smart HDR, Deep Fusion), so the phone's JPEG will look cleaner.
- Only one real RAW photo (iPhone 11 Pro) was tested, and there is no ground truth for it, so it is judged by eye against the phone's JPEG.
- The phone-JPEG comparison is side by side only, with no alignment, because the two shots are never exactly the same.
- HEIC photos cannot be uploaded. Use JPEG (iPhone: Settings → Camera → Formats → Most Compatible).
