# Lane Detector

A classical, explainable lane-marking detector for dashcam video (Cairo Ring Road style), built with plain OpenCV and no neural network. Every stage can be shown on screen, and the output includes a lane-departure warning.

## Pipeline

| Step | OpenCV call | What it does |
|---|---|---|
| 1 | `cvtColor`, `GaussianBlur` (+ optional `CLAHE`) | Grayscale and blur to suppress noise |
| 2 | `Canny` | Edges. Thresholds follow the road brightness (`--canny auto`), so day and night need no re-tuning |
| 3 | `fillPoly` + `bitwise_and` | Keep only a trapezoid in front of the car (the ROI) |
| 4 | `HoughLinesP` | Straight segments from the edges |
| 5 | slope test | `dy/dx < 0` is the left line, `> 0` the right line. Too flat (horizon, shadows) or vertical (cars, poles) is rejected |
| 6 | grouping + `polyfit` | Segments that meet the bottom row at the same x form one line. The group closest to the car is the car's lane boundary. A weighted fit gives one line per side |
| 7 | EMA + hold + jump gate | Temporal smoothing: new = 0.25 new + 0.75 old. A line that disappears (dash gap, glare) is held for 12 frames. A sudden jump is ignored unless it persists for 8 frames (a real lane change) |
| 8 | offset | Distance of the car from the lane centre in metres. A warning shows above 0.8 m. If one line is out of view the last lane width is reused |

`results/*_steps.jpg` shows steps 1-8 on one frame.

## How to run

```
pip install -r requirements.txt
python main.py                      # every video/photo in data/
python main.py data/clip.mp4 --preview     # saves the ROI on frame 1, to tune --roi-top
python main.py data/clip.mp4 --roi-top 0.60 --hood 0.12 --lane-width 3.5
python main.py data/night.mp4 --clahe       # helps in the dark
```

Outputs in `results/`: `<clip>_lanes.mp4` (annotated), `<clip>_log.csv` (one row per frame: status of each line, x positions, offset, warning), `<clip>_steps.jpg`, `summary.csv`.

Useful options: `--roi-top`, `--roi-top-width`, `--hood` (ignore the car bonnet), `--cam-offset` (camera not centred on the car), `--warn` (metres), `--canny 50,150`, `--max-frames`.

## Filming your own clip

Landscape, phone fixed on the dashboard or windscreen, steady, 10-30 s per clip. Passenger-seat recording only. Avoid close-ups of other drivers or number plates, because the repo is public. Try one daylight and one evening or night clip, then compare the two in `summary.csv`.

## Results

### Synthetic road clips (known ground truth)

`make_test_clips.py` draws a road with real ground-plane perspective: a curve, dashed left line, solid right line, a car ahead, tree shadows, and three conditions (day, dusk, night with headlight cone, sensor noise and oncoming glare). The car drifts inside the lane and once toward the right line, so the true position of both lines is known on every frame. `evaluate.py` compares the output with it.

| Clip | Frames | Line x error (mean, px of 960) | Offset error (mean / max) | Warning frames true / found / false |
|---|---|---|---|---|
| Day | 250 | 14.6 left, 10.0 right | 0.05 m / 0.29 m | 36 / 29 / 3 |
| Dusk | 250 | 14.0 left, 10.1 right | 0.05 m / 0.30 m | 36 / 29 / 3 |
| Night | 250 | 14.5 left, 10.1 right | 0.05 m / 0.29 m | 36 / 29 / 3 |

Speed is about 130-230 frames per second on a CPU.

These numbers describe synthetic footage, so they show the logic works. The same clips in three brightness levels give almost identical results because the Canny thresholds adapt to the brightness. Real night footage (wet asphalt, reflections, headlights) is harder, and is reported in the next section.

### Real footage

*Add after running on your own clips:* clip, length, conditions, share of frames with both lines, and a few annotated frames.

| Clip | Conditions | Frames | Both lines | Lost | Warning frames |
|---|---|---|---|---|---|
| | | | | | |

![Pipeline steps](results/day_steps.jpg)
![Lane departure warning](results/night_frame190.jpg)

## Limitations

- Straight-line model. Sharp bends are fitted with a straight line over the ROI, so the far part of the line deviates.
- The ROI is a fixed trapezoid. A different camera angle needs `--roi-top` (use `--preview`).
- Faded paint, worn lines, wet roads with reflections, and heavy shadows across the lane cause lost frames. The line is then held for 12 frames and shown in grey.
- The metre scale assumes a lane width of 3.5 m (`--lane-width`). The offset is an estimate and is not calibrated.
- Dashed lines on the far side can be rejected when the segments are too flat or too short.
- The left or right line can leave the image while drifting. The offset then uses the last lane width.
- No road-edge or kerb detection when there is no paint.
