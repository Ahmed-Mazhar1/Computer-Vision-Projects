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
python main.py data/clip.mp4 --preview     # saves the ROI on a frame at 2 s (--preview-at), to tune --roi-top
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
 
Two short real driving clips, one in daylight and one at night, both filmed from inside the car in portrait orientation. They were taken from public YouTube Shorts and are used here only to test the detector. The videos belong to their original uploaders, and these links are the reference for them:
 
- Day clip: <https://youtube.com/shorts/R5mbDKsz9l0>
- Night clip: <https://youtube.com/shorts/moAqGkf3fzU>
 
Settings used for the day clip: `--hood 0.375 --roi-top 0.52 --roi-top-width 0.5`, because the dashboard fills the bottom of the frame and the road only occupies a thin band (rows 532-639 of 1024). The numbers below come from `results/day_log.csv` and `results/Night_log.csv`.
 
| Clip | Conditions | Frame size | Frames | Both lines present (incl. held) | Both lines measured in the frame | Lost | Warning frames |
|---|---|---|---|---|---|---|---|
| Day | Sunny, bridge, dashboard visible | 576x1024 | 256 | 54.7% | 25.4% | 45.3% | 110 (43%) |
| Night | Dark highway, headlights | 720x1280 | 395 | 94.2% | 31.4% | 5.8% | 230 (58%) |
 
Per line: in the day clip the right line (the dashed centre line) is measured on 85% of frames, but the left line (a faint curb edge on the barrier) only on 25%. In the night clip the left line is measured on 91% of frames and the right on 35%.
 
**How to read these results honestly.** On real footage the detector works much worse than on the synthetic clips. The first column is high because a line that disappears is held for 12 frames, and the offset is then computed from one line and the last lane width. Only the "measured in the frame" column counts frames where both lines were actually found, and it is about one third. The warning frames are therefore **not reliable**: in both clips the car does not leave its lane for 43-58% of the time, so most of those warnings are false alarms caused by a one-line estimate. There is no ground truth for these clips, so the offset cannot be checked.
 
The causes, visible in the steps images:
 
- **Day:** the road is only about 100 px tall in the frame, the left line is a low-contrast curb and its slope is flatter than the limit (`min_slope` 0.4), so it is rejected. Many Hough segments come from the barrier, signs and cars.
- **Night:** the road dashes are short and far apart, the left kerb edge is nearly horizontal in the image, and the fitted line (blue) crosses the lane instead of following a marking.
 
The synthetic clips prove that the logic works when the lines are long and clear. These real clips show where it breaks: a low camera view, faint lines and nearly horizontal edges.
 
![Real day clip, pipeline steps](results/day_steps.jpg)
![Real night clip, pipeline steps](results/night_steps.jpg)
![ROI preview on the real day clip](results/day_roi_preview.jpg)
 
Annotated output videos for both clips are in `results/` (`day_lanes.mp4`, `Night_lanes.mp4`). The example frames below come from the synthetic clips, where the departure warning is correct:
 
![Synthetic night, departure warning](results/night_frame190.jpg)
 
## Limitations
 
- Straight-line model. Sharp bends are fitted with a straight line over the ROI, so the far part of the line deviates.
- The ROI is a fixed trapezoid. A different camera angle needs `--roi-top` (use `--preview`).
- Faded paint, worn lines, wet roads with reflections, and heavy shadows across the lane cause lost frames. The line is then held for 12 frames and shown in grey.
- The metre scale assumes a lane width of 3.5 m (`--lane-width`). The offset is an estimate and is not calibrated.
- Dashed lines on the far side can be rejected when the segments are too flat or too short.
- The left or right line can leave the image while drifting. The offset then uses the last lane width.
- No road-edge or kerb detection when there is no paint.
- Real footage: the departure warning is not validated. With only one visible line it uses the last lane width, which gives false warnings (see the real-footage results). A future fix is to warn only when both lines were measured in recent frames and to lower the flat-slope limit for faint edge lines.
- Portrait clips with a large dashboard area leave the detector only a thin band of road. Landscape footage with the phone high on the windscreen works much better.
 