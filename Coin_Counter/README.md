# Egyptian Coin Counter

Counts coins in an overhead photo and classifies them by diameter.

## Pipeline
Grayscale and Gaussian blur, then Canny and contours to find a reference card (85.6 mm long side),
then HoughCircles, then diameter in mm and nearest denomination.

## Run
    pip install opencv-python numpy
    python main.py            # processes every photo in data/

## Photo rules
Shoot straight from above on a plain, contrasting background. Coins must not touch the card.
Do not photograph a real card with personal details; use a blank one.

## Results
Add your before/after images and a table of predicted vs. real totals.

## Limitations
Denominations of similar size can be confused, and a tilted camera distorts the measured diameters.
