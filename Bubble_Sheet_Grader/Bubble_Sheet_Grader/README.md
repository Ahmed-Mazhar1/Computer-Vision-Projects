# Automated Bubble-Sheet Exam Grader

A classical computer vision pipeline built with Python, OpenCV, and NumPy that grades multiple-choice bubble sheets from a phone photo: it rectifies the sheet, reads every bubble, compares the answers with a key, and reports a score per student plus an item analysis (facility per question). Sheets with blank, double or unclear marks are flagged for manual review instead of being silently mis-graded.

---

## The Sheet

`make_template.py` generates the printable answer sheet (`template/bubble_sheet_template.png` and `.pdf`): A4, 20 questions, choices A-E, with a solid black square in each corner. The geometry lives in `layout.py` and is shared by the generator and the grader.

Print it at 100% scale. The sheet has no name field on purpose, so the data can be shared publicly.

---

## Pipeline

1. **Corner markers (`find_markers`):** Grayscale, blur, and adaptive threshold (block `101`), then keep every contour that is roughly square (aspect ratio under `1.4`, filled at least `75%` of its bounding rectangle) and take the candidate nearest to each image corner. Marker sizes must be consistent (largest area under `3×` the smallest).
2. **Homography (`rectify`):** `cv2.getPerspectiveTransform` maps the four marker centres to their known template positions and `cv2.warpPerspective` produces a flat `1654×2339` sheet.
3. **Bubble darkness (`bubble_fills`):** For every bubble, `darkness = 1 - (mean brightness inside the bubble / brightness of the paper just outside it)`. The inside is a disk of radius `19 px` (inside the printed outline) and the paper is a ring of radius `46-54 px` around it. Because each bubble is compared with its own surroundings, shadows, uneven lighting and pale pencil do not matter.
4. **Measured values:** On a real photographed sheet, empty bubbles measured `0.00-0.02`, light pencil `0.14-0.25` and dark marks `0.3-0.6`.
5. **Reading answers (`read_answers`):** The darkest bubble of a question counts as a mark if its darkness is `>= 0.08`. Another bubble counts as an extra mark only if it is at least `60%` as dark as the darkest one, so a light stray smudge next to a real answer is ignored. One mark gives the answer, several give `*` (double), a trace between `0.04` and `0.08` gives `?`, and anything lighter gives `-` (blank).
6. **Grading:** Answers are compared with `answer_key.txt`. Blank, double and unclear questions score zero and are marked REVIEW on the output image until a person resolves them (see **Manual Review**).
7. **Item analysis:** Facility = share of sheets that answered each question correctly, plus how often each option was chosen.

Bubble positions come from the template layout after rectification, rather than from detecting bubble contours.

---

## How to Run

```bash
pip install -r requirements.txt
python make_template.py                 # creates the sheet to print
# edit answer_key.txt: 20 letters A-E, e.g. ABCDEABCDEABCDEABCDE
python main.py                          # grades every photo in data/
python main.py data/sheet1.jpg          # one photo
python main.py --key my_key.txt         # another answer key
python main.py --review                 # resolve flagged questions by hand
```

Outputs in `results/`: `*_graded.jpg` (green = correct, red = wrong with the right answer in blue, orange = needs review, purple MANUAL = answer typed in by a person), `scores.csv` (with `needs_review` and `manual_answers` columns) and `item_analysis.csv`.

**Photo tips:** Photograph the sheet upright (its top at the top of the photo) on a darker surface, with all four black squares visible and no shadow across them.

---

## Manual Review

The grader never guesses. A question that is blank, has several marks, or has only a faint trace scores zero and is flagged REVIEW. A person can then give the real answer in two ways, and the score is recomputed.

**1. Interactive: `--review`**

```bash
python main.py --review
```

For every flagged question a picture of that row opens, with the measured darkness of each bubble under it. Press **A-E** to set the answer, **0** if the question really is blank, **s** to skip it, or **q** to stop. The answers are saved to `overrides.csv`, and the sheets are graded with them straight away.

On a machine without a display, or with `--terminal`, the pictures are saved to `results/review/` and you type the answers in the terminal instead.

**2. Edit the file: `overrides.csv`**

```text
sheet,question,answer
sheet1.jpg,6,D
sheet1.jpg,8,C
sheet2.jpg,1,-
```

`sheet` is the photo's file name, `question` is 1-20, and `answer` is A-E, or `-` to confirm the question is blank. Invalid lines are reported and skipped. The file is read on every run, so the corrections are kept when you grade again; `--overrides other.csv` uses a different file.

Corrected questions are marked purple MANUAL on the graded image, so it is always clear which answers were read from the marks and which were typed in.

---

## Visual Results

| Photo (Student C) | Graded output |
| :---: | :---: |
| <img src="data/Student%20C.jpeg" width="300"/> | <img src="results/Student%20C_graded.jpg" width="300"/> |

Green rings are correct answers, red rings are wrong answers with the correct answer in blue, and purple MANUAL marks answers that a person typed in during the manual review.

| Photo (Student A) | Graded output (with manual corrections) |
| :---: | :---: |
| <img src="data/Student%20A.jpeg" width="300"/> | <img src="results/Student%20A_graded.jpg" width="300"/> |

---

## Results

Ten filled sheets (`Student A` to `Student J`) were photographed with a phone and graded against `answer_key.txt` (`ABCDEABCDEABCDEABCDE`). The flagged questions were then resolved with `--review`.

| Sheet | Score | Flagged and fixed by hand | Notes |
| :--- | :---: | :---: | :--- |
| Student A | 13 / 20 | 3 (Q6, Q11, Q15) | Changed and crossed-out answers |
| Student B | 20 / 20 | 0 | Shadow across the right half |
| Student C | 18 / 20 | 0 | Q6 and Q7 wrong |
| Student D | 20 / 20 | 0 | Shadow across the right half |
| Student E | not graded | 20 of 20 flagged | **Photo is upside down** (see Limitations) |
| Student F | 20 / 20 | 0 | Shadow in the lower right |
| Student G | 20 / 20 | 0 | Filled with a blue ink pen |
| Student H | 20 / 20 | 0 | |
| Student I | 16 / 20 | 2 (Q8, Q13) | Crossed-out marks; 4 wrong answers |
| Student J | 19 / 20 | 1 (Q18) | Two bubbles filled in Q18 |

**Summary**

* **Sheets graded:** 9 of 10. The tenth photo (Student E) was taken upside down and could not be read.
* **Questions read straight from the marks:** 174 of the 180 questions on the 9 upright sheets (96.7%). The other 6 (3.3%) were flagged for review and resolved by hand: 3 were given an answer and 3 were confirmed as no answer.
* **Why questions were flagged:** Five of the six had two marks (a changed answer, a crossed-out bubble, or both bubbles filled). The sixth (Student A, Q15) had a pale filled bubble. No question was silently mis-graded.
* **Average score:** 18.4 / 20 (92.2%) over the 9 graded sheets.
* **Hardest question:** Q6, answered correctly on 7 of 9 sheets (facility 0.78). Every other question was answered correctly on 8 or 9 sheets.
* **Different pens and lighting:** Grey pencil, blue ink, and strong shadows across half of the sheet were all read correctly.
* **Item analysis note:** `results/item_analysis.csv` counts Student E's unreadable sheet as all wrong, so every facility there is at most 0.90. Remove that sheet from `data/` and rerun for clean figures.

The graded images were compared by eye with the photos. The thresholds (`MIN_MARK`, `FAINT`) were tuned on one real sheet (Student C), where the first version flagged 11 of 20 correct pencil answers for review, and the program was then run on all ten. It was also checked on three computer-generated sheets with different perspectives, a strong shadow, textured pencil marks, a blank, a double mark and a very faint trace: all 60 answers matched. Re-tune `MIN_MARK` and `FAINT` in `main.py` if your pen or pencil is much lighter.

---

## Limitations & Future Work

* **A flipped or rotated photo is not corrected.** The four corner squares are identical, so the program cannot tell which way up the sheet is. A photo that is upside down (rotated 180 degrees), rotated 90 degrees or mirrored is straightened as it is, every bubble is read at the wrong position, and the whole sheet comes out blank. Student E is an example: the photo below was taken upside down, so all 20 questions were flagged and the sheet scored 0. Retake such a photo with the sheet upright, the title at the top.

  | Student E photo (upside down) | Result |
  | :---: | :---: |
  | <img src="data/Student%20E.jpeg" width="250"/> | <img src="results/Student%20E_graded.jpg" width="250"/> |

* **Faint marks:** A trace lighter than `0.04` darkness is read as blank, and one between `0.04` and `0.08` is flagged `?` for review.
* **Double marks and erasures:** A question with two marks, or a badly erased mark that is still dark, is flagged (`*`) and has to be resolved with `--review`. The program does not decide which mark was meant.
* **Markers must be visible:** If a corner is covered or cut off, the sheet cannot be rectified.
* **Fixed layout:** The sheet has 20 questions and 5 choices; other layouts need a change in `layout.py`.
* **Planned improvements:** Add an asymmetric orientation mark to the sheet so a flipped or rotated photo can be detected and turned back automatically (or at least rejected with a clear message), and detect bubbles by contour to support other sheet layouts.

---

## Folder Structure

```text
Bubble_Sheet_Grader/
├── data/                  # photos of filled sheets
├── results/               # graded images, scores.csv, item_analysis.csv, review/ pictures
├── template/              # printable sheet (png and pdf)
├── layout.py              # sheet geometry shared by the generator and the grader
├── make_template.py
├── main.py
├── answer_key.txt
├── overrides.csv          # human corrections (created by --review)
├── requirements.txt
└── README.md
```
