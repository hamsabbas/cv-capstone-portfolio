# 05 · Automated Bubble-Sheet Exam Grader (Tier 1)

Grades multiple-choice answer sheets from **phone photos**: finds the sheet, straightens it, reads every bubble,
compares with the answer key, and reports per-student scores plus an item analysis. Ambiguous sheets are
**flagged for manual review** instead of being silently mis-graded.

![graded sheet](results/sheet4_graded.jpg)

## Result
**Bubble reading accuracy: 120/120 (100.0%)** on 6 photographed sheets (20 questions each),
checked against what was actually filled on paper (`truth.csv`). The 1 double mark (sheet 4, Q8) and the
1 blank (sheet 6, Q4) were both detected and flagged.

## Pipeline
1. **Corner markers:** adaptive threshold, then contours, then solid dark blobs near the 4 image corners.
2. **Homography:** the 4 marker points are mapped to their known positions on the A4 template
   (`sheet_layout.py`), and the sheet is warped to a straight 6 px/mm image.
3. **Bubbles:** Otsu threshold, then the fill ratio inside each bubble.
   An answer counts as filled at ≥ 45% and empty at ≤ 25%. Anything in between is marked *faint*.
4. **Decision:** exactly one filled bubble gives the answer. Two or more give `*` (DOUBLE), none gives `-` (BLANK),
   and in-between gives `?` (CHECK). Flagged questions are listed for manual review.
5. **Scoring and item analysis:** score per sheet, plus facility (% of students correct) per question.

## Problems found on real photos (and fixes)
* **The printer cut off the bottom markers.** The bottom squares printed as thin bars (printer margin),
  so square detection failed on all 6 photos. Fix: each marker is located by the **middle of its top edge**,
  which prints correctly even when the bottom is cut, and both squares and bars are accepted.
  Result: 0/6, then 6/6 sheets read.
* **One "error" was in my notes, not the grader.** Sheet 2, Q20 was read as B while my notes said A.
  Zooming in showed B filled (fill ratio 0.97 against 0.07 for A), so the note was corrected.
* **Privacy.** The sheets had real names and IDs written on them. `redact.py` uses the same homography to blur the
  Name/ID line before the photos were added to this public repo.

## Threshold comparison ([`compare_thresholds.py`](compare_thresholds.py))
Each sheet is read once, then the answers are decided again with a single "filled" threshold from 0.05 to 0.95, and
each threshold is scored against the 120 answers I wrote down ([full table](results/threshold_comparison.json)).

![thresholds](results/threshold_comparison.png)

| Threshold | Answers right | False "double" | False "blank" | Wrong letter |
|---|---|---|---|---|
| 0.10 | **29/120** | 90 | 0 | 1 |
| 0.15 | **117/120** | 3 | 0 | 0 |
| 0.20 | **120/120** | 0 | 0 | 0 |
| 0.45 (chosen) | **120/120** | 0 | 0 | 0 |
| 0.85 | **120/120** | 0 | 0 | 0 |
| 0.90 | **116/120** | 0 | 4 | 0 |
| 0.95 | **102/120** | 0 | 18 | 0 |

* **Every threshold from 0.20 to 0.85 reads all 120 answers correctly.**
  The reason is the gap between the two groups of bubbles: empty bubbles never go above a fill ratio of
  **0.182**, and filled ones never drop below **0.876** (right-hand chart).
* **Too low** (≤ 0.15): the printed ring and scanner noise of empty bubbles count as marks, so questions become false "doubles".
* **Too high** (≥ 0.90): bubbles that are filled but not perfectly black are missed and become false "blanks".
* The chosen value, **0.45**, sits near the middle of the safe range, so a lighter pen or a darker photo still has
  room on both sides. The grader also keeps an "unsure" band (0.25–0.45) that flags faint marks for review instead of guessing.

## How to run
```bash
pip install -r ../requirements.txt
python make_sheet.py                 # printable sheet.pdf (print at 100%)
python grade.py --input data --output results --truth truth.csv
```
Edit `answer_key.txt` to set the correct answers.

## Item analysis (facility %, 6 sheets)
Q1: 33 · Q2: 0 · Q3: 33 · Q4: 17 · Q5: 0 · Q6: 17 · Q7: 17 · Q8: 0 · Q9: 50 · Q10: 33 · Q11: 17 · Q12: 17 · Q13: 17 · Q14: 0 · Q15: 17 · Q16: 33 · Q17: 83 · Q18: 67 · Q19: 17 · Q20: 0

(The answer key is an example and the answers were filled in freely, so the scores themselves are not meaningful.
The project measures whether the sheets are **read** correctly.)

## What I learned
Real paper breaks assumptions that synthetic tests never do. Here the printer silently cut off the markers my
detector depended on. Anchoring on a feature that survives that (the top edge) was a small change that made
the whole system work.

## Built with
Hams Abbas · Python · OpenCV · NumPy · CSE381 Computer Vision, MSA University
