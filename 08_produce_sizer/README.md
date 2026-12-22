# 08 · Photogrammetric Fruit & Produce Sizer (Tier 2)

Measures real fruit size (length, width, area) from **one phone photo**, using a sheet of A4 paper as the
calibrated plane, and gives a simple colour grade.

![result](results/4_result.jpg)

## Result
**Mean length error 2.83% (2.5 mm, largest 5.4 mm)** over 12 measurements
(4 different fruits in 6 photos), compared with a ruler / two-book measurement of each fruit.

| Photo | Fruit | Length (mm) | Width (mm) | Ruler (mm) | Error (mm) |
|---|---|---|---|---|---|
| 1.jpg | mango | 176.4 | 132.4 | 175.0 | +1.4 |
| 1.jpg | orange | 97.0 | 97.0 | 100.0 | -3.0 |
| 2.jpg | mango | 174.8 | 139.4 | 175.0 | -0.2 |
| 2.jpg | lemon | 41.9 | 41.5 | 40.0 | +1.9 |
| 3.jpg | orange | 97.0 | 94.0 | 100.0 | -3.0 |
| 3.jpg | lemon | 42.1 | 40.7 | 40.0 | +2.1 |
| 4.jpg | orange | 100.0 | 97.0 | 100.0 | +0.0 |
| 4.jpg | banana | 175.2 | 61.6 | 170.0 | +5.2 |
| 5.jpg | mango | 173.6 | 136.6 | 175.0 | -1.4 |
| 5.jpg | banana | 175.4 | 61.9 | 170.0 | +5.4 |
| 6.jpg | banana | 173.8 | 60.5 | 170.0 | +3.8 |
| 6.jpg | lemon | 43.1 | 39.6 | 40.0 | +3.1 |

**Consistency:** the same fruit measured in different photos stays within a few mm:

| Fruit | Length range across photos (mm) | Photos |
|---|---|---|
| mango | 173.6–176.4 | 3 |
| orange | 97.0–100.0 | 3 |
| lemon | 41.9–43.1 | 3 |
| banana | 173.8–175.4 | 3 |

## Pipeline
1. **Calibrated plane:** the A4 sheet (210 × 297 mm) is found with edges and a 4-corner contour (Hough-line fallback).
2. **Homography:** the photo is mapped onto the sheet's plane at **5 px per mm**, giving a top-down view in which
   lengths are real millimetres. Pixels are back-projected onto the known plane.
3. **Segmentation:** a score = saturation + darkness (fruit is coloured and/or darker than white paper).
   Otsu threshold, morphology, then **GrabCut** refines the outline. The sheet's edge is ignored.
4. **Measurement:** for each fruit, the minimum-area rectangle gives length × width, plus area and equivalent diameter.
5. **Colour grade (stretch goal):** the mean hue gives green / orange-yellow / red.

## Problems found (and what they taught)
* **The first ruler readings were wrong, not the program.** Mango 10 cm and orange 7 cm contradicted the photos
  themselves: the orange is clearly more than twice as wide as the 4 cm lemon. Re-measuring with two books gave
  17.5 cm and 10 cm, which agree with the program within 3 mm.
* **Curved fruit.** The banana's length is the straight tip-to-tip distance (the long side of the minimum-area rectangle),
  not the length along its curve. Measured that way it is 170 mm by ruler and 174–175 mm by the program.
* **Height is not measured.** One top-down photo cannot see how tall a fruit is. Round fruit bulging above the paper
  makes its outline look slightly larger or smaller than its true footprint, which is the main source of the ±3 mm error.

## Segmentation comparison ([`compare_segmentation.py`](compare_segmentation.py))
Same photos, same A4 homography, same measurement; **only the way fruit is separated from paper changes**.
Scored against the 12 ruler measurements ([table](results/segmentation_comparison.json)).

| Segmentation | Photos with exactly 2 fruits | Mean length error | Worst error |
|---|---|---|---|
| fixed threshold 40 | 6/6 | 32.7 mm (52.01%) | 109.2 mm |
| fixed threshold 60 | 3/6 | 16.6 mm (16.53%) | 84.6 mm |
| fixed threshold 90 | 6/6 | 3.2 mm (4.15%) | 6.4 mm |
| Otsu, saturation only | 6/6 | 2.5 mm (2.96%) | 4.6 mm |
| Otsu, saturation + darkness | 6/6 | 2.8 mm (3.38%) | 5.4 mm |
| Otsu + GrabCut (used) | 6/6 | 2.5 mm (2.83%) | 5.4 mm |

![segmentation](results/segmentation_comparison.jpg)

* **A fixed threshold is risky:** at 40 or 60 the grey shadow on the paper next to the banana is counted as fruit
  (the banana's box grows to 185 × 124 mm, picture above), and the right value depends on the light in each photo.
  Only 90 happened to work here.
* **Otsu chooses the threshold for every photo by itself**, so it works on all 6 without tuning.
* **GrabCut helps, but less than I expected:** from 3.38% to 2.83% mean error. Fruit on white paper is an easy case;
  GrabCut matters more on busy backgrounds.
* **Saturation alone does as well here** (2.96%, worst 4.6 mm), because all my fruits are strongly coloured. I kept
  saturation + darkness + GrabCut, because darkness is what separates **brown or pale** produce (potatoes, onions) from paper.

## How to run
```bash
pip install -r ../requirements.txt
python size_produce.py --input data --output results --truth truth.csv
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
A homography to a known plane turns a phone into a measuring tool, accurate to a few millimetres with no calibration
pattern. The most useful check was **consistency**: the same fruit gave the same size in every photo. That made it
obvious when the "ground truth" was the thing that was wrong.

## Built with
Hams Abbas · Python · OpenCV · NumPy · CSE381 Computer Vision, MSA University
