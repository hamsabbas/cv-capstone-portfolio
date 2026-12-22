# 04 · Egyptian Coin Counter & Sorter (Tier 1)

Counts Egyptian coins photographed on a sheet of A4 paper, identifies each one (1 EGP, 50 pt, 25 pt)
and adds up the total value.

![result](results/p1_result.jpg)

## Result
**6/6 photo totals correct and 24/24 coins classified correctly**,
checked against the coins actually placed in each photo (`truth.csv`).
Using **size alone** would have classified only **14/24** coins correctly. The colour check
(the catalog's stretch goal) is what makes it reliable.

| Coin | Official / ruler (mm) | Measured from photo, mean ± sd (mm) | Look |
|---|---|---|---|
| 1 EGP | 25 | 26.36 ± 0.76 (n=9) | silver ring, gold centre |
| 50 pt | 23 | 24.47 ± 0.5 (n=12) | brass all over |
| 25 pt | 21 | 21.81 ± 0.39 (n=3) | silver all over |

## Pipeline
1. **Calibrated reference:** the white A4 sheet is found (edges, then a 4-corner contour), and a homography maps it to a
   top-down view at a known scale of **4 px per mm** (the A4 sheet is 210 × 297 mm).
2. **Detection:** Gaussian blur, then **HoughCircles** (radius limits from the coin sizes).
3. **Size:** from each centre, 72 rays walk outwards until the colour matches the local paper. The median radius
   gives the diameter in mm. (A simple colour mask failed here: the 1 EGP's silver ring is almost paper-coloured,
   so only the 16 mm gold centre was measured.)
4. **Denomination (stretch goal):** HSV saturation of the coin's **centre vs its ring**:
   a low centre means silver, so **25 pt**. A ring much greyer than the centre (ratio < 0.7) means bimetal, so **1 EGP**.
   Otherwise it is brass, so **50 pt**. The measured size is kept as a cross-check.
5. **Total:** the sum of the values, drawn on the image.

## Problems found on real photos (and fixes)
* **Bimetallic coin measured as its centre (16 mm).** Fixed by measuring the edge along rays against the *local* paper colour.
* **Sizes about 1.4 mm too large on every coin.** The coins are 1.9–2.5 mm thick (25 pt: 1.89 mm, 50 pt: 2.3 mm,
  1 EGP: 2.5 mm, from the Numista / uCoin catalogues). The camera sees the coin's raised top and its edge shadow,
  not just its footprint on the paper plane. With only 2 mm between denominations, size alone was right for just
  14/24 coins. Colour classification raised this to 24/24.

## Coin sizes
Official diameters: 1 EGP 25 mm (bimetallic, brass-plated centre in a nickel-plated ring), 50 pt 23 mm (brass-plated steel),
25 pt 21 mm (nickel-plated steel). Sources: numista.com, ucoin.net. A ruler gave 25 / 23 / 21 mm on the first reading and
24 / 22 / 20 mm on a second one, so a ruler read by eye is about ±1 mm.

## Hough threshold comparison ([`compare_hough.py`](compare_hough.py))
Same 6 photos and the same classification; only HoughCircles' thresholds change: **param2** (accumulator votes a circle
needs) and **param1** (the Canny edge threshold inside HoughCircles). Scored against the 24 coins I placed
([table](results/hough_comparison.json)).

| param1 | param2 | Coins found | False circles | Classified right | Totals right |
|---|---|---|---|---|---|
| 120 | 10 | 24/24 | 46 | 24/24 | 0/6 |
| 120 | 15 | 24/24 | 3 | 24/24 | 3/6 |
| 120 | 20 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 25 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 30 (chosen) | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 40 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 50 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 60 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 70 | 24/24 | 0 | 24/24 | 6/6 |
| 120 | 80 | 23/24 | 0 | 23/24 | 5/6 |
| 120 | 90 | 23/24 | 0 | 23/24 | 5/6 |
| 120 | 100 | 19/24 | 0 | 19/24 | 2/6 |
| 120 | 120 | 10/24 | 0 | 10/24 | 0/6 |
| 60 | 30 | 24/24 | 0 | 24/24 | 6/6 |
| 200 | 30 | 13/24 | 0 | 13/24 | 0/6 |

* **param2 is a trade-off, with a wide safe range:** from **20 to 70** every coin is found, with no false circles and 6/6 totals.
  * **Too low** (10): **46 false circles**: the paper's texture and the coins' engraving get enough votes. Every total is wrong.
  * **Too high** (≥ 80): coins start to be missed (14 of 24 at 120), the coins with the weakest edges first.
* **param1 matters more than expected:** at 200 the edge detector keeps only very strong edges, and **11 coins disappear**
  even with the chosen param2. At 60 it still works.
* The chosen values (120 / 30) are well inside the safe range, so a darker photo or a worn coin still has margin.

## How to run
```bash
pip install -r ../requirements.txt
python count_coins.py --input data --output results --truth truth.csv
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.
Coin sizes and the colour thresholds are set in `coins.json`.

## What I learned
Geometry alone was not enough. A calibrated plane gives true millimetres, but 3-D coins on that plane do not fit the
model exactly, and a 2 mm gap between coins is smaller than the error. Combining a second, independent cue (colour)
with the geometry was far more robust than tuning thresholds.

## Built with
Hams Abbas · Python · OpenCV · NumPy · CSE381 Computer Vision, MSA University
