# 06 · Sports Court Line Detector & Top-Down Tactical View (Tier 1)

Takes a photo of a **basketball court** taken at an angle and warps it into a **top-down tactical view**, with the
official court template drawn on it.

![result](results/indoor_window_summary.jpg)

## Result (my photo from a window above an indoor court)
The homography is computed from the **key** (the painted lane) only. It is then checked with lines that were **not**
used to compute it: the court's arcs, projected from the template into the photo, must land on the yellow paint.

| Check (not used to compute the view) | On the paint |
|---|---|
| Free-throw circle (r 1.80 m) | **100.0%** |
| Restricted-area arc (r 1.25 m) | **100.0%** |
| 3-point arc (r 6.75 m) | **79.3%** (its left end is hidden behind the basket stanchion) |
| **Mean** | **93.1%** |

All 4 key sides were snapped to yellow line paint (535 px (yellow line), 3592 px (yellow line), 2261 px (yellow line), 1960 px (yellow line)).
Two key corners are **hidden** (behind the stanchion and the window frame); they are computed as the intersection of two
detected lines, which is why line fitting is better than looking for the corners themselves.

## Pipeline ([`key_view.py`](key_view.py))
1. **Colour segmentation:** yellow line paint (HSV), court paint vs key paint (saturation).
2. **Approximate key corners**, given once per camera position in [`data/key_corners.json`](data/key_corners.json),
   like a one-time calibration of a fixed camera.
3. **Line snapping:** for each key side, the yellow line pixels in a ±14 px band (or the paint-colour edge, from Canny on
   saturation, if there is no yellow line) → **robust line fit (Huber)** → the 4 corners = intersections of the 4 lines.
4. **Template matching + homography:** the corners are matched to the FIBA key, **4.90 m × 5.80 m** (baseline to free-throw
   line), and `getPerspectiveTransform` gives the image → court homography.
5. **Top-down view:** `warpPerspective` at 40 px per metre, with the court template drawn on it.

**Stretch goal (point projection):** `"points"` in the JSON projects any pixel onto the court in metres. I projected the
**hoop**: it lands at (-5.21, 9.02) m, far from its true floor position
(0, 1.575) m. That is correct behaviour, not a bug: a homography only maps points **on the floor plane**, and the hoop is
3.05 m above it. A player must be marked at their **feet**, not their head, for the same reason.

## Problems found (and what they taught)
* **Photos from floor level do not work** ([`data/floor_*.jpg`](data/)): standing on the court, the floor is seen almost
  edge-on and no complete court outline, or even a complete key, is visible. The brief's "from the stands" matters.
  I also took photos from the stands during a game, but the baseline was out of the picture, and they show other people,
  so they are not published here.
* **My first baseline was the window frame.** The grey key paint seems to end at the window frame, so I first used that
  edge as the baseline. The arc check caught it (mean fit 65.6%, restricted arc 33%). The real baseline is the yellow line
  just before the frame, and the corner behind the frame has to be computed as a line intersection.
* **Snapping to edges picked the frame and stanchion.** A generic edge detector also finds the window frame. Snapping to
  **yellow** paint first (the frame and stanchion are not yellow) fixed it.
* My approximate corners were already close (arc fit 92.5% before snapping, 93.1% after),
  so line snapping mostly guarantees the result does not depend on how carefully the corners were given.
* [`court.py`](court.py) is the fully automatic **whole-court** version (outer boundary lines → 4 corners, for photos from
  the stands that show the full court). It works on a synthetic court ([`../tests`](../tests)), but none of my photos shows
  a full court, so the key version is the one used here.

## Tested on public photos (both fail, and why)
To see how far the method generalises, I ran the fully automatic version ([`court.py`](court.py)) on two freely licensed
tennis-court photos from Wikimedia Commons (not stored here, only linked):

| Photo | Licence / author | Result | Why |
|---|---|---|---|
| [Royal Kings Park tennis court](https://commons.wikimedia.org/wiki/File:Royal_Kings_Park_tennis_court.jpg) | CC BY-SA 4.0, Orderinchaos | court not found | Taken standing on the court: the near court's corners are outside the picture and several courts overlap, the same problem as my own floor-level photos. |
| [Aerial view of tennis courts in Cologne](https://commons.wikimedia.org/wiki/File:Aerial_view_of_tennis_courts_in_Cologne,_Germany_(51226671348).jpg) | CC BY 2.0, dronepicr | court not found | A good viewpoint, but the clay-court lines are only about 2 px wide and just 10–20 grey levels brighter than the clay (I measured profiles across them), about the same as the clay's own texture and puddles; and with 8 separate courts there is no single "court outline" to find. |

**Lesson:** the method needs (1) a viewpoint from above that shows one court's whole outline and (2) lines with clear contrast.
My window photo has both, which is why the key-based version works there. Tuning thresholds until the Cologne photo
"works" would only fit the method to one image. Since these tests, `court.py` keeps only the **largest connected network**
of line pixels, so bright walls, clothing and lamps next to a court are ignored (synthetic test still passes).

## How to run
```bash
pip install -r ../requirements.txt
python key_view.py --input data --output results
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
A homography needs only 4 points on a plane, but the points do not have to be visible: lines are more robust than
corners, because a corner hidden behind an object is still the intersection of two visible lines. And the template's
other lines give a free, honest accuracy check.

## Built with
Hams Abbas · Python · OpenCV · NumPy · CSE381 Computer Vision, MSA University
