"""Project 8 - segmentation comparison: which way of separating fruit from paper measures length best?

Same photos, same A4 homography and same measurement; only the segmentation changes:
  fixed threshold (score > 40 / 60 / 90) | Otsu on saturation only | Otsu on saturation+darkness | Otsu + GrabCut (used)
Scored against truth.csv (12 ruler / two-book lengths): mean |error| in mm and %, worst error, and how many photos
gave exactly the 2 fruits that are in them (fruits merged or split, or shadows counted as fruit, break this).

Usage: python compare_segmentation.py --input data --truth truth.csv --output results
"""
import argparse, csv, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.cvutils import a4_homography, ensure_dir, list_images, read_image, save_json, side_by_side  # noqa: E402
import size_produce as sp  # noqa: E402

METHODS = [("fixed threshold 40", "fixed", 40), ("fixed threshold 60", "fixed", 60), ("fixed threshold 90", "fixed", 90),
           ("Otsu, saturation only", "otsu-saturation", None), ("Otsu, saturation + darkness", "otsu", None),
           ("Otsu + GrabCut (used)", "otsu+grabcut", None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--truth", default="truth.csv")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    truth = {}
    for r in csv.DictReader(open(a.truth)):
        truth.setdefault(r["image"], {})[int(r["object"])] = float(r["length_mm"])
    sheets = {}
    for p in list_images(a.input):
        res = a4_homography(read_image(p, 2400), sp.PX_PER_MM)
        if res is not None:
            sheets[p.name] = res[0]
    rows, masks = [], {}
    for label, method, fixed in METHODS:
        errs, errs_pct, right_count = [], [], 0
        for name, sheet in sheets.items():
            mask = sp.segment(sheet, method, fixed if fixed else 60)
            objs = sp.measure(sheet, mask)
            masks.setdefault(name, []).append((label, sp.draw(sheet, objs)))
            right_count += len(objs) == 2
            for i, t in truth.get(name, {}).items():
                if i <= len(objs):
                    e = objs[i - 1]["length_mm"] - t
                    errs.append(abs(e)); errs_pct.append(abs(e) / t * 100)
                else:
                    errs.append(np.nan); errs_pct.append(np.nan)
        n_meas = sum(len(v) for v in truth.values())
        row = {"method": label, "photos_with_2_fruits": f"{right_count}/{len(sheets)}",
               "measured": int(np.sum(~np.isnan(errs))), "of": n_meas,
               "mean_abs_error_mm": round(float(np.nanmean(errs)), 1), "mean_abs_error_pct": round(float(np.nanmean(errs_pct)), 2),
               "max_abs_error_mm": round(float(np.nanmax(errs)), 1)}
        rows.append(row); print(row)
    save_json({"note": "same homography and measurement for all; only the segmentation changes", "rows": rows},
              out / "segmentation_comparison.json")
    name = "4.jpg" if "4.jpg" in masks else next(iter(masks))
    cv2.imwrite(str(out / "segmentation_comparison.jpg"),
                side_by_side([m for _, m in masks[name]], 360, [l for l, _ in masks[name]]))


if __name__ == "__main__":
    main()
