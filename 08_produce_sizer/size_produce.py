"""Project 8 - Photogrammetric Fruit & Produce Sizer.

The produce lies on a white A4 sheet (the calibrated plane). The sheet's four
corners give a homography from the photo to a top-down metric view, so pixel
measurements become millimetres (back-projection onto the known plane).

Pipeline: find A4 -> homography (5 px/mm) -> segment produce (Otsu on the
saturation/darkness difference from the white sheet, then GrabCut refinement)
-> per object: length, width (min-area rectangle), area, equivalent diameter
-> stretch: colour grade from mean hue (green / yellow-orange / red).

Usage: python size_produce.py --input data/ --output results/ [--truth truth.csv]
truth.csv (optional): image,object,length_mm   (ruler measurement, object 1 = largest)
"""
import argparse, csv, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import a4_homography, draw_quad, ensure_dir, list_images, read_image, save_json, side_by_side

PX_PER_MM = 5.0
BORDER_MM = 8   # ignore the sheet edge (shadows, background showing at the border)


def segment(sheet, method="otsu+grabcut", fixed=60):
    """method: "otsu+grabcut" (used), "otsu" (no GrabCut), "otsu-saturation" (colour only, no GrabCut),
    "fixed" (score > fixed, no GrabCut) - the last three exist for the segmentation comparison."""
    hsv = cv2.cvtColor(sheet, cv2.COLOR_BGR2HSV)
    # produce = coloured and/or darker than white paper
    if method == "otsu-saturation":
        score = hsv[..., 1].copy()
    else:
        score = cv2.addWeighted(hsv[..., 1], 0.6, 255 - hsv[..., 2], 0.4, 0)
    score = cv2.GaussianBlur(score, (7, 7), 0)
    if method == "fixed":
        _, mask = cv2.threshold(score, fixed, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = int(BORDER_MM * PX_PER_MM)
    mask[:b] = mask[-b:] = 0; mask[:, :b] = mask[:, -b:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # GrabCut refinement seeded by the Otsu mask
    if method == "otsu+grabcut" and mask.any():
        gc = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
        gc[cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_FGD
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(sheet, gc, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            pass
    return mask


def grade(mean_hue, mean_sat):
    if mean_sat < 50:
        return "pale/brown"
    if mean_hue < 12 or mean_hue > 165:
        return "red (ripe)"
    if mean_hue < 35:
        return "orange/yellow"
    return "green (unripe)"


def measure(sheet, mask, min_area_mm2=150):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hsv = cv2.cvtColor(sheet, cv2.COLOR_BGR2HSV)
    objs = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area_mm2 = cv2.contourArea(c) / PX_PER_MM ** 2
        if area_mm2 < min_area_mm2:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        m = np.zeros(mask.shape, np.uint8); cv2.drawContours(m, [c], -1, 255, -1)
        hue, sat = cv2.mean(hsv[..., 0], m)[0], cv2.mean(hsv[..., 1], m)[0]
        objs.append({"length_mm": round(max(w, h) / PX_PER_MM, 1), "width_mm": round(min(w, h) / PX_PER_MM, 1),
                     "area_cm2": round(area_mm2 / 100, 2), "equiv_diameter_mm": round(2 * np.sqrt(area_mm2 / np.pi), 1),
                     "mean_hue": round(hue, 1), "grade": grade(hue, sat), "contour": c, "rect": ((cx, cy), (w, h), ang)})
    return objs


def draw(sheet, objs):
    out = sheet.copy()
    for i, o in enumerate(objs, 1):
        cv2.drawContours(out, [o["contour"]], -1, (0, 200, 0), 3)
        box = cv2.boxPoints(o["rect"]).astype(np.int32)
        cv2.polylines(out, [box], True, (255, 0, 0), 2)
        (cx, cy) = o["rect"][0]
        cv2.putText(out, f'#{i} {o["length_mm"]:.0f}x{o["width_mm"]:.0f} mm', (int(cx) - 80, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f'#{i} {o["length_mm"]:.0f}x{o["width_mm"]:.0f} mm', (int(cx) - 80, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    ap.add_argument("--truth", default=None)
    a = ap.parse_args()
    truth = {}
    if a.truth and Path(a.truth).exists():
        truth = {(r["image"], int(r["object"])): float(r["length_mm"]) for r in csv.DictReader(open(a.truth))}
    out = ensure_dir(a.output)
    rows, errors = [], []
    for p in list_images(a.input):
        img = read_image(p, 2400)
        res = a4_homography(img, PX_PER_MM)
        if res is None:
            rows.append({"image": p.name, "sheet_found": False}); print(f"{p.name}: A4 sheet not found"); continue
        sheet, _, quad, _, _ = res
        objs = measure(sheet, segment(sheet))
        clean = [{k: v for k, v in o.items() if k not in ("contour", "rect")} for o in objs]
        for i, o in enumerate(clean, 1):
            if (p.name, i) in truth:
                t = truth[(p.name, i)]
                o["ruler_length_mm"] = t; o["error_mm"] = round(o["length_mm"] - t, 1)
                errors.append(abs(o["error_mm"]) / t * 100)
        rows.append({"image": p.name, "sheet_found": True, "objects": clean})
        cv2.imwrite(str(out / f"{p.stem}_result.jpg"), side_by_side([draw_quad(img, quad), draw(sheet, objs)], 700,
                                                                    ["1 A4 reference plane", "2 measured on the metric top-down view"]))
        print(p.name, [(o["length_mm"], o["width_mm"], o["grade"]) for o in clean])
    summary = {"images": len(rows), "objects_measured": sum(len(r.get("objects", [])) for r in rows), "per_image": rows}
    if errors:
        summary["mean_abs_length_error_pct"] = round(float(np.mean(errors)), 2)
    save_json(summary, out / "summary.json")
    print("mean length error vs ruler (%):", summary.get("mean_abs_length_error_pct", "no truth file"))


if __name__ == "__main__":
    main()
