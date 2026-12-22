"""Project 4 - Egyptian Coin Counter & Sorter.

Coins are photographed on a white A4 sheet. The sheet is the calibrated
reference object: its 4 corners give a homography to a top-down view with a
known scale (px per mm), so every coin's radius converts to millimetres.

Pipeline: find A4 sheet -> homography (4 px/mm) -> Gaussian blur -> HoughCircles
-> diameter in mm (radial edge scan) -> denomination -> total value.
Stretch: the coins are only 2 mm apart, so the denomination comes from a colour
check (centre vs ring saturation: silver / bimetal / brass) and the measured
size is kept as a cross-check.

Usage: python count_coins.py --input data/ --output results/ [--truth truth.csv]
truth.csv (optional): image,egp1,pt50,pt25,total   (counts from the real coins)
"""
import argparse, csv, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import a4_homography, draw_quad, ensure_dir, list_images, read_image, save_json, side_by_side

PX_PER_MM = 4.0
HOUGH_PARAM1 = 120   # Canny high threshold inside HoughCircles
HOUGH_PARAM2 = 30    # accumulator votes needed for a circle (lower = more circles, also false ones)


def radial_radius(lab, paper, x, y, r, n_rays=72, thr=10.0):
    """Measure the coin's real edge: walk outwards from the centre along 72 rays and stop where the
    colour becomes paper (Lab distance < thr for 3 px in a row). Works for bimetallic coins whose
    silver ring is close to the paper colour (a colour mask would only keep the gold centre)."""
    h, w = lab.shape[:2]
    # local paper colour: a ring just outside the coin (the sheet is shaded unevenly)
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    ring = (d2 > (1.45 * r) ** 2) & (d2 < (1.9 * r) ** 2)
    if ring.sum() > 50:
        paper = np.median(lab[ring], axis=0)
    radii = []
    for t in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        dx, dy = np.cos(t), np.sin(t)
        run = 0
        for rr in np.arange(0.5 * r, 1.6 * r, 0.5):
            px, py = int(round(x + dx * rr)), int(round(y + dy * rr))
            if not (0 <= px < w and 0 <= py < h):
                break
            if np.linalg.norm(lab[py, px] - paper) < thr:
                run += 1
                if run == 3:
                    radii.append(rr - 1.0)
                    break
            else:
                run = 0
    if len(radii) < n_rays // 3:
        return r
    return float(np.median(radii))


def detect_coins(sheet, cfg):
    gray = cv2.GaussianBlur(cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    dmin = min(d["diameter_mm"] for d in cfg["denominations"]) - 3
    dmax = max(d["diameter_mm"] for d in cfg["denominations"]) + 3
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=dmin * PX_PER_MM * 0.9,
                               param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
                               minRadius=int(dmin / 2 * PX_PER_MM), maxRadius=int(dmax / 2 * PX_PER_MM))
    coins = []
    if circles is None:
        return coins
    hsv = cv2.cvtColor(sheet, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(cv2.GaussianBlur(sheet, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = np.median(lab.reshape(-1, 3), axis=0)
    h, w = gray.shape; yy, xx = np.ogrid[:h, :w]
    by_look = {d["look"]: d for d in cfg["denominations"]}
    for x, y, r in circles[0]:
        r = radial_radius(lab, paper, x, y, r)
        d_mm = 2 * r / PX_PER_MM
        dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        s_centre = float(hsv[..., 1][dist < 0.45 * r].mean())
        s_ring = float(hsv[..., 1][(dist > 0.72 * r) & (dist < 0.9 * r)].mean())
        # colour pattern -> denomination (sizes are only 2 mm apart, colour is the reliable cue)
        if s_centre < cfg["silver_max_saturation"]:
            look = "silver"                                   # all silver -> 25 pt
        elif s_ring / s_centre < cfg["bimetal_max_ring_ratio"]:
            look = "bimetal"                                  # grey ring, gold centre -> 1 EGP
        else:
            look = "brass"                                    # gold all over -> 50 pt
        den = by_look[look]
        size_ok = abs(den["diameter_mm"] - d_mm) <= cfg["size_check_mm"]
        size_only = min(cfg["denominations"], key=lambda d: abs(d["diameter_mm"] - d_mm))["name"]
        coins.append({"x": float(x), "y": float(y), "r_px": float(r), "diameter_mm": round(d_mm, 2),
                      "label": den["name"], "value": den["value"], "look": look,
                      "sat_centre": round(s_centre, 1), "sat_ring": round(s_ring, 1),
                      "size_check_ok": bool(size_ok), "label_by_size_only": size_only})
    return coins


def draw(sheet, coins):
    out = sheet.copy()
    for c in coins:
        col = (0, 200, 0) if c["size_check_ok"] else (0, 140, 255)
        cv2.circle(out, (int(c["x"]), int(c["y"])), int(c["r_px"]), col, 3, cv2.LINE_AA)
        cv2.putText(out, f'{c["label"]} {c["diameter_mm"]:.1f}mm', (int(c["x"] - c["r_px"]), int(c["y"] - c["r_px"] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    total = sum(c["value"] for c in coins)
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(out, f"{len(coins)} coins  total = {total:.2f} EGP", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    ap.add_argument("--config", default=str(Path(__file__).with_name("coins.json")))
    ap.add_argument("--truth", default=None)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    truth = {}
    if a.truth and Path(a.truth).exists():
        truth = {r["image"]: r for r in csv.DictReader(open(a.truth))}
    out = ensure_dir(a.output)
    rows = []
    for p in list_images(a.input):
        img = read_image(p, 2400)
        res = a4_homography(img, PX_PER_MM)
        if res is None:
            rows.append({"image": p.name, "sheet_found": False}); print(f"{p.name}: A4 sheet not found"); continue
        sheet, _, quad, _, _ = res
        coins = detect_coins(sheet, cfg)
        total = round(sum(c["value"] for c in coins), 2)
        row = {"image": p.name, "sheet_found": True, "coins": len(coins), "total_egp": total,
               "by_type": {d["name"]: sum(c["label"] == d["name"] for c in coins) for d in cfg["denominations"]},
               "size_check_failed": sum(not c["size_check_ok"] for c in coins), "detail": coins}
        if p.name in truth:
            t = truth[p.name]
            row["true_total"] = float(t["total"]); row["correct"] = abs(float(t["total"]) - total) < 1e-6
            if "egp1" in t:                                    # per-coin check (counts per denomination)
                true_counts = {"1 EGP": int(t["egp1"]), "50 pt": int(t["pt50"]), "25 pt": int(t["pt25"])}
                row["true_counts"] = true_counts
                row["coins_right"] = sum(min(true_counts[k], row["by_type"].get(k, 0)) for k in true_counts)
                row["coins_true"] = sum(true_counts.values())
        rows.append(row)
        cv2.imwrite(str(out / f"{p.stem}_result.jpg"), side_by_side([draw_quad(img, quad), draw(sheet, coins)], 700,
                                                                    ["1 A4 reference found", "2 coins measured on the rectified sheet"]))
        print(f"{p.name}: {len(coins)} coins, {total:.2f} EGP {row['by_type']}")
    diam = {}
    size_only_right = n_coins = 0
    for r in rows:
        for c in r.get("detail", []):
            diam.setdefault(c["label"], []).append(c["diameter_mm"])
            n_coins += 1; size_only_right += c["label_by_size_only"] == c["label"]
    summary = {"images": len(rows), "sheets_found": sum(r.get("sheet_found", False) for r in rows),
               "coins_detected": sum(r.get("coins", 0) for r in rows),
               "size_only_agrees_with_colour": f"{size_only_right}/{n_coins}",
               "measured_diameter_mm": {k: {"n": len(v), "mean": round(float(np.mean(v)), 2), "std": round(float(np.std(v)), 2)} for k, v in diam.items()},
               "per_image": rows}
    graded = [r for r in rows if "correct" in r]
    if graded:
        summary["totals_correct"] = f"{sum(r['correct'] for r in graded)}/{len(graded)}"
    per_coin = [r for r in rows if "coins_right" in r]
    if per_coin:
        summary["coins_classified_correctly"] = f"{sum(r['coins_right'] for r in per_coin)}/{sum(r['coins_true'] for r in per_coin)}"
    save_json(summary, out / "summary.json")
    print("diameters:", summary["measured_diameter_mm"]); print("totals correct:", summary.get("totals_correct", "no truth file"))
    print("coins classified correctly:", summary.get("coins_classified_correctly", "-"), "| size-only would agree on:", summary["size_only_agrees_with_colour"])


if __name__ == "__main__":
    main()
