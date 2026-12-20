"""Project 1 - Automatic Document & ID Scanner.

Pipeline: Canny edges -> 4-corner contour (Hough-line intersection fallback)
-> homography -> warpPerspective -> adaptive threshold ("scanned" look).
Stretch: no clicks needed, and a whole folder becomes one multi-page PDF.

Usage: python scan.py --input data/ --output results/
"""
import argparse, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import order_points, draw_quad, ensure_dir, find_quad, list_images, read_image, save_json, side_by_side, warp_quad


def page_mask(img):
    """Bright paper vs darker table: Otsu on lightness, keep the largest blob, fill its holes."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    L = cv2.GaussianBlur(L, (7, 7), 0)
    _, th = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(5, min(img.shape[:2]) // 150) | 1
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(th)
    if n < 2:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = np.uint8(lab == big) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return filled


def quad_from_mask(mask):
    """Fit 4 straight sides to the page outline (convex hull, so binder holes do not matter)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.005, 0.1, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_points(ap.reshape(4, 2).astype(np.float32))
    return None


def iou(mask, quad):
    """How well the 4-corner page outline covers the bright page region (1.0 = perfect)."""
    q = np.zeros_like(mask)
    cv2.fillPoly(q, [quad.astype(np.int32)], 255)
    inter = np.count_nonzero(cv2.bitwise_and(q, mask))
    union = np.count_nonzero(cv2.bitwise_or(q, mask))
    return inter / max(1, union)


def detect_page(img):
    """Try two detectors (edge contour and brightness mask) and keep the one that fits the page best."""
    mask = page_mask(img)
    cands = []
    q, m = find_quad(img)
    if q is not None:
        cands.append((q, m))
    if mask is not None:
        q = quad_from_mask(mask)
        if q is not None:
            cands.append((q, "brightness-mask"))
    if not cands:
        return None, "none", 0.0
    if mask is None:
        return cands[0][0], cands[0][1], 0.0
    scored = [(iou(mask, q), q, m) for q, m in cands]
    s, q, m = max(scored, key=lambda t: t[0])
    return q, m, s


def line_tilt(warped):
    """Ruled lines should be horizontal after rectification. Returns median |angle| in degrees and line count."""
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    w = g.shape[1]
    e = cv2.Canny(g, 30, 90)
    ls = cv2.HoughLinesP(e, 1, np.pi / 720, 80, minLineLength=w // 3, maxLineGap=w // 20)
    if ls is None:
        return None, 0
    ls = ls.reshape(-1, 4).astype(float)
    ang = np.degrees(np.arctan2(ls[:, 3] - ls[:, 1], ls[:, 2] - ls[:, 0]))
    ang = (ang + 90) % 180 - 90
    ang = ang[np.abs(ang) < 20]
    if len(ang) == 0:
        return None, 0
    return float(np.median(np.abs(ang))), int(len(ang))


def scan(img):
    quad, method, fit = detect_page(img)
    if quad is None:
        return None
    warped, _ = warp_quad(img, quad)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # adaptive threshold copes with uneven lighting across the page
    clean = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 25, 12)
    return quad, f"{method} (fit {fit:.3f})", warped, clean, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    rows, pages = [], []
    for p in list_images(a.input):
        t0 = time.time()
        img = read_image(p)
        r = scan(img)
        if r is None:
            rows.append({"image": p.name, "found": False})
            print(f"{p.name}: no page found")
            continue
        quad, method, warped, clean, fit = r
        tilt, nlines = line_tilt(warped)
        q0, _ = find_quad(img)  # baseline: edge contour only
        tilt0 = line_tilt(warp_quad(img, q0)[0])[0] if q0 is not None else None
        cv2.imwrite(str(out / f"{p.stem}_scan.png"), clean)
        cv2.imwrite(str(out / f"{p.stem}_steps.jpg"),
                    side_by_side([draw_quad(img, quad), warped, clean], 600, ["1 detected corners", "2 rectified", "3 scanned"]))
        pages.append(Image.fromarray(clean).convert("RGB"))
        rows.append({"image": p.name, "found": True, "method": method, "page_fit_iou": round(fit, 3), "ruled_line_tilt_deg": None if tilt is None else round(tilt, 2), "ruled_lines": nlines, "baseline_contour_only_tilt_deg": None if tilt0 is None else round(tilt0, 2), "size": list(warped.shape[1::-1]),
                     "seconds": round(time.time() - t0, 3)})
        print(f"{p.name}: page found by {method}, ruled-line tilt {tilt if tilt is None else round(tilt, 2)} deg (edge-contour only: {tilt0 if tilt0 is None else round(tilt0, 2)})")
    if pages:
        pages[0].save(out / "scans.pdf", save_all=True, append_images=pages[1:])
    found = sum(r["found"] for r in rows)
    summary = {"images": len(rows), "pages_found_automatically": found,
               "success_rate": round(found / max(1, len(rows)), 3),
               "mean_page_fit_iou": round(float(np.mean([r["page_fit_iou"] for r in rows if r["found"]] or [0])), 3),
               "median_ruled_line_tilt_deg": round(float(np.median([r["ruled_line_tilt_deg"] for r in rows if r.get("ruled_line_tilt_deg") is not None])), 2),
               "max_ruled_line_tilt_deg": round(float(np.max([r["ruled_line_tilt_deg"] for r in rows if r.get("ruled_line_tilt_deg") is not None])), 2),
               "baseline_max_tilt_deg": round(float(np.max([r["baseline_contour_only_tilt_deg"] for r in rows if r.get("baseline_contour_only_tilt_deg") is not None])), 2),
               "per_image": rows}
    save_json(summary, out / "summary.json")
    print(f"Pages found automatically: {found}/{len(rows)}  |  mean page fit (IoU): {summary['mean_page_fit_iou']}  |  ruled lines tilt: median {summary['median_ruled_line_tilt_deg']} deg, max {summary['max_ruled_line_tilt_deg']} deg")


if __name__ == "__main__":
    main()
