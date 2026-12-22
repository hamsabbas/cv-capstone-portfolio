"""Project 6 - Sports Court Line Detector & Top-Down Tactical View.

Pipeline: white-line segmentation (bright + low saturation, top-hat for thin
lines) -> Hough line detection -> group lines into the court's two directions
-> outermost line of each side = court boundary -> 4 intersections
-> homography to the known court template (courts.py, metres)
-> warp the photo to a top-down view + draw the template.
Validation: the template's INNER lines (centre line, circle, keys) are projected
back into the photo; "template fit" = % of those points that land on a
detected white line (they were never used to compute the homography).
Stretch: --point x,y (a player/ball pixel) is projected onto the tactical view
and its court position printed in metres.  --corners lets you give the 4 corners
by hand if the automatic search fails.

Usage: python court.py --input data/ --court basketball --output results/
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.cvutils import ensure_dir, list_images, order_points, read_image, save_json, side_by_side
from courts import COURTS, polylines

PX_PER_M = 25


def line_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(9, (min(img.shape[:2]) // 60) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    _, th = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    whiteish = ((hsv[..., 1] < 70) & (hsv[..., 2] > 120)).astype(np.uint8) * 255
    m = cv2.bitwise_and(th, whiteish)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # the court's painted lines form ONE connected network: keep the largest connected component
    # (drops bright wall strips, players' white clothes, lamps and other isolated bright things)
    bridged = cv2.dilate(m, np.ones((5, 5), np.uint8))              # close tiny gaps in the paint
    n, lab, st, _ = cv2.connectedComponentsWithStats(bridged)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = cv2.bitwise_and(m, np.uint8(lab == big) * 255)
    return m


def refine_line(mask_pts, rho, theta, band=8, iters=3):
    """Re-fit a Hough line (rho, theta) to the white pixels within `band` px of it (Huber fit)."""
    for _ in range(iters):
        d = np.abs(mask_pts[:, 0] * np.cos(theta) + mask_pts[:, 1] * np.sin(theta) - rho)
        near = mask_pts[d < band]
        if len(near) < 30:
            break
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        theta = float(np.arctan2(vx, -vy)) % np.pi            # normal of the fitted direction
        rho = float(x0 * np.cos(theta) + y0 * np.sin(theta))
        band = max(4, band * 0.7)
    return rho, theta


def boundary_quad(mask):
    """Hough lines -> two direction groups -> outermost line on each side -> 4 corners."""
    lines = cv2.HoughLines(mask, 1, np.pi / 180, threshold=max(80, min(mask.shape) // 6))
    if lines is None or len(lines) < 4:
        return None
    lines = lines[:80, 0, :]
    ang = lines[:, 1]
    # cluster directions on the doubled angle so 0 and 180 degrees count as the same direction
    vec = np.stack([np.cos(2 * ang), np.sin(2 * ang)], 1).astype(np.float32)
    _, lab, _ = cv2.kmeans(vec, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3), 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    h, w = mask.shape
    sides = []
    for g in (0, 1):
        L = lines[lab == g]
        if len(L) < 2:
            return None
        # position of each line where it crosses the image's middle: steep lines are compared
        # by x at y = h/2, flat lines by y at x = w/2; the smallest and largest are the boundary
        c, s_ = np.cos(L[:, 1]), np.sin(L[:, 1])
        if np.mean(np.abs(c)) > np.mean(np.abs(s_)):                 # steep group (normal ~ horizontal)
            off = (L[:, 0] - (h / 2) * s_) / np.where(np.abs(c) < 1e-6, 1e-6, c)
        else:                                                        # flat group
            off = (L[:, 0] - (w / 2) * c) / np.where(np.abs(s_) < 1e-6, 1e-6, s_)
        sides.append((L[np.argmin(off)], L[np.argmax(off)]))
    ys, xs = np.nonzero(mask); mask_pts = np.stack([xs, ys], 1).astype(np.float32)
    sides = [tuple(refine_line(mask_pts, float(l[0]), float(l[1])) for l in side) for side in sides]
    pts = []
    for a in sides[0]:
        for b in sides[1]:
            A = np.array([[np.cos(a[1]), np.sin(a[1])], [np.cos(b[1]), np.sin(b[1])]])
            if abs(np.linalg.det(A)) < 1e-3:
                return None
            pts.append(np.linalg.solve(A, [a[0], b[0]]))
    quad = order_points(np.array(pts, np.float32))
    if cv2.contourArea(quad) < 0.05 * h * w:
        return None
    return quad


def homographies(quad, L, W):
    """Two ways the court's long side can lie in the image; both are scored later."""
    rect_long_x = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
    rect_long_y = np.float32([[0, W], [0, 0], [L, 0], [L, W]])
    return [cv2.getPerspectiveTransform(rect, quad) for rect in (rect_long_x, rect_long_y)]


def template_fit(H, inner, mask, tol_px=6):
    """% of projected INNER template points within tol of a detected line pixel."""
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    pts = np.concatenate([cv2.perspectiveTransform(np.concatenate(
        [np.linspace(p[i], p[i + 1], 12) for i in range(len(p) - 1)])[None].astype(np.float32), H)[0] for p in inner])
    h, w = mask.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if inside.sum() < 10:
        return 0.0
    p = pts[inside].astype(int)
    return float((dist[p[:, 1], p[:, 0]] <= tol_px).mean() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    ap.add_argument("--court", default="basketball", choices=list(COURTS))
    ap.add_argument("--corners", default=None, help="manual corners: JSON {image: [[x,y],x4]} file")
    ap.add_argument("--point", default=None, help="JSON {image: [x,y]} pixel to project (player/ball)")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    L, W, tmpl = COURTS[a.court]()
    lines_m = polylines(tmpl)
    inner = lines_m[4:]                       # first 4 items are the outer boundary
    manual = json.loads(Path(a.corners).read_text()) if a.corners else {}
    points = json.loads(Path(a.point).read_text()) if a.point else {}
    rows = []
    for p in list_images(a.input):
        img = read_image(p, 1600)
        mask = line_mask(img)
        if p.name in manual:
            quad, how = order_points(np.array(manual[p.name], np.float32)), "manual corners"
        else:
            quad, how = boundary_quad(mask), "automatic (Hough)"
        if quad is None:
            rows.append({"image": p.name, "court_found": False}); print(f"{p.name}: court boundary not found"); continue
        cands = homographies(quad, L, W)
        fits = [template_fit(H, inner, mask) for H in cands]
        H = cands[int(np.argmax(fits))]                       # metres -> image
        S = np.array([[PX_PER_M, 0, PX_PER_M], [0, PX_PER_M, PX_PER_M], [0, 0, 1]], float)   # metres -> top-down pixels (1 m margin)
        top = cv2.warpPerspective(img, S @ np.linalg.inv(H), (int((L + 2) * PX_PER_M), int((W + 2) * PX_PER_M)))
        overlay = img.copy()
        for pl in lines_m:
            q = cv2.perspectiveTransform(pl[None], H)[0].astype(np.int32)
            cv2.polylines(overlay, [q], False, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.polylines(top, [((pl + 1) * PX_PER_M).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA)
        row = {"image": p.name, "court_found": True, "corners": how, "template_fit_pct": round(max(fits), 1)}
        if p.name in points:
            px = np.float32([[points[p.name]]])
            m = cv2.perspectiveTransform(px, np.linalg.inv(H))[0, 0]
            row["point_on_court_m"] = [round(float(m[0]), 2), round(float(m[1]), 2)]
            cv2.circle(overlay, tuple(int(v) for v in points[p.name]), 10, (255, 0, 255), -1)
            cv2.circle(top, (int((m[0] + 1) * PX_PER_M), int((m[1] + 1) * PX_PER_M)), 10, (255, 0, 255), -1)
        rows.append(row)
        cv2.imwrite(str(out / f"{p.stem}_result.jpg"), side_by_side(
            [cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), overlay, top], 520,
            ["1 white-line mask", f"2 template projected (fit {max(fits):.0f}%)", "3 top-down tactical view"]))
        print(row)
    save_json({"court": a.court, "template_m": [L, W], "images": len(rows),
               "courts_found": sum(r.get("court_found", False) for r in rows), "per_image": rows}, out / "summary.json")


if __name__ == "__main__":
    main()
