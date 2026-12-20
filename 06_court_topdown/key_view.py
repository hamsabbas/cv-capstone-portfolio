"""Project 6 (main pipeline) - top-down tactical view from the basketball KEY.

My photos could not show a whole court with its 4 outer corners (taken from floor level, or from a window
above one end), so the template is the part that IS fully visible: the painted key (restricted lane), whose
size is fixed by the FIBA rules.

Pipeline
  1. colour segmentation: court paint (green) vs key paint (grey), and the yellow line paint
  2. approximate key corners (given once per camera position, data/key_corners.json - like a one-time calibration)
  3. each key side is SNAPPED to the real paint boundary: edge pixels (Canny on the colour-difference image)
     inside a band around the side -> robust line fit (Huber) -> 4 line intersections = refined corners
  4. homography: refined corners -> FIBA key in metres (4.90 m wide x 5.80 m from baseline to free-throw line)
  5. warp the photo into a top-down view and draw the court template on it
  Validation (independent of steps 2-4): the template's ARCS - free-throw circle (r 1.80 m), restricted-area
  arc (r 1.25 m) and 3-point arc (r 6.75 m) - are projected into the photo; "arc fit" = % of their points
  that land on detected yellow paint.
  Stretch: --point projects a pixel (player / object on the floor) to court coordinates in metres.

Usage: python key_view.py --input data --output results
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import ensure_dir, save_json, side_by_side  # noqa: E402

PX_PER_M = 40
LANE_W, LANE_L = 4.90, 5.80            # FIBA key: width, baseline -> free-throw line
FT_R, RA_R, BASKET_Y = 1.80, 1.25, 1.575
THREE_R, THREE_X = 6.75, 6.60          # 3-point arc radius, straight part at x = +/- 6.60
HALF_W = 7.50                          # half court width (15 m)
# key corners in metres: origin = middle of the baseline, y points into the court
KEY_M = np.float32([[-LANE_W / 2, 0], [LANE_W / 2, 0], [LANE_W / 2, LANE_L], [-LANE_W / 2, LANE_L]])  # baseline L, R, FT R, FT L
VIEW = (-8.5, 8.5, -2.5, 9.5)          # x0, x1, y0, y1 of the top-down view in metres


def to_view(pts_m):
    x0, x1, y0, y1 = VIEW
    p = np.asarray(pts_m, np.float32)
    return np.stack([(p[:, 0] - x0) * PX_PER_M, (y1 - p[:, 1]) * PX_PER_M], 1)


def arc(cx, cy, r, a0, a1, n=120):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def template():
    """Court lines near one basket, in metres."""
    a = np.degrees(np.arcsin((THREE_X) / THREE_R))
    yb = BASKET_Y + THREE_R * np.cos(np.radians(a))
    return {
        "key": np.vstack([KEY_M, KEY_M[:1]]),
        "baseline": np.float32([[-HALF_W, 0], [HALF_W, 0]]),
        "free-throw circle": arc(0, LANE_L, FT_R, 0, 180),
        "restricted arc": arc(0, BASKET_Y, RA_R, 0, 180),
        "3-point arc": arc(0, BASKET_Y, THREE_R, 90 - a, 90 + a),
        "3-point sides": np.float32([[THREE_X, 0], [THREE_X, yb], [np.nan, np.nan], [-THREE_X, 0], [-THREE_X, yb]]),
    }


ARCS = ["free-throw circle", "restricted arc", "3-point arc"]


def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] >= 18) & (hsv[..., 0] <= 38) & (hsv[..., 1] > 90) & (hsv[..., 2] > 100)).astype(np.uint8) * 255
    green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 75) & (hsv[..., 1] > 80)).astype(np.uint8) * 255
    return yellow, green


def snap_side(img, p, q, band=14):
    """Refine the line p-q to the painted line within +/- band px: yellow line paint if there is enough of it
    (the window frame and the stanchion are not yellow), else the paint-colour boundary (Canny on saturation).
    Robust line fit (Huber). Returns two points on the refined line, the number of pixels used and their source."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yellow, _ = masks(img)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    roi = np.zeros(yellow.shape, np.uint8)
    d = q - p
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    shrink = 0.12 * d  # ignore the ends near the corners (other sides, the stanchion)
    poly = np.int32([p + shrink + n * band, q - shrink + n * band, q - shrink - n * band, p + shrink - n * band])
    cv2.fillPoly(roi, [poly], 255)
    ys, xs = np.nonzero(yellow & roi)
    source = "yellow line"
    if len(xs) < 40:
        ys, xs = np.nonzero(cv2.Canny(sat, 30, 90) & roi)
        source = "paint edge"
    if len(xs) < 20:
        return p, q, 0, "none"
    vx, vy, x0, y0 = cv2.fitLine(np.float32(np.stack([xs, ys], 1)), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([x0 + vx, y0 + vy]), len(xs), source


def intersect(a, b):
    (p1, p2), (p3, p4) = a, b
    A = np.array([p2 - p1, p3 - p4]).T
    t = np.linalg.solve(A, p3 - p1)
    return p1 + t[0] * (p2 - p1)


def refine_corners(img, approx):
    lines, support = [], []
    for i in range(4):
        p, q, n, src = snap_side(img, approx[i].astype(float), approx[(i + 1) % 4].astype(float))
        lines.append((p, q)); support.append(f"{n} px ({src})")
    corners = np.float32([intersect(lines[i - 1], lines[i]) for i in range(4)])
    return corners, support


def arc_fit(Hinv, yellow, tol=7):
    """% of projected template arc points that fall on yellow paint (within tol px)."""
    near = cv2.dilate(yellow, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1)))
    h, w = yellow.shape
    out = {}
    for k in ARCS:
        p = cv2.perspectiveTransform(template()[k][None].astype(np.float32), Hinv)[0]
        inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        if inside.sum() < 10:
            continue
        pi = p[inside].astype(int)
        out[k] = round(100 * float(np.mean(near[pi[:, 1], pi[:, 0]] > 0)), 1)
    return out


def draw_template(img, H_m2img=None, view=False, color=(0, 0, 255), t=2):
    out = img.copy()
    for k, pts in template().items():
        segs = np.split(pts, np.where(np.isnan(pts[:, 0]))[0])
        for s in segs:
            s = s[~np.isnan(s[:, 0])]
            if len(s) < 2:
                continue
            q = to_view(s) if view else cv2.perspectiveTransform(s[None].astype(np.float32), H_m2img)[0]
            cv2.polylines(out, [np.int32(q)], False, color, t, cv2.LINE_AA)
    return out


def run(img, approx, points=None):
    yellow, green = masks(img)
    corners, support = refine_corners(img, approx)
    H = cv2.getPerspectiveTransform(corners, KEY_M)                 # image -> metres
    Hv = cv2.getPerspectiveTransform(corners, to_view(KEY_M))       # image -> top-down view pixels
    size = (int((VIEW[1] - VIEW[0]) * PX_PER_M), int((VIEW[3] - VIEW[2]) * PX_PER_M))
    top = cv2.warpPerspective(img, Hv, size)
    Hinv = np.linalg.inv(H)
    fit = arc_fit(Hinv, yellow)
    fit_approx = arc_fit(np.linalg.inv(cv2.getPerspectiveTransform(np.float32(approx), KEY_M)), yellow)
    res = {"approx_corners": np.round(approx, 1).tolist(), "refined_corners": np.round(corners, 1).tolist(),
           "corner_shift_px": np.round(np.linalg.norm(corners - approx, axis=1), 1).tolist(),
           "line_pixels_per_side": support, "arc_fit_pct": fit, "arc_fit_pct_unrefined": fit_approx,
           "mean_arc_fit_pct": round(float(np.mean(list(fit.values()))), 1) if fit else None,
           "mean_arc_fit_pct_unrefined": round(float(np.mean(list(fit_approx.values()))), 1) if fit_approx else None}
    overlay = draw_template(img, Hinv)
    for c in corners:
        cv2.circle(overlay, tuple(int(v) for v in c), 7, (255, 0, 255), -1)
    top_t = draw_template(top, view=True)
    if points:
        res["points_m"] = {}
        for name, (x, y) in points.items():
            m = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
            res["points_m"][name] = [round(float(m[0]), 2), round(float(m[1]), 2)]
            v = to_view([m])[0]
            for im, pt in ((overlay, (x, y)), (top_t, v)):
                cv2.circle(im, (int(pt[0]), int(pt[1])), 9, (255, 255, 0), -1)
                cv2.putText(im, name, (int(pt[0]) + 10, int(pt[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return res, overlay, top, top_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    cfg = json.load(open(Path(a.input) / "key_corners.json"))
    summary = {}
    for name, c in cfg.items():
        if name.startswith("_"):
            continue
        img = cv2.imread(str(Path(a.input) / name))
        res, overlay, top, top_t = run(img, np.float32(c["corners"]), c.get("points"))
        stem = Path(name).stem
        cv2.imwrite(str(out / f"{stem}_overlay.jpg"), overlay)
        cv2.imwrite(str(out / f"{stem}_topdown.jpg"), top_t)
        cv2.imwrite(str(out / f"{stem}_summary.jpg"), side_by_side([overlay, top, top_t], 700,
                    ["template projected into the photo", "top-down view", "top-down + court template"]))
        summary[name] = res
        print(name, json.dumps(res))
    save_json(summary, out / "summary.json")


if __name__ == "__main__":
    main()
