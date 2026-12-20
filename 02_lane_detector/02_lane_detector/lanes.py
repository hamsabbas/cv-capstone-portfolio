"""Project 2 - Ring-Road Lane & Vehicle-Edge Detector (classical, explainable).

Pipeline (every step can be audited, no learning):
  grayscale + Gaussian blur -> Canny edges -> trapezoidal region of interest
  -> HoughLinesP -> separate left / right lane markings by slope sign (and side of the image)
  -> one line per side (weighted by segment length) -> temporal smoothing across frames (EMA).
  A colour mask (white + yellow paint) is OR-ed with the edges for the hard clip (shadows, concrete).
Stretch: lane-departure warning from the car's offset to the lane centre (assuming a 3.7 m lane),
and robustness compared across clips (easy vs hard).

Reports per clip: detection rate per side, jitter (mean frame-to-frame change of each lane's bottom x),
with and without smoothing, and the offset range.

Usage: python lanes.py --input data --output results
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

LANE_W_M = 3.7          # standard motorway lane width
ALPHA = 0.25            # EMA smoothing: new = ALPHA * measured + (1 - ALPHA) * previous
WARN_M = 0.5            # warn when the car is more than 0.5 m from the lane centre
CANNY = (50, 150)       # Canny low / high threshold (chosen with the threshold comparison below)
HOUGH_T = 20            # HoughLinesP accumulator threshold (votes needed for a segment)


def roi_polygon(w, h):
    """Trapezoid in front of the car: wide at the bottom, narrow near the horizon."""
    return np.int32([[0.08 * w, h], [0.46 * w, 0.61 * h], [0.56 * w, 0.61 * h], [0.97 * w, h]])


def edges(frame, use_colour=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    e = cv2.Canny(blur, *CANNY)
    if use_colour:  # lane paint is white or yellow: helps where shadows and concrete create edges
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0, 200, 0), (180, 255, 255))
        yellow = cv2.inRange(hls, (15, 80, 90), (35, 220, 255))
        paint = cv2.dilate(white | yellow, np.ones((3, 3), np.uint8))
        e = cv2.bitwise_and(e, paint) | cv2.Canny(cv2.GaussianBlur(white | yellow, (5, 5), 0), 50, 150)
    mask = np.zeros_like(e)
    cv2.fillPoly(mask, [roi_polygon(*e.shape[::-1])], 255)
    return e & mask


def side_lines(segs, w, h):
    """Split Hough segments by slope sign; fit one line x = a*y + b per side (weighted by length)."""
    out = {}
    if segs is None:
        return out
    groups = {"left": [], "right": []}
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.45 or abs(slope) > 3:      # nearly horizontal = not a lane line
            continue
        xm = (x1 + x2) / 2
        if slope < 0 and xm < 0.55 * w:
            groups["left"].append((x1, y1, x2, y2))
        elif slope > 0 and xm > 0.45 * w:
            groups["right"].append((x1, y1, x2, y2))
    for side, g in groups.items():
        if not g:
            continue
        g = np.array(g, float)
        ys = np.concatenate([g[:, 1], g[:, 3]]); xs = np.concatenate([g[:, 0], g[:, 2]])
        wts = np.repeat(np.hypot(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]), 2)
        a, b = np.polyfit(ys, xs, 1, w=wts)
        out[side] = (a, b)
    return out


def x_at(line, y):
    a, b = line
    return a * y + b


def process_clip(path, out_dir, smooth=True, use_colour=True, write=True):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    y_bot, y_top = h, int(0.63 * h)
    writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_lanes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if write else None
    state = {}
    n = 0; found = {"left": 0, "right": 0}; both = 0
    bottoms = {"left": [], "right": []}; offsets = []; warn_frames = 0; snap = None
    while ok:
        n += 1
        e = edges(frame, use_colour)
        segs = cv2.HoughLinesP(e, 1, np.pi / 180, HOUGH_T, minLineLength=20, maxLineGap=120)
        meas = side_lines(segs, w, h)
        for side in ("left", "right"):
            if side in meas:
                found[side] += 1
                if smooth and side in state:
                    state[side] = tuple(ALPHA * np.array(meas[side]) + (1 - ALPHA) * np.array(state[side]))
                else:
                    state[side] = meas[side]
            elif not smooth:
                state.pop(side, None)
            bottoms[side].append(x_at(state[side], y_bot) if side in state else np.nan)
        vis = frame.copy()
        lane = np.zeros_like(frame)
        if "left" in state and "right" in state:
            both += 1
            pts = np.int32([[x_at(state["left"], y_bot), y_bot], [x_at(state["left"], y_top), y_top],
                            [x_at(state["right"], y_top), y_top], [x_at(state["right"], y_bot), y_bot]])
            cv2.fillPoly(lane, [pts], (0, 160, 0))
            xl, xr = x_at(state["left"], y_bot), x_at(state["right"], y_bot)
            m_per_px = LANE_W_M / max(xr - xl, 1)
            offset = (w / 2 - (xl + xr) / 2) * m_per_px      # camera assumed at the car's centre; + = car right of centre
            offsets.append(offset)
            warn = abs(offset) > WARN_M
            warn_frames += warn
            txt = f"offset from lane centre: {offset:+.2f} m" + ("   LANE DEPARTURE!" if warn else "")
            cv2.putText(vis, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if warn else (255, 255, 255), 2, cv2.LINE_AA)
        for side, col in (("left", (0, 0, 255)), ("right", (255, 0, 0))):
            if side in state:
                cv2.line(vis, (int(x_at(state[side], y_bot)), y_bot), (int(x_at(state[side], y_top)), y_top), col, 8, cv2.LINE_AA)
        vis = cv2.addWeighted(vis, 1, lane, 0.35, 0)
        cv2.polylines(vis, [roi_polygon(w, h)], True, (0, 255, 255), 1)
        if writer:
            writer.write(vis)
        if snap is None and n == int(fps * 3):
            snap = (frame.copy(), e.copy(), vis.copy())
        ok, frame = cap.read()
    if writer:
        writer.release()

    def jitter(v):
        v = np.array(v, float); d = np.abs(np.diff(v)); d = d[~np.isnan(d)]
        return round(float(d.mean()), 2) if len(d) else None

    res = {"clip": path.name, "frames": n,
           "detected_pct": {s: round(100 * found[s] / n, 1) for s in found},
           "both_lanes_shown_pct": round(100 * both / n, 1),
           "jitter_px": {s: jitter(bottoms[s]) for s in bottoms},
           "offset_m_range": [round(float(min(offsets)), 2), round(float(max(offsets)), 2)] if offsets else None,
           "departure_warning_frames": int(warn_frames)}
    return res, snap


def threshold_comparison(clips):
    """Run the detector WITHOUT smoothing (so the detector's own quality shows) for several thresholds."""
    global CANNY, HOUGH_T
    base = (CANNY, HOUGH_T)
    configs = [("Canny 30/90, edges only", (30, 90), 20, False), ("Canny 50/150, edges only", (50, 150), 20, False),
               ("Canny 100/200, edges only", (100, 200), 20, False),
               ("Canny 30/90 + colour mask", (30, 90), 20, True), ("Canny 50/150 + colour mask (chosen)", (50, 150), 20, True),
               ("Canny 100/200 + colour mask", (100, 200), 20, True),
               ("Hough 10 votes + colour mask", (50, 150), 10, True), ("Hough 40 votes + colour mask", (50, 150), 40, True)]
    table = []
    for name, c, t, colour in configs:
        CANNY, HOUGH_T = c, t
        row = {"setting": name, "canny": list(c), "hough_votes": t, "colour_mask": colour}
        for p in clips:
            r, _ = process_clip(p, None, smooth=False, use_colour=colour, write=False)
            row[p.stem] = {"found_pct": round((r["detected_pct"]["left"] + r["detected_pct"]["right"]) / 2, 1),
                           "jitter_px": round(np.nanmean([v for v in r["jitter_px"].values() if v is not None]), 2)}
        table.append(row)
        print(json.dumps(row))
    CANNY, HOUGH_T = base
    return table


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.cvutils import ensure_dir, save_json, side_by_side
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    rows = []
    for p in sorted(Path(a.input).glob("*.mp4")):
        res, snap = process_clip(p, out)
        raw, _ = process_clip(p, out, smooth=False, write=False)               # ablation: no temporal smoothing
        edge_only, _ = process_clip(p, out, use_colour=False, write=False)     # ablation: edges only, no colour mask
        res["no_smoothing"] = {"jitter_px": raw["jitter_px"], "both_lanes_shown_pct": raw["both_lanes_shown_pct"]}
        res["edges_only_no_colour"] = {"detected_pct": edge_only["detected_pct"], "jitter_px": edge_only["jitter_px"]}
        rows.append(res)
        print(json.dumps(res))
        if snap:
            f, e, v = snap
            cv2.imwrite(str(out / f"{p.stem}_steps.jpg"), side_by_side([f, e, v], 300, ["frame", "Canny + colour + ROI", "lanes + offset"]))
    save_json({"clips": rows}, out / "summary.json")
    save_json({"note": "no temporal smoothing; found_pct = mean of left/right; jitter = mean frame-to-frame px change",
               "rows": threshold_comparison(sorted(Path(a.input).glob("*.mp4")))}, out / "threshold_comparison.json")


if __name__ == "__main__":
    main()
