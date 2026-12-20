"""Project 12 - AR Museum & Campus Exhibit Guide (marker-based AR).

Pipeline: camera intrinsics (from a calibration file if given, otherwise an
approximation from the phone's field of view) -> detect ArUco markers
(DICT_4X4_50) in every video frame -> solvePnP for the marker pose
-> draw 3-D axes + a 2-D info card anchored to the marker.
Stretch: several marker ids, each with its own overlay text (exhibits.json).
Intrinsics: from --calib if given, otherwise SELF-CALIBRATED from the video itself (Zhang's method: the marker's
4 corners in ~120 frames seen from different angles -> cv2.calibrateCamera, solving only the focal length).
Reports the detection rate, reprojection error, the camera distance range, and an independent check:
the A4 sheet the marker is printed on is measured in cm using only the marker (should be 21.0 x 29.7 cm).

Usage: python ar_guide.py --video data/clip.mp4 --marker-cm 10 --output results/
       [--calib calib.npz with K and dist]   [--hfov 69 (iPhone main camera)]
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import ensure_dir, find_quad, order_points, save_json

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # hide "axes out of frame" warnings
except AttributeError:
    pass
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_DET = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())


class _Detector:
    """Same result on every OpenCV version: ids is None when no marker is found
    (newer versions return an empty array / empty tuple instead of None)."""
    def detectMarkers(self, gray):
        corners, ids, rej = _DET.detectMarkers(gray)
        if ids is None or len(ids) == 0 or len(corners) == 0:
            return (), None, rej
        return corners, ids, rej


DET = _Detector()


def intrinsics(w, h, calib=None, hfov=69.0):
    """Field-of-view guess: the phone's FOV belongs to the LONG side of the frame (also in portrait video)."""
    if calib:
        d = np.load(calib)
        return d["K"], d["dist"], "calibration file"
    f = (max(w, h) / 2) / np.tan(np.radians(hfov / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    return K, np.zeros(5), f"approximated from {hfov} deg field of view"


def self_calibrate(video, size, obj, K0, every=6):
    """Zhang's method on the marker itself: every 6th frame -> calibrateCamera, only the focal length is free."""
    cap = cv2.VideoCapture(video); n = 0; objs, imgs = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if n % every:
            continue
        c, ids, _ = DET.detectMarkers(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_BGR2GRAY))
        if ids is not None:
            objs.append(obj); imgs.append(c[0][0].astype(np.float32))
    if len(objs) < 10:
        return None
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, dist, rv, _ = cv2.calibrateCamera(objs, imgs, size, K0.copy(), np.zeros(5), flags=flags)
    halves = [cv2.calibrateCamera(objs[p], imgs[p], size, K0.copy(), np.zeros(5), flags=flags)[1][0, 0]
              for p in (slice(0, None, 2), slice(1, None, 2))]
    tilt = [np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rv]
    info = {"views": len(objs), "rms_px": round(float(rms), 3), "focal_px": round(float(K[0, 0]), 1),
            "focal_px_two_halves": [round(float(x), 1) for x in halves],
            "long_side_fov_deg": round(float(2 * np.degrees(np.arctan(max(size) / 2 / K[0, 0]))), 1),
            "view_tilt_deg": [round(float(min(tilt)), 1), round(float(max(tilt)), 1)]}
    return K, dist, info


def page_size_cm(frame, marker_corners, s_cm):
    """Measure the A4 sheet in cm using ONLY the marker: image -> marker-plane homography, then the sheet's corners."""
    quad, _ = find_quad(frame)
    if quad is None:
        return None
    h, w = frame.shape[:2]
    if quad[:, 0].min() < 3 or quad[:, 1].min() < 3 or quad[:, 0].max() > w - 4 or quad[:, 1].max() > h - 4:
        return None                       # sheet cut off by the frame edge: its corners are not real corners
    plane = np.float32([[-s_cm / 2, s_cm / 2], [s_cm / 2, s_cm / 2], [s_cm / 2, -s_cm / 2], [-s_cm / 2, -s_cm / 2]])
    H = cv2.getPerspectiveTransform(marker_corners.astype(np.float32), plane)
    q = cv2.perspectiveTransform(order_points(quad)[None], H)[0]
    side = lambda i, j: float(np.linalg.norm(q[i] - q[j]))
    a, b = (side(0, 1) + side(2, 3)) / 2, (side(1, 2) + side(3, 0)) / 2
    if min(a, b) < 1.5 * s_cm:
        return None                       # the "sheet" found is the marker itself (sheet out of view)
    return sorted([a, b])


def card(frame, anchor, lines, color=(40, 40, 40)):
    x, y = int(anchor[0]), int(anchor[1])
    w = 20 + max(len(t) for t in lines) * 13; h = 18 + 30 * len(lines)
    x = int(np.clip(x, 0, frame.shape[1] - w)); y = int(np.clip(y - h - 10, 0, frame.shape[0] - h))
    over = frame.copy()
    cv2.rectangle(over, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(over, 0.75, frame, 0.25, 0, frame)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (x + 10, y + 32 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if i else 0.85,
                    (255, 255, 255), 2 if i == 0 else 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--marker-cm", type=float, required=True, help="side of the black square, measured with a ruler")
    ap.add_argument("--output", default="results")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--hfov", type=float, default=69.0)
    ap.add_argument("--no-page-check", action="store_true", help="skip the A4 check (markers cut out of the sheet)")
    ap.add_argument("--exhibits", default=str(Path(__file__).with_name("exhibits.json")))
    a = ap.parse_args()
    out = ensure_dir(a.output)
    exhibits = json.loads(Path(a.exhibits).read_text())
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, frame = cap.read()
    if not ok:
        sys.exit("cannot read video")
    scale = 960 / max(frame.shape[:2])
    size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    K, dist, ksrc = intrinsics(*size, a.calib, a.hfov)
    s = a.marker_cm / 100
    obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
    calib_info = None
    if not a.calib:
        r = self_calibrate(a.video, size, obj, K)
        if r is not None:
            K, dist, calib_info = r
            ksrc = "self-calibrated from this video (Zhang's method on the marker)"
            np.savez(out / "calib.npz", K=K, dist=dist)
            print("self-calibration:", calib_info)
    writer = cv2.VideoWriter(str(out / "ar_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = det = 0; errs, dists, pages = [], [], []; snap_saved = False; per_id = {}; multi = 0
    while ok:
        frame = cv2.resize(frame, size); n += 1
        corners, ids, _ = DET.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            det += 1
            multi += len(ids) > 1
            for i in ids.ravel():
                per_id[int(i)] = per_id.get(int(i), 0) + 1
            for c, i in zip(corners, ids.ravel()):
                okp, rvec, tvec = cv2.solvePnP(obj, c[0], K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not okp:
                    continue
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
                errs.append(float(np.linalg.norm(proj.reshape(-1, 2) - c[0], axis=1).mean()))
                dist_m = float(np.linalg.norm(tvec)); dists.append(dist_m)
                if n % 10 == 0 and not a.no_page_check:
                    ps = page_size_cm(frame, c[0], a.marker_cm)
                    if ps:
                        pages.append(ps)
                cv2.aruco.drawDetectedMarkers(frame, [c], np.array([[i]]))
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, s * 0.75, 3)
                info = exhibits.get(str(i), {"title": f"Marker {i}", "lines": ["No exhibit text set"]})
                card(frame, c[0][0], [info["title"]] + info["lines"] + [f"distance: {dist_m * 100:.0f} cm"])
        writer.write(frame)
        if ids is not None and not snap_saved and n > fps and len(ids) == max(1, len(per_id)):          # save one demo frame after ~1 s
            cv2.imwrite(str(out / "ar_frame.jpg"), frame); snap_saved = True
        ok, frame = cap.read()
    writer.release()
    summary = {"frames": n, "frames_with_marker": det, "detection_rate_pct": round(100 * det / max(n, 1), 1),
               "mean_reprojection_error_px": round(float(np.mean(errs)), 3) if errs else None,
               "distance_range_cm": [round(min(dists) * 100), round(max(dists) * 100)] if dists else None,
               "frames_per_marker_id": per_id, "frames_with_2_or_more_markers": multi,
               "intrinsics": ksrc, "self_calibration": calib_info, "marker_side_cm": a.marker_cm}
    if pages:
        p = np.array(pages)
        summary["a4_check_cm"] = {"frames": len(p), "true": [21.0, 29.7],
                                  "measured_mean": [round(float(x), 2) for x in p.mean(0)],
                                  "measured_std": [round(float(x), 2) for x in p.std(0)],
                                  "measured_median": [round(float(x), 2) for x in np.median(p, 0)],
                                  "mean_abs_error_cm": [round(float(x), 2) for x in np.abs(p - [21.0, 29.7]).mean(0)],
                                  "mean_abs_error_pct": [round(float(x), 1) for x in 100 * (np.abs(p - [21.0, 29.7]) / [21.0, 29.7]).mean(0)]}
    save_json(summary, out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
