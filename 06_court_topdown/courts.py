"""Court templates in metres (top-down). Each item is ("line", x1, y1, x2, y2) or ("arc", cx, cy, r, a0, a1)."""
import numpy as np


def basketball():                  # FIBA 28 x 15 m
    L, W = 28.0, 15.0
    t = [("line", 0, 0, L, 0), ("line", L, 0, L, W), ("line", L, W, 0, W), ("line", 0, W, 0, 0),
         ("line", L / 2, 0, L / 2, W), ("arc", L / 2, W / 2, 1.8, 0, 360)]
    for x0, s in ((0, 1), (L, -1)):
        t += [("line", x0, W / 2 - 2.45, x0 + s * 5.8, W / 2 - 2.45), ("line", x0, W / 2 + 2.45, x0 + s * 5.8, W / 2 + 2.45),
              ("line", x0 + s * 5.8, W / 2 - 2.45, x0 + s * 5.8, W / 2 + 2.45),
              ("arc", x0 + s * 5.8, W / 2, 1.8, -90 if s > 0 else 90, 90 if s > 0 else 270)]
    return L, W, t


def futsal():                      # 40 x 20 m
    L, W = 40.0, 20.0
    t = [("line", 0, 0, L, 0), ("line", L, 0, L, W), ("line", L, W, 0, W), ("line", 0, W, 0, 0),
         ("line", L / 2, 0, L / 2, W), ("arc", L / 2, W / 2, 3.0, 0, 360)]
    for x0, s in ((0, 1), (L, -1)):
        t += [("arc", x0, W / 2 - 1.58, 6.0, -90 if s > 0 else 180, 0 if s > 0 else 270),
              ("arc", x0, W / 2 + 1.58, 6.0, 0 if s > 0 else 90, 90 if s > 0 else 180),
              ("line", x0 + s * 6, W / 2 - 1.58, x0 + s * 6, W / 2 + 1.58)]
    return L, W, t


def tennis():                      # doubles 23.77 x 10.97 m
    L, W = 23.77, 10.97
    s_off = (10.97 - 8.23) / 2
    t = [("line", 0, 0, L, 0), ("line", L, 0, L, W), ("line", L, W, 0, W), ("line", 0, W, 0, 0),
         ("line", 0, s_off, L, s_off), ("line", 0, W - s_off, L, W - s_off), ("line", L / 2, 0, L / 2, W),
         ("line", L / 2 - 6.40, s_off, L / 2 - 6.40, W - s_off), ("line", L / 2 + 6.40, s_off, L / 2 + 6.40, W - s_off),
         ("line", L / 2 - 6.40, W / 2, L / 2 + 6.40, W / 2)]
    return L, W, t


COURTS = {"basketball": basketball, "futsal": futsal, "tennis": tennis}


def polylines(template, step_deg=4):
    """Template as a list of point arrays (metres), arcs sampled every step_deg."""
    out = []
    for item in template:
        if item[0] == "line":
            _, x1, y1, x2, y2 = item
            out.append(np.array([[x1, y1], [x2, y2]], np.float32))
        else:
            _, cx, cy, r, a0, a1 = item
            a = np.radians(np.arange(a0, a1 + 0.1, step_deg))
            out.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.float32))
    return out
