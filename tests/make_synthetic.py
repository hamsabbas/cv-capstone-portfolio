"""Generates SYNTHETIC test inputs (code-path tests only - never used as results)."""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_bubble_sheet_grader"))
from sheet_layout import *

R = np.random.default_rng(1)
T = Path(__file__).parent / "synthetic"


def scene(bg_val=(60, 50, 45), size=(1600, 1200)):
    img = np.zeros((size[1], size[0], 3), np.uint8); img[:] = bg_val
    return cv2.add(img, R.integers(0, 15, img.shape, dtype=np.uint8))


def paste(dst, src, quad):
    h, w = src.shape[:2]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad))
    warped = cv2.warpPerspective(src, H, dst.shape[1::-1])
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, dst.shape[1::-1])
    dst[m > 0] = warped[m > 0]
    return dst


def a4(w=840):
    h = int(w * 297 / 210)
    return np.full((h, w, 3), 245, np.uint8), w / 210


def main():
    for d in ["docs", "coins", "fruit", "sheets", "pano", "hdr/scene1", "isp"]:
        (T / d).mkdir(parents=True, exist_ok=True)
    # documents
    for i in range(3):
        page, _ = a4()
        for y in range(80, page.shape[0] - 60, 38):
            cv2.putText(page, "Lorem ipsum computer vision notes line %d" % y, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
        q = [[300 + 40 * i, 120], [1250, 180 + 30 * i], [1320, 1100], [220, 1050 - 20 * i]]
        cv2.imwrite(str(T / f"docs/doc{i}.jpg"), paste(scene(), page, q))
    # coins on A4 (diameters 25/23/21 mm)
    sheet, s = a4()
    # coloured like real Egyptian coins: 1 EGP bimetal (silver ring, brass centre), 50 pt brass, 25 pt silver
    SILVER, BRASS = (172, 172, 168), (60, 150, 205)
    spec = [(25, "bimetal"), (25, "bimetal"), (23, "brass"), (21, "silver"), (21, "silver")]
    for k, (d, look) in enumerate(spec):
        c = (int((40 + 35 * k) * s), int((60 + 40 * k) * s))
        cv2.circle(sheet, c, int(d / 2 * s), BRASS if look == "brass" else SILVER, -1)
        if look == "bimetal":
            cv2.circle(sheet, c, int(8 * s), BRASS, -1)
        cv2.circle(sheet, c, int(d / 2 * s), (60, 60, 60), 2)
    cv2.imwrite(str(T / "coins/coins1.jpg"), paste(scene((90, 80, 70)), sheet, [[350, 100], [1250, 140], [1300, 1150], [300, 1120]]))
    (T / "coins_truth.csv").write_text("image,egp1,pt50,pt25,total\ncoins1.jpg,2,1,2,3.0\n")
    # fruit on A4: an ellipse 70 x 55 mm
    sheet, s = a4()
    cv2.ellipse(sheet, (int(100 * s), int(150 * s)), (int(35 * s), int(27.5 * s)), 20, 0, 360, (30, 40, 200), -1)
    cv2.imwrite(str(T / "fruit/fruit1.jpg"), paste(scene((70, 60, 50)), sheet, [[380, 90], [1220, 120], [1290, 1150], [330, 1130]]))
    (T / "fruit_truth.csv").write_text("image,object,length_mm\nfruit1.jpg,1,70\n")
    # bubble sheets
    base = cv2.imread(str(Path(__file__).parents[1] / "05_bubble_sheet_grader/sheet.png"))
    mm = base.shape[1] / PAGE_W
    truth = []
    for i in range(2):
        img = base.copy(); ans = []
        for q in range(N_QUESTIONS):
            if i == 1 and q == 3:
                ans.append("-"); continue
            o = R.integers(0, 4); ans.append(OPTIONS[o])
            x, y = bubble_center(q, o)
            cv2.circle(img, (int(x * mm), int(y * mm)), int(BUBBLE_R * mm * 0.85), (30, 30, 30), -1)
            if i == 1 and q == 7:
                x2, y2 = bubble_center(q, (o + 1) % 4)
                cv2.circle(img, (int(x2 * mm), int(y2 * mm)), int(BUBBLE_R * mm * 0.85), (30, 30, 30), -1); ans[-1] = "*"
        small = cv2.resize(img, (840, 1188))
        cv2.imwrite(str(T / f"sheets/sheet{i}.jpg"), paste(scene((120, 110, 100), (1400, 1800)), small, [[250, 120], [1150, 170], [1200, 1700], [200, 1650]]))
        truth.append(f"sheet{i}.jpg,{''.join(ans)}")
    (T / "sheets_truth.csv").write_text("image,answers\n" + "\n".join(truth) + "\n")
    # wide textured scene, 3 overlapping crops (source images for the HDR and ISP tests)
    wide = np.zeros((700, 2400, 3), np.uint8)
    for _ in range(900):
        c = tuple(int(v) for v in R.integers(0, 255, 3)); x, y = R.integers(0, 2400), R.integers(0, 700)
        cv2.circle(wide, (int(x), int(y)), int(R.integers(5, 40)), c, -1) if R.random() < .5 else \
            cv2.rectangle(wide, (int(x), int(y)), (int(x + R.integers(10, 60)), int(y + R.integers(10, 60))), c, -1)
    for i, x in enumerate([0, 700, 1400]):
        cv2.imwrite(str(T / f"pano/p{2 - i}.jpg"), wide[:, x:x + 1000])
    # HDR bracket of a high-contrast image
    base = cv2.imread(str(T / "pano/p1.jpg")).astype(np.float32) / 255
    rad = base ** 2.2 * np.linspace(0.05, 4, base.shape[1])[None, :, None]
    for i, t in enumerate([0.25, 1, 4]):
        cv2.imwrite(str(T / f"hdr/scene1/e{i}.jpg"), (np.clip(rad * t, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    cv2.imwrite(str(T / "isp/i1.jpg"), cv2.imread(str(T / "pano/p1.jpg")))
    # AR video: marker 0 moving across frames
    m = cv2.imread(str(Path(__file__).parents[1] / "12_ar_marker_guide/marker_0.png"))
    vw = cv2.VideoWriter(str(T / "ar.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for f in range(60):
        fr = scene((180, 180, 180), (1280, 720)); dx = 300 + 4 * f
        paste(fr, m, [[dx, 150], [dx + 380, 170 + f], [dx + 370, 560], [dx - 10, 540 - f // 2]]); vw.write(fr)
    vw.release()
    # basketball court in perspective
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_court_topdown"))
    from courts import COURTS, polylines
    L, W, t = COURTS["basketball"](); s = 30
    top = np.zeros((int(W * s) + 60, int(L * s) + 60, 3), np.uint8); top[:] = (60, 110, 180)
    for pl in polylines(t):
        cv2.polylines(top, [((pl * s) + 30).astype(np.int32)], False, (245, 245, 245), 4, cv2.LINE_AA)
    (T / "court").mkdir(exist_ok=True)
    cv2.imwrite(str(T / "court/court1.jpg"), paste(scene((70, 70, 70), (1600, 1000)), top, [[420, 260], [1180, 270], [1540, 880], [60, 860]]))
    print("synthetic test inputs written to", T)


if __name__ == "__main__":
    main()
