"""Draws the printable A4 bubble sheet (sheet.pdf / sheet.png)."""
import cv2, numpy as np
from PIL import Image
from sheet_layout import *

DPI = 300
mm = DPI / 25.4
W, H = int(PAGE_W * mm), int(PAGE_H * mm)
img = np.full((H, W), 255, np.uint8)
P = lambda x, y: (int(round(x * mm)), int(round(y * mm)))
for cx, cy in MARKER_CENTERS:
    h = MARKER / 2
    cv2.rectangle(img, P(cx - h, cy - h), P(cx + h, cy + h), 0, -1)
font = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(img, "CSE381 - Multiple-choice answer sheet", P(32, 42), font, 2.6, 0, 6, cv2.LINE_AA)
cv2.putText(img, "Name: ______________________   ID: ____________", P(32, 58), font, 1.8, 0, 4, cv2.LINE_AA)
cv2.putText(img, "Fill ONE bubble per question completely with a dark pen.", P(32, 70), font, 1.5, 0, 3, cv2.LINE_AA)
for q in range(N_QUESTIONS):
    x0, y = bubble_center(q, 0)
    cv2.putText(img, f"{q + 1:2d}", P(x0 - 17, y + 2), font, 1.7, 0, 4, cv2.LINE_AA)
    for o, letter in enumerate(OPTIONS):
        x, y = bubble_center(q, o)
        cv2.circle(img, P(x, y), int(BUBBLE_R * mm), 0, 4, cv2.LINE_AA)
        cv2.putText(img, letter, P(x - 1.3, y + 1.3), font, 0.95, 0, 2, cv2.LINE_AA)
cv2.imwrite("sheet.png", img)
Image.fromarray(img).save("sheet.pdf", resolution=DPI)
print("sheet.png / sheet.pdf written", img.shape)
