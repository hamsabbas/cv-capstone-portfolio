"""Draws the ArUco markers used by the AR guide (DICT_4X4_50, ids 0-2)."""
import cv2, numpy as np
from PIL import Image
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for mid in range(3):
    m = cv2.aruco.generateImageMarker(d, mid, 800)
    page = np.full((1000, 1000), 255, np.uint8); page[100:900, 100:900] = m
    cv2.putText(page, f"CSE381 AR marker id={mid}", (260, 960), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA)
    cv2.imwrite(f"marker_{mid}.png", page)
pages = [Image.open(f"marker_{i}.png").convert("RGB") for i in range(3)]
pages[0].save("markers.pdf", save_all=True, append_images=pages[1:], resolution=150)
print("marker_0..2.png and markers.pdf written")
