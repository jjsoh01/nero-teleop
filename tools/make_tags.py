#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Print-ready AprilTag (36h11) sheet for the stations.

    python tools/make_tags.py --size 30 --ids 0 1 2 3 4 5 --out tags_30mm.png
    python tools/make_tags.py --size 40 --ids 0 1 2 3 --out tags_40mm.pdf

Prints at 300 dpi. Print at 100 % scale (no "fit to page") and check the
100 mm bar with a ruler; the edge length of the BLACK square is the tag size
you pass to the teleop (--tag-size or nero_setup.json "tag_size_m").
Mount each tag flat on the station (nest / rack) where the tool camera will
see it from 10-25 cm; glue it on something rigid — a curled tag is a bad pose.
"""
import argparse

import cv2
import numpy as np

DPI = 300
MM = DPI / 25.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=30.0, help="tag edge [mm] (black border included)")
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--out", default="tags.png", help=".png or .pdf")
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()

    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag_px = int(round(a.size * MM))
    cell = int(round((a.size + 25) * MM))          # white margin ≥ 1 tag width around each tag
    rows = (len(a.ids) + a.cols - 1) // a.cols
    W, H = a.cols * cell, rows * cell + int(30 * MM)
    sheet = np.full((H, W), 255, np.uint8)
    for k, tid in enumerate(a.ids):
        r, c = divmod(k, a.cols)
        img = cv2.aruco.generateImageMarker(dic, tid, tag_px)
        y0 = r * cell + (cell - tag_px) // 2
        x0 = c * cell + (cell - tag_px) // 2
        sheet[y0:y0 + tag_px, x0:x0 + tag_px] = img
        cv2.putText(sheet, f"id {tid}  {a.size:.0f} mm", (x0, y0 + tag_px + int(6 * MM)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA)
    # 100 mm scale bar
    y = H - int(15 * MM)
    x0 = int(10 * MM)
    cv2.line(sheet, (x0, y), (x0 + int(100 * MM), y), 0, 6)
    for x in (x0, x0 + int(100 * MM)):
        cv2.line(sheet, (x, y - int(4 * MM)), (x, y + int(4 * MM)), 0, 6)
    cv2.putText(sheet, "100 mm  (print at 100 %, 300 dpi)", (x0, y - int(6 * MM)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA)
    if a.out.lower().endswith(".pdf"):
        from PIL import Image  # noqa: WPS433
        Image.fromarray(sheet).save(a.out, "PDF", resolution=DPI)
    else:
        cv2.imwrite(a.out, sheet)
    print(f"{a.out}: {len(a.ids)} tags, {a.size:.0f} mm, {W}x{H} px @ {DPI} dpi")


if __name__ == "__main__":
    main()
