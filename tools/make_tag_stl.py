#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D-printable AprilTags (36h11) for a two-colour printer (Bambu AMS etc.).

    python tools/make_tag_stl.py --size 30 --ids 1 2 3 --out tags3d/
    python tools/make_tag_stl.py --size 25 --ids 1 --quiet 4 --thick 2 --cell-depth 0.6 --out tags3d/

Writes per tag two STLs in the same coordinates:
    tag_<id>_<size>mm_white.stl   plate + white cells
    tag_<id>_<size>mm_black.stl   black cells
Import both into Bambu Studio as ONE object with multiple parts (select both
files → "yes" to "load as a single object with multiple parts"), assign white
and black PLA, print **face down**: z = 0 is the tag face, so it is as flat as
the build plate. Use a textured plate or matte PLA — a glossy black face
reflects the room into the camera. The bodies are unions of boxes and never
overlap: black cells occupy z ∈ [0, cell_depth], white cells the same, and the
white plate fills z ∈ [cell_depth, thick] above all of them.

"size" is the edge of the black border square (8 cells for 36h11) — that is the
number you give the teleop as tag size. The quiet zone (white margin) is
`--quiet` mm on each side; keep ≥ 1 cell. To embed tags straight into the bed
plate CAD, import the *_black.stl into Fusion and cut it from the top face
(then the top face itself must be white/light PLA).
"""
import argparse
import os
import struct

import cv2
import numpy as np


def box_tris(x0, y0, z0, x1, y1, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return [v[list(t)] for t in f]


def write_stl(path, tris):
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80)
        fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1.0)
            fh.write(struct.pack("<3f", *n))
            for p in t:
                fh.write(struct.pack("<3f", *p))
            fh.write(b"\0\0")


def make(tag_id, size_mm, quiet_mm, thick, depth, out_dir):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    n = 8                                             # 36h11: 6 data cells + 1 black border cell each side
    img = cv2.aruco.generateImageMarker(dic, tag_id, n)   # n x n image, one pixel per cell (0 = black)
    cell = size_mm / n
    plate = size_mm + 2 * quiet_mm
    white, black = [], []
    white += box_tris(0, 0, depth, plate, plate, thick)             # plate above the cell layer
    # quiet zone (white) in the cell layer: four strips
    white += box_tris(0, 0, 0, plate, quiet_mm, depth)
    white += box_tris(0, plate - quiet_mm, 0, plate, plate, depth)
    white += box_tris(0, quiet_mm, 0, quiet_mm, plate - quiet_mm, depth)
    white += box_tris(plate - quiet_mm, quiet_mm, 0, plate, plate - quiet_mm, depth)
    for r in range(n):                                # image row 0 = top of the tag → high y
        for c in range(n):
            x0 = quiet_mm + c * cell
            y0 = quiet_mm + (n - 1 - r) * cell
            (black if img[r, c] == 0 else white).append(None)
            (black if img[r, c] == 0 else white).pop()
            tris = box_tris(x0, y0, 0, x0 + cell, y0 + cell, depth)
            (black if img[r, c] == 0 else white).extend(tris)
    # the face at z=0 is seen from below when printed face down; when viewed from the
    # front (+z looking down -z) the tag reads mirrored unless we mirror x here:
    for lst in (white, black):
        for t in lst:
            t[:, 0] = plate - t[:, 0]
            t[[1, 2]] = t[[2, 1]]                      # keep outward normals after mirroring
    base = os.path.join(out_dir, f"tag_{tag_id}_{int(round(size_mm))}mm")
    write_stl(base + "_white.stl", white)
    write_stl(base + "_black.stl", black)
    return base, cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=30.0, help="black border edge [mm] = tag size for the teleop")
    ap.add_argument("--ids", type=int, nargs="+", default=[1])
    ap.add_argument("--quiet", type=float, default=5.0, help="white margin [mm] per side (>= 1 cell)")
    ap.add_argument("--thick", type=float, default=2.0, help="plate thickness [mm]")
    ap.add_argument("--cell-depth", type=float, default=0.6, help="colour layer thickness [mm] (3 layers of 0.2)")
    ap.add_argument("--out", default="tags3d")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for tid in a.ids:
        base, cell = make(tid, a.size, a.quiet, a.thick, a.cell_depth, a.out)
        print(f"{base}_[white|black].stl  cell {cell:.2f} mm, plate {a.size + 2*a.quiet:.0f} mm, "
              f"print face down")


if __name__ == "__main__":
    main()
