#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live AprilTag check with the D405 — no arm needed.

    python tools/tag_check.py                     # ~5 Hz: id, position [mm], distance, reprojection error
    python tools/tag_check.py --tag-size 0.04     # printed tag edge in metres (default: setup file / 0.03)
    python tools/tag_check.py --save shot.png     # also save the current colour frame with detections drawn
    python tools/tag_check.py --once              # one reading, then exit

A good detection: reproj < 0.5 px, position stable to < 0.5 mm at 10-25 cm.
If ids are seen but the distance is wrong, --tag-size does not match the print.
"""
import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
for d in ("teleop", "demo"):
    sys.path.insert(0, os.path.join(_SRC, d))
import vision_d405 as vd  # noqa: E402
from setup_store import Setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="nero")
    ap.add_argument("--tag-size", type=float, default=None)
    ap.add_argument("--tag-black", default=None, metavar="ID:MM,...",
                    help="per-tag size, edge of the BLACK square in mm, e.g. 12:24.2,13:30")
    ap.add_argument("--tag-overall", default=None, metavar="ID:MM,...",
                    help="per-tag size given as the OVERALL printed size incl. the white border, e.g. 12:30.2 "
                         "(black edge = overall x 8/(8+2*quiet modules))")
    ap.add_argument("--quiet-modules", type=int, default=1, help="white border width in modules for --tag-overall (default 1)")
    ap.add_argument("--tag-candidates", default=None, metavar="MM,MM", help="possible BLACK-edge sizes; each tag's size is identified from the stereo depth (default: setup, 24,32)")
    ap.add_argument("--tag-overall-candidates", default=None, metavar="MM,MM", help="possible OVERALL sizes incl. the white border, e.g. 30,40")
    ap.add_argument("--save-tag-sizes", action="store_true", help="store the per-tag sizes in the setup file")
    ap.add_argument("--save", default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--view", action="store_true", help="live window with the detections drawn")
    ap.add_argument("--view-rotate", type=int, default=180, choices=[0, 90, 180, 270], help="rotate the window (display only)")
    a = ap.parse_args()
    setup = Setup(arm=a.arm)
    tag_size = a.tag_size if a.tag_size is not None else setup.tag_size
    tag_sizes = dict(setup.tag_sizes)
    tag_sizes.update(vd.parse_tag_sizes(a.tag_black, a.tag_overall, a.quiet_modules))
    if a.save_tag_sizes and tag_sizes:
        setup.set("tag_sizes_m", {str(k): v for k, v in tag_sizes.items()}, "per-tag sizes (CLI)")
        print(f"[tags] per-tag sizes saved → {setup.path}")
    cands = vd.parse_candidates(a.tag_candidates, a.tag_overall_candidates, a.quiet_modules) or setup.tag_size_candidates
    if a.save_tag_sizes and (a.tag_candidates or a.tag_overall_candidates):
        setup.set("tag_size_candidates_m", cands, "tag size candidates (CLI)")
    tag_size_map = dict(tag_sizes, default=tag_size, candidates=cands)
    size = tag_size
    cam = vd.D405Camera()
    det = vd.TagDetector(cam.intrinsics(), tag_size_map)
    intr = cam.intrinsics()
    worker = vd.CameraWorker(cam, det, view=a.view, rotate=a.view_rotate) if a.view else None
    print(f"D405 {intr.width}x{intr.height}  fx {intr.fx:.0f}  tag sizes: {det.describe()}  (Ctrl-C to stop)")
    hist = {}
    try:
        while True:
            if worker is not None:
                tags = worker.detect()
                color = worker._frame
            else:
                color, depth = cam.frames()
                tags = det.detect(color, depth)
            t = time.strftime("%H:%M:%S")
            if not tags:
                print(f"\r{t}  no tag                                                            ", end="")
            else:
                parts = []
                for tid, d in sorted(tags.items()):
                    p = d.T_cam_tag[:3, 3] * 1e3
                    hist.setdefault(tid, []).append(p)
                    hist[tid] = hist[tid][-20:]
                    jitter = np.std(hist[tid], axis=0).max() if len(hist[tid]) > 3 else float("nan")
                    parts.append(f"id {tid}: x{p[0]:+6.1f} y{p[1]:+6.1f} z{p[2]:+6.1f} mm "
                                 f"dist {np.linalg.norm(p):5.1f}{'' if d.depth_m is None else f' (stereo {d.depth_m*1e3:.0f})'} "
                                 f"{d.tag_px:.0f}px "
                                 f"reproj {d.reproj_err_px:.2f}px jitter {jitter:.2f}mm")
                print(f"\r{t}  " + " | ".join(parts) + "   ", end="")
            if a.save:
                import cv2  # noqa: WPS433
                img = color.copy()
                for tid, d in tags.items():
                    c = tuple(int(v) for v in d.center_px)
                    cv2.circle(img, c, 6, (0, 255, 0), 2)
                    cv2.putText(img, f"id {tid} {d.T_cam_tag[2,3]*1e3:.0f}mm", (c[0] + 8, c[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imwrite(a.save, img)
            if a.once:
                print()
                break
            time.sleep(0.15)
    except KeyboardInterrupt:
        print()
    finally:
        (worker.close() if worker is not None else cam.close())


if __name__ == "__main__":
    main()
