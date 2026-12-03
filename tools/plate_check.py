#!/usr/bin/env python3
"""Preview the same plate detector on a photo or D405 snapshot, without connecting to CAN."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "demo"), str(SRC / "teleop")]
from plate_vision import PlateDetector, PlateError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="path to FastSAM-s.pt or FastSAM-x.pt")
    parser.add_argument("--image", help="read this image instead of the D405")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--output", help="save the overlay instead of displaying it")
    args = parser.parse_args()
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            parser.error(f"cannot read {args.image}")
    else:
        from vision_d405 import D405Camera
        cam = D405Camera()
        try:
            frame, _ = cam.frames()
        finally:
            cam.close()
    detector = PlateDetector(args.model)
    roi = args.roi or tuple(map(int, cv2.selectROI("Select full plate in raw image", frame)))
    if not args.roi:
        cv2.destroyAllWindows()
    print("--plate-roi", *roi)
    try:
        quad = detector.outline(frame, roi)
    except PlateError as exc:
        raise SystemExit(f"plate rejected: {exc}") from exc
    # Intersection of diagonals projects the midpoint even for oblique views.
    homogeneous = np.column_stack((quad, np.ones(4)))
    center = np.cross(np.cross(homogeneous[0], homogeneous[2]),
                      np.cross(homogeneous[1], homogeneous[3]))
    center = np.rint(center[:2] / center[2]).astype(int)
    cv2.polylines(frame, [np.rint(quad).astype(int)], True, (0, 255, 0), 2)
    cv2.drawMarker(frame, tuple(center), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    print(f"rim center (pixels): {tuple(map(int, center))}")
    if args.output:
        if not cv2.imwrite(args.output, frame):
            raise SystemExit(f"could not write {args.output}")
    else:
        cv2.imshow("Detected rim", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
