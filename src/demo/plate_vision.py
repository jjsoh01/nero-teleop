"""Markerless microplate alignment for stationary, tag-referenced pick hovers.

FastSAM proposes an outline in a user-selected hotel slot. Intersect its corner
rays with the horizontal rim plane. No depth samples from clear plastic are used.
"""
from __future__ import annotations

import math
import time

import numpy as np

from nero_stream import exp_rot, log_rot
from visual_align import apply_relative, tcp_correction


class PlateError(ValueError):
    """No usable plate measurement. Do not descend."""


class PlateDetector:
    def __init__(self, model_path, device=None):
        """device: None (ultralytics default), "cpu" or "cuda:0" — a PC without an NVIDIA GPU uses "cpu"."""
        from pathlib import Path
        if not Path(model_path).is_file():
            raise PlateError(f"FastSAM weight file not found: {model_path}")
        from ultralytics import FastSAM
        self.model = FastSAM(model_path)
        self.device = device

    def outline(self, frame, roi):
        """ROI is x,y,w,h in raw D405 pixels. Return four cyclic image corners."""
        import cv2
        h, w = frame.shape[:2]
        x, y, rw, rh = roi
        if min(x, y) < 0 or min(rw, rh) < 12 or x + rw > w or y + rh > h:
            raise PlateError(f"ROI {roi} is outside the {w}x{h} image or too small")
        # A box prompt selects the intended plate among stacked shelves without CLIP.
        result = self.model(frame, bboxes=[x, y, x + rw, y + rh], retina_masks=True, verbose=False,
                            **({"device": self.device} if getattr(self, "device", None) else {}))[0]
        polygons = [] if result.masks is None else result.masks.xy
        if len(polygons) != 1:
            raise PlateError("FastSAM could not isolate one plate")
        contour = np.asarray(polygons[0], dtype=np.float32).reshape(-1, 1, 2)
        if len(contour) < 4:
            raise PlateError("empty or incomplete rim")
        bx, by, bw, bh = cv2.boundingRect(contour)
        intersection = max(0, min(x+rw, bx+bw)-max(x, bx)) * max(0, min(y+rh, by+bh)-max(y, by))
        if intersection / (rw*rh + bw*bh - intersection) < 0.45:
            raise PlateError("mask does not match the selected slot ROI")
        if min(bx, by, w-bx-bw, h-by-bh) < 2:
            raise PlateError("plate clipped by image border")
        # An internal reflection or a short occlusion can make a notch in an
        # otherwise complete edge. Keep the area check against the original mask.
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.01, 0.015, 0.02, 0.03):
            quad = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(quad) == 4 and cv2.isContourConvex(quad):
                area = cv2.contourArea(quad)
                if area > 400 and abs(cv2.contourArea(contour) / area - 1) < 0.09:
                    return quad.reshape(4, 2)
        raise PlateError("full rectangular rim not visible")


def metric_pose(quad, intr, T_tool_cam, tag_xyz, up_tool, rim_mm, size_mm):
    """Plate center and unoriented long axis in TCP coordinates."""
    import cv2
    norm_xy = cv2.undistortPoints(np.asarray(quad, float).reshape(-1, 1, 2),
                                  intr.K, intr.dist).reshape(4, 2)
    R, origin = T_tool_cam[:3, :3], T_tool_cam[:3, 3]
    rays = np.column_stack((norm_xy, np.ones(4))) @ R.T
    denominator = rays @ up_tool
    if np.any(np.abs(denominator) < 0.12):
        raise PlateError("view too shallow for a rim-plane measurement")
    plane_dist = np.dot(R @ tag_xyz, up_tool) + rim_mm / 1000
    depths = plane_dist / denominator
    if not np.all(np.isfinite(depths) & (depths > 0)):
        raise PlateError("invalid rim plane")
    corners = origin + rays * depths[:, None]
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    long = int(np.argmax(lengths[:2]))
    expected = np.roll(np.tile(np.asarray(size_mm, float), 2), long)
    if not np.all(np.abs(1000 * lengths - expected) <= 3.0):
        raise PlateError(f"rim sides {np.round(lengths*1000, 1)} mm inconsistent with {size_mm}")
    axes = edges / lengths[:, None]
    if np.max(np.abs(np.sum(axes * np.roll(axes, -1, axis=0), axis=1))) > 0.09:
        raise PlateError("rim corners inconsistent with a rectangle")
    axis = axes[long] - axes[long+2]
    return corners.mean(axis=0), axis / np.linalg.norm(axis)


def observe(detector, camera, streamer, T_tool_cam, station, settings, after=0.0):
    if detector is None or camera is None or not hasattr(camera, "latest_frame"):
        raise PlateError("plate station needs --camera and --plate-model")
    quad = None
    if getattr(camera, "mode", None) == "remote":
        # distributed (Jetson + PC): tags and rim come from ONE frame grabbed after `after`,
        # both computed on the PC; link loss / timeout raises VisionUnavailable (a RuntimeError)
        tags, quad, _, _ = camera.plate_snapshot(settings["roi"], after=after)
    else:
        frame, _, tags, timestamp = camera.latest_frame()
        if frame is None or timestamp <= after or time.monotonic() - timestamp > 0.4:
            raise PlateError("no fresh D405 frame")
    tag = tags.get(station.anchor.tag_id) if station.anchor else None
    if tag is None:
        raise PlateError("fixed hotel tag missing in the plate frame")
    T = np.asarray(T_tool_cam, float)
    tag_pose = np.asarray(tag.T_cam_tag, float)
    offset = tcp_correction(tag_pose, station.anchor.T_cam_tag, T)
    if np.linalg.norm(offset[:3, 3]) > 0.015 or np.linalg.norm(log_rot(offset[:3, :3])) > math.radians(6):
        raise PlateError("return to the tag-aligned hover first")
    up_tool = streamer.R.T @ streamer.up
    if quad is None:
        quad = detector.outline(frame, settings["roi"])
    return metric_pose(quad, camera.intrinsics, T, tag_pose[:3, 3], up_tool,
                       settings["rim_mm"], settings["size_mm"])


def correction(center, axis, reference, up):
    """Rigid planar motion around the plate center, expressed at the current TCP."""
    taught_axis = np.asarray(reference["axis"], float)
    if axis @ taught_axis < 0:
        axis = -axis
    yaw = math.atan2(up @ np.cross(taught_axis, axis), taught_axis @ axis)
    rot = up * yaw
    delta = center - exp_rot(rot) @ np.asarray(reference["center"], float)
    vertical = float(delta @ up)
    delta -= vertical * up
    if not (np.linalg.norm(delta) <= 0.008 and abs(yaw) <= math.radians(4) and abs(vertical) <= 0.003):
        raise PlateError("plate offset exceeds 8 mm XY, 4 deg yaw, or 3 mm height")
    return delta, rot


def approach(detector, camera, streamer, T_tool_cam, station, speed, log=print):
    """At most one planar correction; verify on a new exposure before relative descent."""
    ref = station.plate_reference
    try:
        for attempt in range(2):
            stopped_at = time.monotonic()
            if not streamer.hold(0.25) <= 0.01:
                raise PlateError("arm has not settled at the hover")
            center, axis = observe(detector, camera, streamer, T_tool_cam, station, ref, after=stopped_at)
            delta, rot = correction(center, axis, ref, streamer.R.T @ streamer.up)
            mm, deg = np.linalg.norm(delta)*1000, math.degrees(np.linalg.norm(rot))
            log(f"[plate] {station.name}: {mm:.2f} mm, {deg:.2f} deg")
            if mm <= 1.0 and deg <= 0.5:
                return apply_relative(streamer, station.T_pre_grasp_np, v=min(speed, 0.01), w=0.1)
            if attempt or not streamer.move_tool(delta, rot, v=0.01, w=0.1):
                raise PlateError("correction rejected or residual too large")
    except (ValueError, RuntimeError, OSError) as exc:
        log(f"[plate] approach stopped: {exc}")
        return False
