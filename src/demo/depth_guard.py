#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tool-camera depth as a (modest) collision guard for station-to-station transits.

What it does
  * clearance(p_a, p_b): from the CURRENT depth frame, the highest obstacle inside
    the horizontal corridor between two TCP positions → how high the transit
    must fly. Only what the D405 sees right now (7–50 cm range, its FOV).
  * abort(dir): for move_line: True when depth points sit in a box just ahead of
    the TCP along the motion direction → the move stops ("blocked").
What it does NOT do: whole-arm collision checking (elbow, upper arm), memory of
things seen earlier, or re-planning. It protects the tool/gripper on the way.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_SRC, "teleop") not in sys.path:
    sys.path.insert(0, os.path.join(_SRC, "teleop"))
from nero_stream import make_T  # noqa: E402


def cloud_cam(depth, intr, stride=6, z_min=0.07, z_max=0.6):
    """Back-project a depth image (metres) to Nx3 points in the camera frame."""
    d = depth[::stride, ::stride]
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    m = (d > z_min) & (d < z_max) & np.isfinite(d)
    if not m.any():
        return np.zeros((0, 3))
    z = d[m]
    x = (u[m] - intr.cx) / intr.fx * z
    y = (v[m] - intr.cy) / intr.fy * z
    return np.column_stack([x, y, z])


def to_base(points_cam, T_base_cam):
    if len(points_cam) == 0:
        return points_cam
    return points_cam @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]


def corridor_top(points, p_a, p_b, up, radius=0.10):
    """Max height (along `up`, absolute) of points within `radius` (horizontal)
    of the segment p_a→p_b. Returns (height or None, n_points)."""
    if len(points) == 0:
        return None, 0
    u = np.asarray(up, float) / np.linalg.norm(up)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    ab = b - a
    ab_h = ab - u * float(ab @ u)
    L = float(np.linalg.norm(ab_h))
    rel = points - a
    h = rel @ u
    rel_h = rel - np.outer(h, u)
    if L < 1e-6:
        dist = np.linalg.norm(rel_h, axis=1)
    else:
        t = np.clip(rel_h @ ab_h / (L * L), 0.0, 1.0)
        dist = np.linalg.norm(rel_h - np.outer(t, ab_h), axis=1)
    m = dist < radius
    if not m.any():
        return None, 0
    heights = (points[m] @ u)
    # robust top: 98th percentile (ignores a few flying pixels)
    return float(np.percentile(heights, 98)), int(m.sum())


def ahead_blocked(points, p_tcp, dir_move, up, ahead_m=0.10, lateral_m=0.08, below_m=0.10, above_m=0.06,
                  min_points=25):
    """True when enough points sit in the box ahead of the TCP along dir_move."""
    if len(points) == 0:
        return False, 0
    u = np.asarray(up, float) / np.linalg.norm(up)
    d = np.asarray(dir_move, float)
    d = d - u * float(d @ u)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return False, 0
    d /= n
    side = np.cross(u, d)
    rel = points - np.asarray(p_tcp, float)
    fwd, lat, vert = rel @ d, rel @ side, rel @ u
    m = (fwd > 0.0) & (fwd < ahead_m) & (np.abs(lat) < lateral_m) & (vert > -below_m) & (vert < above_m)
    k = int(m.sum())
    return k >= min_points, k


class DepthGuard:
    """Binds the camera worker, the extrinsic and the streamer (for FK).

    No fresh depth = no guarding = the guarded move does NOT run: clearance() returns
    n = -1 and abort_fn() stops the move, both with the reason in last_reason. In the
    distributed setup the depth comes from the Jetson's own newest raw frame
    (worker.latest_cloud_cam), so the guard does not depend on the PC link."""

    def __init__(self, worker, T_tool_cam, streamer, log=print, stride=6, max_age=0.5):
        self.w, self.T_tool_cam, self.s, self.log = worker, np.asarray(T_tool_cam, float), streamer, log
        self.stride, self.max_age = stride, max_age
        self._last_eval = 0.0
        self._last_blocked = False
        self.last_count = 0
        self.last_reason = ""

    def points_base(self):
        """Current depth frame as base-frame points, or None (no/old frame; why in last_reason)."""
        if hasattr(self.w, "latest_cloud_cam"):
            pts_cam, t = self.w.latest_cloud_cam(self.stride)
        else:
            color, depth, tags, t = self.w.latest_frame()
            pts_cam = None if depth is None else cloud_cam(depth, self.w.intrinsics, self.stride)
        age = time.monotonic() - t if t else float("inf")
        if pts_cam is None or age > self.max_age:
            self.last_reason = ("no depth frame" if pts_cam is None else
                                f"newest depth frame is {age:.2f} s old (> {self.max_age:.1f} s)")
            return None
        q = self.s.q_meas if self.s.q_meas is not None else self.s.q_cmd
        R, p = self.s.fk(q)
        T_base_cam = make_T(R, p) @ self.T_tool_cam
        return to_base(pts_cam, T_base_cam)

    def clearance(self, p_a, p_b, radius=0.10):
        """(top or None, n points); n = -1 means NO DEPTH DATA (not 'nothing there')."""
        self._last_blocked, self.last_reason = False, ""        # a new transit starts unblocked
        pts = self.points_base()
        if pts is None:
            return None, -1
        return corridor_top(pts, p_a, p_b, self.s.up, radius)

    def abort_fn(self, dir_move, ahead_m=0.10, every=0.1):
        """Callable for move_line(abort=...): re-evaluates the depth box every `every` s.
        Also stops when the depth stream has gone stale (the guard cannot see)."""
        self._last_eval, self._last_blocked = 0.0, False      # fresh state per leg / direction
        self.last_reason = ""

        def f():
            now = time.monotonic()
            if now - self._last_eval < every:
                return self._last_blocked
            self._last_eval = now
            pts = self.points_base()
            if pts is None:
                if not self._last_blocked:
                    self.log(f"[guard] {self.last_reason} — cannot watch the path, stopping")
                self._last_blocked = True
                return True
            blocked, k = ahead_blocked(pts, self.s.p, dir_move, self.s.up, ahead_m=ahead_m)
            self.last_count = k
            if blocked and not self._last_blocked:
                self.last_reason = f"obstacle: {k} depth points within {ahead_m*1e2:.0f} cm ahead"
                self.log(f"[guard] obstacle {k} pts within {ahead_m*1e2:.0f} cm ahead — stopping")
            self._last_blocked = blocked
            return blocked
        return f
