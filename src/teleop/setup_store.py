#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One JSON for everything that depends on how the hardware is bolted together.

    src/data/nero_setup.json
    {
      "M_tool_from_mouse": 3x3,   puck (fwd, left, up) -> TCP axes      [key m in the teleop]
      "T_tool_cam":        4x4,   D405 pose in the TCP frame            [key c]
      "tag_size_m":        0.03,
      "imu": {"R_tool_imu": 3x3, "u_ref_imu": 3, "a_up_tool": 3},       [keys k, i]
      "up": 3,                    world up in base_link
      "tcp_xyz", "tcp_rpy":       TCP offset from link7
      "history": [...]            who wrote what, when
    }
Nothing in the code has to be edited: the teleop's calibration keys write
here and every tool loads it. CLI flags still override single values.
"""
from __future__ import annotations

import datetime as _dt
import json
import os

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUP_PATH = os.path.join(_SRC, "data", "nero_setup.json")


def setup_path(arm="nero"):
    return os.path.join(_SRC, "data", f"{arm}_setup.json")


DEFAULTS = {
    # puck fwd = TCP -y, left = TCP +z, up = TCP -x  (level_path YAW_REF pose)
    "M_tool_from_mouse": [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    # camera looking along the tool's down axis, 6 cm off the TCP along +y
    "T_tool_cam": [[0.0, 0.0, 1.0, 0.00], [1.0, 0.0, 0.0, 0.06],
                   [0.0, 1.0, 0.0, 0.00], [0.0, 0.0, 0.0, 1.0]],
    "tag_size_m": 0.024,
    "tag_size_candidates_m": [0.015, 0.024, 0.032],   # auto-identified from the stereo depth (15 mm small, 30 / 40 mm overall prints)
    "imu": None,
    "up": [1.0, 0.0, 0.0],
    "tcp_xyz": [0.0, 0.0, 0.0],
    "tcp_rpy": [0.0, 0.0, 0.0],
    "history": [],
}
# Piper on a table, base +Z up, operator behind the base looking along +X; the
# tool-down flange has x = base -x, y = base +y, z = base -z (joint 6 at 0).
PIPER_DEFAULTS = dict(DEFAULTS, **{
    "M_tool_from_mouse": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],   # fwd=-x left=+y up=-z
    "T_tool_cam": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.05],
                   [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],                  # cam looks along tool +z (down)
    "up": [0.0, 0.0, 1.0],
})
ARM_DEFAULTS = {"nero": DEFAULTS, "piper": PIPER_DEFAULTS, "piper_h": PIPER_DEFAULTS,
                "piper_l": PIPER_DEFAULTS, "piper_x": PIPER_DEFAULTS}


class Setup:
    def __init__(self, path=None, arm="nero"):
        self.arm = arm
        self.path = path or setup_path(arm)
        self.d = json.loads(json.dumps(ARM_DEFAULTS.get(arm, DEFAULTS)))
        self.d["arm"] = arm
        self.loaded = False
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.d.update(json.load(f))
            self.loaded = True

    # -- typed accessors -----------------------------------------------------
    @property
    def M(self):
        return np.asarray(self.d["M_tool_from_mouse"], float)

    @property
    def T_tool_cam(self):
        return np.asarray(self.d["T_tool_cam"], float)

    @property
    def up(self):
        return np.asarray(self.d["up"], float)

    @property
    def tag_size_candidates(self):
        return [float(v) for v in (self.d.get("tag_size_candidates_m") or [])]

    @property
    def tag_sizes(self):
        """{tag id: black-edge size [m]} for tags that differ from tag_size_m."""
        return {int(k): float(v) for k, v in (self.d.get("tag_sizes_m") or {}).items()}

    @property
    def tag_size(self):
        return float(self.d["tag_size_m"])

    def imu_level(self, **kw):
        """ImuLevel from the stored calibration (or an uncalibrated one)."""
        import wt901c  # noqa: WPS433
        imu = self.d.get("imu")
        if not imu:
            return wt901c.ImuLevel(a_up_tool=self.M @ [0.0, 0.0, 1.0], **kw)
        return wt901c.ImuLevel(R_tool_imu=np.array(imu["R_tool_imu"]),
                               u_ref_imu=None if imu.get("u_ref_imu") is None else np.array(imu["u_ref_imu"]),
                               a_up_tool=np.array(imu.get("a_up_tool", (self.M @ [0, 0, 1.0]).tolist())), **kw)

    @property
    def imu_calibrated(self):
        imu = self.d.get("imu")
        return bool(imu and imu.get("u_ref_imu") is not None)

    # -- writers -------------------------------------------------------------
    def was_set(self, key):
        """True when a wizard / user wrote this key (it is not just the default)."""
        return any(h.get("key") == key for h in self.d.get("history", []))

    @property
    def mouse_map_set(self):
        return self.was_set("M_tool_from_mouse")

    def set(self, key, value, note=""):
        if isinstance(value, np.ndarray):
            value = value.tolist()
        self.d[key] = value
        self.d.setdefault("history", []).append(
            dict(t=_dt.datetime.now().isoformat(timespec="seconds"), key=key, note=note))
        self.save()

    def set_imu(self, level, note=""):
        self.set("imu", dict(R_tool_imu=level.R_tool_imu.tolist(),
                             u_ref_imu=None if level.u_ref_imu is None else level.u_ref_imu.tolist(),
                             a_up_tool=level.a_up_tool.tolist()), note)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=2)
        return self.path

    def summary(self):
        imu = self.d.get("imu")
        return (f"setup {self.path} [{self.d.get('arm', '?')}] ({'loaded' if self.loaded else 'defaults'}): "
                f"mouse map {'set' if self.d.get('history') and any(h['key'] == 'M_tool_from_mouse' for h in self.d['history']) else 'default'}, "
                f"camera {'set' if any(h['key'] == 'T_tool_cam' for h in self.d.get('history', [])) else 'default'}, "
                f"imu {'calibrated' if imu and imu.get('u_ref_imu') is not None else ('mount only' if imu else 'none')}, "
                f"tag {self.tag_size*1e3:.0f} mm")
