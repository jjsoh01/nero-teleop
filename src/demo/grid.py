#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rack / bed grids: teach ONE nest, derive the other 23.

A grid is defined by three taught stations on the same bed plate:
    origin   the taught nest (pose, tag snapshot, approach) — e.g. slot 1
    col_ref  the next nest along a row   — e.g. slot 2   (gives the column axis + pitch)
    row_ref  the next nest along a column — e.g. slot 7 (gives the row axis + pitch)
and the numbering: slot n → col (n-1) % cols, row (n-1) // cols  (1-based, row-major,
slot 1 bottom-left as on the bed plate drawing).

Every nest of the plate has its own AprilTag at the SAME position relative to
the nest (they are in the CAD), with id = tag_base + slot. So the camera view
taught at the origin nest is exactly what the camera must see at nest n, just
with tag id n: the derived station reuses the origin's T_cam_tag and approach,
only the pose and the tag id change. Alignment therefore stays local (the tag
is next to the nest) and does not inherit the extrinsic error over long shifts.

Recipe:
    {"grid": "rack", "origin": "st_01", "col_ref": "st_02", "row_ref": "st_07",
     "cols": 6, "rows": 4, "tag_base": 0,  "pitch": [0.139, 0.096]}      # pitch optional: measured from the refs
    {"goto": "rack", "slot": 10}, {"align": "rack", "slot": 10}, {"approach": "rack", "slot": 10}, …
"""
from __future__ import annotations

import copy

import numpy as np

import stations as stn


class Grid:
    def __init__(self, name, origin: stn.Station, col_ref: stn.Station, row_ref: stn.Station,
                 cols=6, rows=4, tag_base=0, origin_slot=1, pitch=None, log=print):
        self.name, self.cols, self.rows, self.tag_base = name, cols, rows, tag_base
        self.origin, self.origin_slot = origin, origin_slot
        dc = col_ref.p_np - origin.p_np
        dr = row_ref.p_np - origin.p_np
        self.pitch_meas = (float(np.linalg.norm(dc)), float(np.linalg.norm(dr)))
        self.ax = dc / np.linalg.norm(dc)                       # base-frame column direction
        self.ay = dr / np.linalg.norm(dr)                       # base-frame row direction
        self.pitch = tuple(pitch) if pitch is not None else self.pitch_meas
        ang = np.degrees(np.arccos(abs(float(self.ax @ self.ay))))
        log(f"[grid] {name}: pitch measured {self.pitch_meas[0]*1e3:.1f} x {self.pitch_meas[1]*1e3:.1f} mm, "
            f"using {self.pitch[0]*1e3:.1f} x {self.pitch[1]*1e3:.1f}; axes {90-ang:+.1f} deg from orthogonal")
        if abs(90 - ang) > 3:
            log("[grid] WARNING: column/row references are not perpendicular — re-teach them")
        self._cache = {}

    def rc(self, slot):
        if not 1 <= slot <= self.cols * self.rows:
            raise ValueError(f"slot {slot} outside 1..{self.cols*self.rows}")
        return (slot - 1) // self.cols, (slot - 1) % self.cols

    def station(self, slot) -> stn.Station:
        """Derived station for slot n (origin's snapshot + approach, shifted pose, own tag id)."""
        if slot in self._cache:
            return self._cache[slot]
        r0, c0 = self.rc(self.origin_slot)
        r, c = self.rc(slot)
        shift = (c - c0) * self.pitch[0] * self.ax + (r - r0) * self.pitch[1] * self.ay
        st = copy.deepcopy(self.origin)                       # keeps the origin's approach
        st.name = f"{self.name}[{slot}]"
        st.p = (self.origin.p_np + shift).tolist()
        st.q = None                                             # no joint solution: Cartesian goto
        if st.anchor is not None:
            st.anchor.tag_id = int(self.tag_base + slot)
        self._cache[slot] = st
        return st
