#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stations: taught poses for the pick-and-place demo, saved from the teleop.

A station is a TCP pose the arm goes to (approximately — the joints have
backlash, so what is stored is 'where the arm thought it was'), plus the
things that make the final approach exact:

    q, p, R        joints + TCP pose at teach time (from the streamer)
    anchor         the AprilTag the D405 saw at teach time:
                       tag_id, tag_size_m, T_cam_tag (4x4)
                   At run time the arm is moved until the camera sees the tag
                   at the SAME relative pose → the TCP is back where it was
                   taught, independent of FK errors (teach-by-showing; see
                   visual_align.py).
    approach       relative TCP motion from this (aligned) pose to the grasp /
                   release pose, expressed in THIS station's tool frame:
                   T_pre_grasp (4x4). Taught by driving down with the puck and
                   pressing the approach key.
    locked         whether roll/pitch were locked when taught (replayed the same)

Files: src/data/stations/<name>.json. A recipe (run_demo.py) strings stations
together with gripper actions.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass, field, fields, asdict

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_DIR = os.path.join(_SRC, "data", "stations")
CURRENT_TAG_SIZE = None          # callable(tag_id) -> current size [m]; set by the teleop / demo for load-time checks


@dataclass
class Anchor:
    tag_id: int
    tag_size_m: float
    T_cam_tag: list                       # 4x4 nested list
    reproj_err_px: float = 0.0


@dataclass
class Station:
    name: str
    q: list
    p: list
    R: list                               # 3x3 nested list
    locked: bool = True
    anchor: Anchor | None = None          # primary (nearest) tag at teach time
    anchors: list | None = None           # every tag seen at teach time (incl. the primary); any may be used to align
    anchors_grasp: list | None = None     # tags as seen FROM THE GRASP POSE (camera still sees them inserted) → servo descent
    T_pre_grasp: list | None = None       # 4x4 in the station's tool frame
    note: str = ""
    saved_at: str = field(default_factory=lambda: _dt.datetime.now().isoformat(timespec="seconds"))

    plate_reference: dict | None = None     # measured at a markerless plate pick hover
    rail: str | None = None                 # rail sensor ("SW1".."SW4") the rail stood at when taught; None = no rail

    # -- numpy views ---------------------------------------------------------
    @property
    def q_np(self):
        return np.asarray(self.q, float)

    @property
    def p_np(self):
        return np.asarray(self.p, float)

    @property
    def R_np(self):
        return np.asarray(self.R, float)

    @property
    def T_cam_tag_np(self):
        return None if self.anchor is None else np.asarray(self.anchor.T_cam_tag, float)

    @property
    def T_pre_grasp_np(self):
        return None if self.T_pre_grasp is None else np.asarray(self.T_pre_grasp, float)

    # -- io ------------------------------------------------------------------
    def save(self, directory=STATIONS_DIR):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.name}.json")
        d = asdict(self)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, name, directory=STATIONS_DIR):
        path = name if name.endswith(".json") else os.path.join(directory, f"{name}.json")
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("anchor") is not None:
            d["anchor"] = Anchor(**d["anchor"])
        if d.get("anchors"):
            d["anchors"] = [Anchor(**x) for x in d["anchors"]]
        if d.get("anchors_grasp"):
            d["anchors_grasp"] = [Anchor(**x) for x in d["anchors_grasp"]]
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}     # ignore keys from removed features (e.g. object_edge, nest)
        st = cls(**d)
        st.check_tag_sizes()
        return st

    def check_tag_sizes(self, log=print):
        """Warn when this station was taught with a tag size that differs from the
        current setup (CURRENT_TAG_SIZE, set by the teleop/demo): its tag snapshot
        then describes a different distance and the station must be re-taught."""
        if CURRENT_TAG_SIZE is None:
            return True
        bad = []
        for a in self.all_anchors:
            now = CURRENT_TAG_SIZE(a.tag_id)
            if now is not None and abs(float(a.tag_size_m) - float(now)) > 5e-4:
                bad.append(f"tag {a.tag_id}: taught {a.tag_size_m*1e3:.1f} mm, setup now {now*1e3:.1f} mm")
        if bad:
            log(f"[station] WARNING {self.name}: tag_size_m changed — re-teach it ({'; '.join(bad)})")
        return not bad

    @property
    def grasp_view(self):
        """A station-like view of this station whose anchors are the GRASP-pose snapshots
        (for visual_align.align / station_correction at the inserted pose), or None."""
        if not self.anchors_grasp:
            return None
        from types import SimpleNamespace  # noqa: WPS433
        from nero_stream import make_T  # noqa: WPS433
        T_g = make_T(self.R_np, self.p_np) @ (self.T_pre_grasp_np if self.T_pre_grasp is not None else np.eye(4))
        return SimpleNamespace(name=self.name + "@grasp", anchor=self.anchors_grasp[0], anchors=self.anchors_grasp,
                               all_anchors=list(self.anchors_grasp), locked=self.locked,
                               T_cam_tag_np=np.asarray(self.anchors_grasp[0].T_cam_tag, float),
                               p_np=T_g[:3, 3].copy(), R_np=T_g[:3, :3].copy())

    @property
    def all_anchors(self):
        """Primary first, then the others (deduplicated by tag id)."""
        out, seen = [], set()
        for a in ([self.anchor] if self.anchor is not None else []) + list(self.anchors or []):
            if a.tag_id not in seen:
                out.append(a)
                seen.add(a.tag_id)
        return out


def path_file(name_from, name_to, directory=STATIONS_DIR):
    return os.path.join(directory, f"path_{name_from}_to_{name_to}.json")


def save_path(name_from, name_to, t, q, note="", directory=STATIONS_DIR, rail0=None, rail_events=None):
    """Recorded joint trajectory (times [s] from 0, joints [rad]) between two stations.
    rail0 / rail_events: the rail at the start and its moves during the drive (see rail_path.py)."""
    os.makedirs(directory, exist_ok=True)
    d = dict(name_from=name_from, name_to=name_to, t=[float(x) for x in t],
             q=np.asarray(q, float).round(5).tolist(), note=note,
             saved_at=_dt.datetime.now().isoformat(timespec="seconds"))
    if rail0 is not None or rail_events:
        import rail_path  # noqa: WPS433
        d["rail0"] = rail0
        d["rail_events"] = rail_path.finalize(rail_events or [], len(d["q"]))
    p = path_file(name_from, name_to, directory)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return p


def load_path(name_from, name_to, directory=STATIONS_DIR):
    p = path_file(name_from, name_to, directory)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    d["t"], d["q"] = np.asarray(d["t"], float), np.asarray(d["q"], float)
    return d


def load_path_any(name_from, name_to, directory=STATIONS_DIR):
    """The recorded drive name_from → name_to, or the drive name_to → name_from played backwards
    (place → pick uses the taught pick → place route in reverse). Returns (rec, reversed) or (None, False)."""
    rec = load_path(name_from, name_to, directory)
    if rec is not None:
        return rec, False
    back = load_path(name_to, name_from, directory)
    if back is None:
        return None, False
    rec = dict(back)
    rec["q"] = np.asarray(back["q"], float)[::-1].copy()
    rec["t"] = (back["t"][-1] - np.asarray(back["t"], float))[::-1].copy()
    if back.get("rail_events") or back.get("rail0") is not None:
        import rail_path  # noqa: WPS433
        rec["rail_events"], rec["rail0"] = rail_path.reverse(back.get("rail_events") or [], len(rec["q"]), back.get("rail0"))
    rec["note"] = f"reverse of {name_to} → {name_from}"
    return rec, True


def rail_at_samples(rec):
    """Rail position the drive expects at each sample if it started there (as rail_path.trim counts it);
    None while a recorded rail move is running. None overall when the drive has no rail record."""
    if rec.get("rail0") is None and not rec.get("rail_events"):
        return None
    n = len(rec["q"])
    pos = [rec.get("rail0")] * n
    for e in sorted(rec.get("rail_events") or [], key=lambda e: e["i_s"]):
        i_s, i_d = max(int(e["i_s"]), 0), int(e["i_d"])
        for i in range(i_s, n):
            pos[i] = e["to"]
        for i in range(i_s, min(i_d + 1, n)):
            pos[i] = None                                        # mid-move: no start point here
    return pos


def trim_path_to_start(rec, q_now, min_skip_rad=0.05, rail_now=None, fk=None, branch_rad=0.0873):
    """Start a recorded drive at the sample closest to where the arm IS. After w at the mid point the
    arm stands in the middle of pick → place; replaying the whole (reversed) route would first drive
    back to the place hover. Returns (rec, skipped_s): untouched when the nearest sample is the first
    one or the start is already within min_skip_rad.
    rail_now: only samples taken with the rail where it is now count (2026-12-11: the arm at pick_34 on
    SW1 looked like the place_27 end on SW4 in joints, and the replay skipped the whole route).
    fk(q) -> (R, p): when no sample is within branch_rad of the arm in joints (the arm holds the TCP with
    another elbow than the recording, 7-DoF), the nearest sample is picked by TCP position instead."""
    q = np.asarray(rec["q"], float)
    q_now = np.asarray(q_now, float)
    if len(q) < 3 or float(np.abs(q[0] - q_now).max()) < min_skip_rad:
        return rec, 0.0
    err = np.abs(q - q_now).max(axis=1)
    pos = rail_at_samples(rec) if rail_now is not None else None
    if pos is not None:
        ok = np.array([p == rail_now for p in pos])
        if not ok.any():
            return rec, 0.0                                      # rail elsewhere: play it all (rail first)
        err = np.where(ok, err, np.inf)
    k = int(np.argmin(err))
    if fk is not None and float(err[k]) > branch_rad:
        # only when the TOOL really is on the route (within 30 mm): then it is the same spot held with another
        # elbow; an arm that is simply elsewhere keeps the joint-nearest sample (2026-12-18: TCP-nearest picked a
        # sample 110 deg away in joints after the rail had been moved by hand → a joint swing)
        p_now = fk(q_now)[1]
        d = np.array([np.linalg.norm(fk(qi)[1] - p_now) if np.isfinite(e) else np.inf for qi, e in zip(q, err)])
        if float(d.min()) < 0.03:
            k = int(np.argmin(d))
    if k == 0:
        return rec, 0.0
    out = dict(rec)
    out["q"] = q[k:].copy()
    out["t"] = (np.asarray(rec["t"], float)[k:] - rec["t"][k]).copy()
    if rec.get("rail_events") or rec.get("rail0") is not None:
        import rail_path  # noqa: WPS433
        out["rail_events"], out["rail0"] = rail_path.trim(rec.get("rail_events") or [], rec.get("rail0"), k)
    return out, float(rec["t"][k] - rec["t"][0])


def list_paths(directory=STATIONS_DIR):
    if not os.path.isdir(directory):
        return []
    return sorted(f[5:-5] for f in os.listdir(directory) if f.startswith("path_") and f.endswith(".json"))


def list_stations(directory=STATIONS_DIR):
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-5] for f in os.listdir(directory)
                  if f.endswith(".json") and f.split("_")[0] in ("st", "pick", "place"))


RECIPES_DIR = os.path.join(_SRC, "data", "recipes")


def station_files(name, directory=STATIONS_DIR, recipes_dir=RECIPES_DIR):
    """The station file plus every recorded path and recipe that names it (pick_2 never matches pick_25)."""
    out = []
    own = os.path.join(directory, f"{name}.json")
    if os.path.isfile(own):
        out.append(own)
    if os.path.isdir(directory):
        for f in sorted(os.listdir(directory)):
            if f.startswith("path_") and f.endswith(".json"):
                stem = f[5:-5]
                if stem.startswith(f"{name}_to_") or stem.endswith(f"_to_{name}"):
                    out.append(os.path.join(directory, f))
    if os.path.isdir(recipes_dir):
        for f in sorted(os.listdir(recipes_dir)):
            if f.endswith(".json") and (f[:-5].startswith(f"{name}_") or f[:-5].endswith(f"_{name}")):
                out.append(os.path.join(recipes_dir, f))
    return out


def trash_station(name, directory=STATIONS_DIR, recipes_dir=RECIPES_DIR):
    """'Delete' a taught station: move it and its paths / recipes into deleted_<time>/ next to them
    (list_stations no longer sees them; move them back to restore). → list of (from, to)."""
    if not name or "/" in name or name.startswith(".") or name.split("_")[0] not in ("st", "pick", "place"):
        raise ValueError(f"not a station name: {name!r}")
    files = station_files(name, directory, recipes_dir)
    if not files or not files[0].endswith(f"{os.sep}{name}.json"):
        raise FileNotFoundError(f"no station {name}")
    tag = "deleted_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    moved = []
    for src in files:
        dst_dir = os.path.join(os.path.dirname(src), tag)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))
        os.replace(src, dst)
        moved.append((src, dst))
    return moved


def make_station(name, q, p, R, locked=True, detection=None, note="", detections=None, detections_grasp=None):
    """detection: (tag_id, tag_size_m, T_cam_tag, reproj_err) or None — the primary tag.
    detections: list of such tuples for every tag in view (the primary may be among them).
    detections_grasp: the same, as seen from the GRASP pose (enables the camera-guided descent)."""
    mk = lambda d: Anchor(int(d[0]), float(d[1]), np.asarray(d[2], float).tolist(), float(d[3]))  # noqa: E731
    anchor = mk(detection) if detection is not None else None
    anchors = [mk(d) for d in (detections or [])] or None
    anchors_grasp = [mk(d) for d in (detections_grasp or [])] or None
    return Station(name=name, q=list(map(float, q)), p=list(map(float, p)),
                   R=np.asarray(R, float).tolist(), locked=bool(locked),
                   anchor=anchor, anchors=anchors, anchors_grasp=anchors_grasp, note=note)


def set_approach(station: Station, p_grasp, R_grasp):
    """Store the grasp pose relative to the station pose (tool frame)."""
    from nero_stream import make_T, inv_T  # noqa: WPS433
    T_base_pre = make_T(station.R_np, station.p_np)
    T_base_grasp = make_T(np.asarray(R_grasp, float), np.asarray(p_grasp, float))
    station.T_pre_grasp = (inv_T(T_base_pre) @ T_base_grasp).tolist()
    return station
