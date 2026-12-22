#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pick-and-place demo runner: taught stations + camera alignment + IMU leveling.

Flow per station (recipe JSON, see below):
    goto      joint-space (default) or Cartesian move to the taught pose — the
              arm arrives roughly (backlash, sag)
    align     servo until the D405 sees the station's AprilTag exactly as it
              was taught (visual_align) — removes the FK error
    approach  replay the taught relative grasp / release motion (tool frame)
    gripper   open / close
    retreat   inverse of approach
With --imu the roll/pitch lock is closed-loop on the IMU for every station
that was taught in LOCK mode (liquid stays level even though FK is off).

Recipe (src/data/recipes/<name>.json):
    {"steps": [
      {"goto": "st_01"}, {"align": "st_01"}, {"approach": "st_01"},
      {"gripper": "close"}, {"retreat": "st_01"},
      {"goto": "st_02", "mode": "cartesian"}, {"align": "st_02"},
      {"approach": "st_02"}, {"gripper": "open"}, {"retreat": "st_02"},
      {"goto": "st_00"}
    ]}
Optional per-step keys: speed (qdot rad/s or m/s), gain, tol_mm, tol_deg,
max_iters, wait (s).
Rail (--rail-listen HOST:PORT with tools/rail_pc.py on the PC, or --rail-port auto):
    {"rail": "sw2"}            move the rail to photo sensor 2 and wait for it (timeout 75 s)
    {"rail": "d,3"}            timed move (position becomes unknown)
The arm rides on the rail: a "return" replays the rail moves recorded inside the drive at the
taught points (rail_path.py); without a recorded drive the rail goes to the station's sensor
first, arm still.

Run
    python src/demo/run_demo.py --recipe src/data/recipes/demo1.json --step        # confirm each step
    python src/demo/run_demo.py --recipe ... --imu /dev/ttyUSB0 --camera --gripper --yes
    python src/demo/run_demo.py --recipe ... --dry-run    # fake arm with backlash, fake camera/IMU
Teach the stations with spacemouse_teleop.py first (t = station, a = approach).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _d in (_HERE, os.path.join(_SRC, "teleop"), os.path.join(_SRC, "orientation_constrained_nero_ctrl"),
           os.path.join(_SRC, "nero_ctrl")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import stations as stn  # noqa: E402
import grid as gridmod  # noqa: E402
import visual_align as va  # noqa: E402
import wt901c  # noqa: E402
from nero_stream import NeroStreamer, StreamConfig, FakeRobot, make_T, inv_T, log_rot  # noqa: E402
import arm_models  # noqa: E402

RECIPES_DIR = os.path.join(_SRC, "data", "recipes")
REPORTS_DIR = os.path.join(_SRC, "data", "reports")


class Demo:
    def __init__(self, streamer: NeroStreamer, detect=None, T_tool_cam=None, gripper=None,
                 level_ctrl=None, imu=None, confirm=None, log=print, stations_dir=None, imu_mode="continuous"):
        self.s, self.detect, self.gripper = streamer, detect, gripper
        self.stations_dir = stations_dir or stn.STATIONS_DIR
        self.T_tool_cam = T_tool_cam
        self.level_ctrl, self.imu = level_ctrl, imu
        self.imu_mode = imu_mode                  # "continuous" | "checkpoint" (no automatic leveling; stations use the camera)
        self.confirm = confirm or (lambda msg: True)
        self.log = log
        self.plate_detector = self.plate_camera = None
        self.stations = {}
        self.grids = {}
        self.report = []
        self.pre_back, self.pre_up = 0.0, 0.0                     # "return" step pre-pose (tool frame)
        self.fwd_tool, self.up_tool = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        self.transit_m, self.depth_guard = None, None               # over-the-top transit height; depth guard
        self.replay_speed = 3.0                                     # recorded drive replay (path_<a>_to_<b>.json)
        self.replay_smooth, self.replay_tol_m, self.replay_qdot, self.replay_qddot = True, 0.015, 2.0, 4.0
        self.rail_arm_fast = True
        self.replay_ease_s = 0.8
        self.rail_arm_paced = False
        self.du_v = 0.02                                            # d / u [m/s] (--du-speed)
        self.replay_slow_m, self.replay_slow_v = 0.05, 0.030   # first / last 50 mm of a drive as driven, <= 30 mm/s
        self.replay_fit = True                        # fit those ends onto the arm / the (re-taught) station
        self._at_station = None                                     # where the arm last arrived (for path lookup)
        self.rail = None                                            # rail_remote.RailRemote / RailLocal

    # ---- rail ------------------------------------------------------------------
    def rail_move(self, target, timeout=None):
        if self.rail is None:
            self.log(f"[demo] rail step {target!r} but no rail (--rail-listen / --rail-port)")
            return False
        import rail_remote as rr  # noqa: WPS433
        ok, msg = self.rail.goto(target, idle=self.s.hold, timeout=float(timeout or rr.MOVE_TIMEOUT_S))
        self.log(f"[demo] rail: {msg}")
        return ok

    def _rail_to(self, st):
        """The arm rides on the rail: rail to the station's sensor with the arm still."""
        need = getattr(st, "rail", None)
        if need is None or (self.rail is not None and self.rail.pos == need):
            return True
        if self.rail is None:
            self.log(f"[demo] {st.name} was taught with the rail at {need} — no rail connected; stopping")
            return False
        self.log(f"[demo] rail to {need} for {st.name} (arm holds)")
        ok, msg = self.rail.goto(need, idle=self.s.hold)
        self.log(f"[demo] rail {'at ' + need if ok else 'FAILED: ' + msg}")
        return ok

    def station(self, name, slot=None):
        if name in self.grids:
            if slot is None:
                raise ValueError(f"'{name}' is a grid — give \"slot\"")
            return self.grids[name].station(int(slot))
        if name not in self.stations:
            self.stations[name] = stn.Station.load(name, self.stations_dir)
        return self.stations[name]

    def define_grid(self, step):
        g = gridmod.Grid(step["grid"], self.station(step["origin"]), self.station(step["col_ref"]),
                         self.station(step["row_ref"]), cols=step.get("cols", 6), rows=step.get("rows", 4),
                         tag_base=step.get("tag_base", 0), origin_slot=step.get("origin_slot", 1),
                         pitch=step.get("pitch"), log=self.log)
        self.grids[step["grid"]] = g
        return True

    def level_checkpoint(self, why="", gain=2.0, tol_deg=0.15, hold_s=0.3, timeout_s=2.5):
        """Level the tool on the IMU once while standing still, then hold the correction."""
        if self.level_ctrl is None or self.imu is None or self.level_ctrl.level.u_ref_imu is None:
            return None
        from nero_stream import orthonormalize, log_rot  # noqa: WPS433
        ctrl = self.level_ctrl
        saved = (ctrl.gain, ctrl.deadband_deg, self.s.R_filter)
        ctrl.gain, ctrl.deadband_deg = gain, 0.0
        self.s.R_filter = lambda R, v, w, dt: ctrl.update(self.imu.latest(), R, v, w, dt)
        t0 = time.monotonic()
        tilt0 = ctrl.level.tilt_deg(self.imu.latest())
        tilt, ok_since = None, None
        try:
            while time.monotonic() - t0 < timeout_s:
                self.s.track(self.s.p, self.s.R)
                self.s.update_measurement()
                tilt = ctrl.last_tilt_deg
                if tilt is not None and tilt < tol_deg:
                    ok_since = ok_since or time.monotonic()
                    if time.monotonic() - ok_since >= hold_s:
                        break
                else:
                    ok_since = None
                time.sleep(self.s.dt)
        finally:
            corr = math.degrees(float(np.linalg.norm(log_rot(ctrl.R_corr))))
            self.s.R = orthonormalize(ctrl.R_corr @ self.s.R)
            ctrl.reset()
            ctrl.gain, ctrl.deadband_deg, self.s.R_filter = saved
        self.log(f"[level] checkpoint {why}: tilt {tilt0 if tilt0 is None else round(tilt0, 2)}° → "
                 f"{tilt if tilt is None else round(tilt, 2)}° in {time.monotonic() - t0:.1f} s, corrected {corr:.2f}°")
        return tilt

    def _set_leveling(self, locked):
        if self.level_ctrl is None or self.imu is None:
            return
        if locked and self.imu_mode == "checkpoint":
            return                                   # no continuous loop; level_checkpoint() does it at the right moments
        if locked:
            self.s.R_filter = lambda R, v, w, dt: self.level_ctrl.update(self.imu.latest(), R, v, w, dt)
        elif self.s.R_filter is not None:
            # hold: fold the accumulated IMU correction into the target (no jump) and stop integrating,
            # so approach / grip / retreat inside a jig keep the tag-aligned attitude exactly
            from nero_stream import orthonormalize  # noqa: WPS433
            self.s.R = orthonormalize(self.level_ctrl.R_corr @ self.s.R)
            self.level_ctrl.reset()
            self.s.R_filter = None

    # ---- steps --------------------------------------------------------------
    def goto(self, st, mode="joint", speed=None):
        if st.q is None:
            mode = "cartesian"
        self._set_leveling(st.locked and mode == "cartesian")
        if mode == "cartesian":
            return self.s.move_line(st.p_np, st.R_np, v=speed or 0.08, w=0.4)
        ok = self.s.goto_joints(st.q_np, qdot=speed or 0.5)
        # the joint move ends on FK; from here on the station's level target applies
        self.s.R = st.R_np.copy()
        self.s.p = st.p_np.copy()
        self._set_leveling(st.locked)
        return ok                                     # no IMU checkpoint at stations: the camera aligns (2026-12-08)

    def return_to(self, st, pre_back=None, pre_up=None, **kw):
        """A recorded drive from the previous station (teleop h → drive → h) is replayed
        when one exists; otherwise joint move to the pre-pose (behind + above), then align."""
        pre_back = self.pre_back if pre_back is None else pre_back
        pre_up = self.pre_up if pre_up is None else pre_up
        rec, reverse = stn.load_path_any(self._at_station, st.name, self.stations_dir) if self._at_station else (None, False)
        if rec is not None:
            if reverse:
                self.log(f"[demo] no recorded drive {self._at_station} → {st.name}: playing the reverse of {st.name} → {self._at_station}")
            rec, skipped = stn.trim_path_to_start(rec, self.s.q_meas, rail_now=self.rail.pos if self.rail is not None else None,
                                               fk=self.s.fk)
            if skipped > 0:
                self.log(f"[demo] starting the route at the point nearest the arm ({skipped:.1f} s skipped)")
            self._set_leveling(False)
            import rail_path  # noqa: WPS433

            t_last = float(rec["t"][-1])
            seg = {"first": True}

            def follow_smooth(t, q, fill=False):
                if self.replay_smooth:
                    import path_smooth as psm  # noqa: WPS433
                    first, last = seg["first"], abs(float(t[-1]) - t_last) < 1e-9
                    seg["first"] = False
                    return psm.follow_with_slow_ends(
                        self.s, t, q, dict(tol_m=self.replay_tol_m, qdot_max=self.replay_qdot, qddot_max=self.replay_qddot,
                                           ease_s=self.replay_ease_s),
                        zone_m=self.replay_slow_m, v_slow=self.replay_slow_v, slow_start=first, slow_end=last,
                        log=self.log, tag="[demo]", fill=fill,
                        q_start=self.s.q_cmd.copy() if (first and self.replay_fit) else None,
                        q_goal=st.q_np if (last and self.replay_fit) else None)
                return self.s.follow_joint_path(q, t, speedup=self.replay_speed, log=self.log)[0]

            def follow_raw(t, q):                         # while the rail runs
                if self.replay_smooth and self.rail_arm_fast:   # replay caps, then wait (2026-12-22)
                    return follow_smooth(t, q, fill=self.rail_arm_paced)
                import path_smooth as psm  # noqa: WPS433      # as taught
                return psm.follow_raw(self.s, t, q, log=self.log, tag="[demo]")

            ok, msg = rail_path.replay(rec, self.rail, follow_smooth, follow_raw, self.s.hold, log=self.log)
            self.s.hold(0.4)
            self.log(f"[demo] replayed the recorded drive {self._at_station} → {st.name}" if ok
                     else f"[demo] replay stopped: {msg}")
            if not ok or not self._rail_to(st):
                return False
            self._at_station = st.name
            ok = self.align(st, **kw) if self.detect is not None else True
            self._set_leveling(False)                 # hold the attitude through approach / grip / retreat
            return ok
        if not self._rail_to(st):
            return False
        if self.detect is None:
            self.log("[demo] no camera — return = goto")
            self._at_station = st.name
            return self.goto(st)
        self._set_leveling(False)
        out = va.return_and_align(self.s, self.detect, st, self.T_tool_cam, pre_back, pre_up,
                                  self.fwd_tool, self.up_tool, log=self.log, transit_m=self.transit_m,
                                  guard=self.depth_guard,
                                  cam_fwd_tool=None if self.T_tool_cam is None else np.asarray(self.T_tool_cam, float)[:3, 2],
                                  **kw)
        res = out["result"]
        self.report.append(dict(step="return", station=st.name, ok=res.ok, iters=res.iters, final_mm=res.final_mm,
                                final_deg=res.final_deg, pre_cam_mm=out["pre_cam_mm"], reason=res.reason))
        if not res.ok:
            self.log(f"[demo] return FAILED at {st.name}: {res.reason}")
        else:
            self._at_station = st.name
        self._set_leveling(False)                     # hold the attitude through approach / grip / retreat
        return res.ok

    def align(self, st, **kw):
        if self.detect is None:
            self.log("[demo] no camera — skipping align")
            return True
        res = va.align(self.s, self.detect, st, self.T_tool_cam, log=self.log, **kw)
        self.report.append(dict(step="align", station=st.name, ok=res.ok, iters=res.iters,
                                final_mm=res.final_mm, final_deg=res.final_deg, reason=res.reason))
        if not res.ok:
            self.log(f"[demo] align FAILED at {st.name}: {res.reason}")
        return res.ok

    def approach(self, st, speed=None):
        speed = min(speed or self.du_v, self.du_v)     # recipe "speed" may ask for more; --du-speed is the cap
        if st.T_pre_grasp is None:
            self.log(f"[demo] {st.name} has no approach — skipping")
            return True
        # no IMU checkpoint here: the hover was camera-aligned last (user decision 2026-12-08)
        if getattr(st, "plate_reference", None) is not None:   # grid-slot views have no such field
            from plate_vision import approach
            self._set_leveling(False)
            return approach(self.plate_detector, self.plate_camera, self.s, self.T_tool_cam, st, speed, self.log)
        if getattr(st, "anchors_grasp", None) and self.detect is not None:
            r = va.servo_descend(self.s, self.detect, st, self.T_tool_cam, v=speed, w=0.1 * speed / 0.01, log=self.log)
            self.log(f"[demo] {st.name} camera-guided descent: {r['steps']} steps, blind {r['blind_mm']:.0f} mm, "
                     f"final {r['final_mm']:.2f} mm / {r['final_deg']:.2f}°" + ("" if r["ok"] else f" — {r['reason']}"))
            self.report.append(dict(step="approach", station=st.name, ok=r["ok"], final_mm=r["final_mm"], blind_mm=r["blind_mm"]))
            return r["ok"]
        return va.apply_relative(self.s, st.T_pre_grasp_np, v=speed, w=0.1 * speed / 0.01)

    def retreat(self, st, speed=None):
        speed = min(speed or self.du_v, self.du_v)
        if st.T_pre_grasp is None:
            return True
        return va.apply_relative(self.s, inv_T(st.T_pre_grasp_np), v=speed, w=0.1 * speed / 0.01)

    def grip(self, action, settle=1.0):
        if self.gripper is None:
            self.log(f"[demo] (no gripper) would {action}")
        else:
            self.gripper.set(action == "open")
            if hasattr(self.gripper, "busy"):            # XL430 adapter runs the move in a thread: wait for it
                t_end = time.monotonic() + 8.0
                while time.monotonic() < t_end and (self.gripper.busy or not self.gripper._q.empty()):
                    self.s.hold(0.05)
                if hasattr(self.gripper, "status_line"):
                    self.log(f"[demo] {self.gripper.status_line}")
        self.s.hold(settle)
        return True

    # ---- runner ----------------------------------------------------------------
    def run(self, steps):
        t_start = time.perf_counter()
        for i, step in enumerate(steps, 1):
            kind = next(k for k in ("grid", "goto", "return", "align", "approach", "retreat", "gripper", "rail", "wait") if k in step)
            desc = f"{i}/{len(steps)} {kind} {step[kind]}" + (f" slot {step['slot']}" if "slot" in step else "")
            if not self.confirm(f"[demo] next: {desc}"):
                self.log("[demo] stopped by user")
                return False
            t0 = time.perf_counter()
            slot = step.get("slot")
            if kind == "grid":
                ok = self.define_grid(step)
            elif kind == "goto":
                ok = self.goto(self.station(step["goto"], slot), step.get("mode", "joint"), step.get("speed"))
            elif kind == "return":
                kw = {k: step[k] for k in ("gain", "tol_mm", "tol_deg", "max_iters") if k in step}
                ok = self.return_to(self.station(step["return"], slot), step.get("pre_back"), step.get("pre_up"), **kw)
            elif kind == "align":
                kw = {k: step[k] for k in ("gain", "tol_mm", "tol_deg", "max_iters") if k in step}
                ok = self.align(self.station(step["align"], slot), **kw)
            elif kind == "approach":
                ok = self.approach(self.station(step["approach"], slot), step.get("speed", 0.03))
            elif kind == "retreat":
                ok = self.retreat(self.station(step["retreat"], slot), step.get("speed", 0.05))
            elif kind == "gripper":
                ok = self.grip(step["gripper"], step.get("wait", 1.0))
            elif kind == "rail":
                ok = self.rail_move(step["rail"], step.get("timeout"))
            else:
                self.s.hold(float(step["wait"]))
                ok = True
            self.s.hold(0.2)
            self.log(f"[demo] {desc}: {'ok' if ok else 'FAILED'} ({time.perf_counter() - t0:.1f} s)")
            self.report.append(dict(step=kind, arg=step[kind], ok=bool(ok), dt=time.perf_counter() - t0))
            if not ok:
                return False
        self.log(f"[demo] done in {time.perf_counter() - t_start:.1f} s")
        return True

    def save_report(self, directory=REPORTS_DIR):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "run_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.report, f, indent=2, default=float)
        return path


# ----------------------------------------------------------------------------
def build_fake_world(streamer_cfg, station_names, joint_offset, T_tool_cam, T_up, stations_dir=None, grid_steps=(),
                     model=None):
    """Dry run: a FakeRobot with hidden joint offsets plus a FakeCamera whose
    tags sit exactly where the (same, offset) robot saw them at teach time."""
    import vision_d405 as vd  # noqa: WPS433
    sts = [stn.Station.load(n, stations_dir or stn.STATIONS_DIR) for n in station_names]
    robot = FakeRobot(sts[0].q_np, lag=0.06, joint_offset=joint_offset)
    tmp = NeroStreamer(robot, streamer_cfg, model=model)

    def T_true():
        R, p = tmp.fk(robot.q_actual())
        return make_T(R, p)

    tags = {}
    for st in sts:
        if st.anchor is None:
            continue
        R, p = tmp.fk(st.q_np + np.asarray(joint_offset))
        tags[st.anchor.tag_id] = make_T(R, p) @ T_tool_cam @ st.T_cam_tag_np
    # grids: one tag per nest, CAD-identical to the origin nest's tag
    load = lambda n: stn.Station.load(n, stations_dir or stn.STATIONS_DIR)  # noqa: E731
    for gs in grid_steps:
        g = gridmod.Grid(gs["grid"], load(gs["origin"]), load(gs["col_ref"]), load(gs["row_ref"]),
                         cols=gs.get("cols", 6), rows=gs.get("rows", 4), tag_base=gs.get("tag_base", 0),
                         origin_slot=gs.get("origin_slot", 1), pitch=gs.get("pitch"), log=lambda *a: None)
        o = g.origin
        if o.anchor is None:
            continue
        T_origin_tag = tags[o.anchor.tag_id]
        for slot in range(1, g.cols * g.rows + 1):
            d = g.station(slot)
            T = T_origin_tag.copy()
            T[:3, 3] += d.p_np - o.p_np
            tags[d.anchor.tag_id] = T
    cam = vd.FakeCamera(T_true, T_tool_cam, tags)
    imu = wt901c.FakeIMU(lambda: T_true()[:3, :3], np.eye(3), T_up)
    return robot, cam, imu


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--arm", default="nero", choices=["nero"])
    ap.add_argument("--can", default="can0")
    ap.add_argument("--fw", default="auto")
    ap.add_argument("--dry-run", action="store_true", help="fake arm/camera/IMU in this process")
    ap.add_argument("--sim", action="store_true", help="Isaac Sim arm via tools/isaac_nero_bridge.py")
    ap.add_argument("--sim-port", type=int, default=5800)
    ap.add_argument("--step", action="store_true", help="ask before every step")
    ap.add_argument("--yes", action="store_true", help="no confirmations")
    ap.add_argument("--imu", default=None)
    ap.add_argument("--imu-loop", action="store_true", help="enable the real-time IMU leveling correction (default off: FK only)")
    ap.add_argument("--imu-checkpoint", action="store_true",
                    help="IMU leveling only at checkpoints (arrival at a station, before each approach); held in between")
    ap.add_argument("--imu-calib", default=os.path.join(_SRC, "data", "imu_calib.json"))
    ap.add_argument("--plate-model", metavar="WEIGHTS", help="FastSAM .pt file for plate pick stations")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--view", action="store_true", help="with --camera: live window with the detected tags")
    ap.add_argument("--view-rotate", type=int, default=180, choices=[0, 90, 180, 270], help="rotate the window (display only)")
    ap.add_argument("--tag-size", type=float, default=None, help="default: setup file")
    ap.add_argument("--tag-black", default=None, metavar="ID:MM,...",
                    help="per-tag size, edge of the BLACK square in mm, e.g. 12:24.2,13:30")
    ap.add_argument("--tag-overall", default=None, metavar="ID:MM,...",
                    help="per-tag size given as the OVERALL printed size incl. the white border, e.g. 12:30.2 "
                         "(black edge = overall x 8/(8+2*quiet modules))")
    ap.add_argument("--quiet-modules", type=int, default=1, help="white border width in modules for --tag-overall (default 1)")
    ap.add_argument("--tag-candidates", default=None, metavar="MM,MM", help="possible BLACK-edge sizes; each tag's size is identified from the stereo depth (default: setup, 24,32)")
    ap.add_argument("--tag-overall-candidates", default=None, metavar="MM,MM", help="possible OVERALL sizes incl. the white border, e.g. 30,40")
    ap.add_argument("--save-tag-sizes", action="store_true", help="store the per-tag sizes in the setup file")
    ap.add_argument("--setup", default=None, help="nero_setup.json (default: src/data/nero_setup.json)")
    ap.add_argument("--pre-back", type=float, default=0.0, help="'return' step: pre-pose this far behind the station [m]")
    ap.add_argument("--pre-up", type=float, default=0.0, help="'return' step: pre-pose this far above the station [m]")
    ap.add_argument("--transit-mm", type=float, default=0.0, help="'return' step: fly over the top this high [mm]; 0 = joint move")
    ap.add_argument("--no-depth-guard", action="store_true")
    ap.add_argument("--vision-listen", metavar="HOST:PORT", default=None,
                    help="with --camera: distributed mode, tools/vision_pc.py on the PC detects (see the teleop's --help)")
    ap.add_argument("--vision-peer", metavar="IP", default=None)
    ap.add_argument("--vision-fps", type=float, default=15.0)
    ap.add_argument("--vision-color", choices=["raw", "jpeg"], default="raw")
    ap.add_argument("--vision-timeout", type=float, default=1.5)
    ap.add_argument("--vision-plate-timeout", type=float, default=10.0)
    ap.add_argument("--vision-source", default="d405")
    ap.add_argument("--rail-listen", metavar="HOST:PORT", default=None, help="rail Uno on the PC (tools/rail_pc.py connects here)")
    ap.add_argument("--rail-peer", metavar="IP", default=None, help="default: --vision-peer")
    ap.add_argument("--rail-port", metavar="DEV", default=None, help="rail Uno plugged in here: auto | /dev/ttyACMx")
    ap.add_argument("--replay-speed", type=float, default=3.0, help="RAW replay speed-up (only with --replay-raw)")
    ap.add_argument("--replay-raw", action="store_true")
    ap.add_argument("--replay-tol-mm", type=float, default=15.0)
    ap.add_argument("--replay-qdot", type=float, default=2.0)
    ap.add_argument("--rail-arm-taught", action="store_true", help="arm at the taught pace while the rail moves")
    ap.add_argument("--replay-ease", type=float, default=0.8, help="S-curve easing [s], 0 = trapezoid")
    ap.add_argument("--du-speed", type=float, default=20.0, help="approach / retreat speed [mm/s] (10 before 2026-12-22)")
    ap.add_argument("--rail-arm-paced", action="store_true", help="arm's rail part stretched to its taught time")
    ap.add_argument("--replay-qddot", type=float, default=4.0)
    ap.add_argument("--replay-slow-mm", type=float, default=50.0,
                    help="first / last mm of a replayed drive (out of / into the rack) as driven, slowly; 0 = off")
    ap.add_argument("--replay-slow-speed", type=float, default=30.0, help="TCP speed cap [mm/s] there (15 until 2026-12-22)")
    ap.add_argument("--replay-no-fit", action="store_true",
                    help="ROLLBACK: do not shift the drive's ends onto the arm / the re-taught station")
    ap.add_argument("--start-at", default=None, help="station the arm is at when the recipe starts (enables the recorded drive for the first 'return')")
    ap.add_argument("--gripper", action="store_true", help="AgileX gripper through pyAgxArm")
    ap.add_argument("--xl430", nargs="?", const="auto", default=None, metavar="PORT",
                    help="XL430 gripper on the OpenRB-150 ('auto' or /dev/ttyACM1)")
    ap.add_argument("--xl430-id", type=int, default=1)
    ap.add_argument("--xl430-baud", type=int, default=57600)
    ap.add_argument("--xl430-object-mm", type=float, default=0.0)
    ap.add_argument("--stream", choices=["move_j", "move_js"], default="move_j")
    ap.add_argument("--tcp-xyz", type=float, nargs=3, default=None)
    ap.add_argument("--tcp-rpy", type=float, nargs=3, default=None)
    ap.add_argument("--align-yaw-only", action="store_true",
                    help="ROLLBACK: LOCK stations align translation + yaw only (before 2026-12-18); default = all 6 axes")
    ap.add_argument("--align-jerky", action="store_true",
                    help="ROLLBACK: tag-alignment steps timed by speed only + fixed settle (before 2026-12-18)")
    a = ap.parse_args()
    va.FULL_6DOF = not a.align_yaw_only
    va.SMOOTH = not a.align_jerky
    plate_detector = None
    if a.vision_listen and (not a.camera or a.dry_run):
        ap.error("--vision-listen requires a real --camera (no --dry-run)")
    if a.vision_listen and a.plate_model:
        ap.error("distributed mode: give --plate-model to tools/vision_pc.py on the PC")
    if a.plate_model:
        if not a.camera or a.dry_run:
            ap.error("--plate-model requires a real --camera")
        from plate_vision import PlateDetector
        plate_detector = PlateDetector(a.plate_model)

    with open(a.recipe, encoding="utf-8") as f:
        steps = json.load(f)["steps"]
    grid_names = {s["grid"] for s in steps if "grid" in s}
    names = sorted({v for s in steps for k, v in s.items() if k in ("goto", "return", "align", "approach", "retreat")} - grid_names
                   | {s[k] for s in steps if "grid" in s for k in ("origin", "col_ref", "row_ref")})

    import spacemouse_teleop as smt  # noqa: WPS433  (Gripper, connect_real)
    from setup_store import Setup  # noqa: WPS433
    setup = Setup(a.setup, arm=a.arm)
    model = arm_models.get_model(a.arm)
    print("[demo] " + setup.summary())
    T_tool_cam = setup.T_tool_cam
    tag_size = a.tag_size if a.tag_size is not None else setup.tag_size
    import vision_d405 as vd  # noqa: WPS433
    tag_sizes = dict(setup.tag_sizes)
    tag_sizes.update(vd.parse_tag_sizes(a.tag_black, a.tag_overall, a.quiet_modules))
    if a.save_tag_sizes and tag_sizes:
        setup.set("tag_sizes_m", {str(k): v for k, v in tag_sizes.items()}, "per-tag sizes (CLI)")
        print(f"[tags] per-tag sizes saved → {setup.path}")
    cands = vd.parse_candidates(a.tag_candidates, a.tag_overall_candidates, a.quiet_modules) or setup.tag_size_candidates
    if a.save_tag_sizes and (a.tag_candidates or a.tag_overall_candidates):
        setup.set("tag_size_candidates_m", cands, "tag size candidates (CLI)")
    tag_size_map = dict(tag_sizes, default=tag_size, candidates=cands)
    stn.CURRENT_TAG_SIZE = lambda tid: (tag_size_map.get(int(tid)) if int(tid) in tag_size_map else (None if cands else tag_size))
    scfg = StreamConfig(stream=a.stream, tcp_xyz=tuple(a.tcp_xyz or setup.d["tcp_xyz"]),
                        tcp_rpy=tuple(a.tcp_rpy or setup.d["tcp_rpy"]), up=setup.up)

    cam = detect = gripper = imu = level_ctrl = level = None
    if a.dry_run:
        robot, cam, imu = build_fake_world(scfg, names, [0, 0.012, 0, 0.018, 0, 0.02, 0.01], T_tool_cam, scfg.up,
                                           grid_steps=[s_ for s_ in steps if "grid" in s_], model=model)
        detect = cam.detect
        level = wt901c.ImuLevel(a_up_tool=setup.M @ [0, 0, 1.0])
        level_ctrl = wt901c.LevelController(level, gain=1.5)
        print("[demo] DRY RUN: fake arm with joint offsets, fake camera and IMU")
    else:
        if a.sim:
            from sim_bridge import UdpRobot  # noqa: WPS433
            robot = UdpRobot(port=a.sim_port)
        else:
            robot = smt.connect_real(a.can, a.fw, 100, a.stream, a.arm)
        if a.camera and a.vision_listen:
            import vision_remote as vr  # noqa: WPS433
            cam, _ = vr.open_remote_camera(a.vision_listen, tag_size_map, source=a.vision_source, peer=a.vision_peer,
                                           fps=a.vision_fps, color_enc=a.vision_color, timeout=a.vision_timeout,
                                           plate_timeout=a.vision_plate_timeout)
            detect = cam.detect
            plate_detector = vr.RemotePlate()
            t_wait = time.monotonic() + 30.0
            while not cam.health()[0] and time.monotonic() < t_wait:   # the recipe needs the PC from step 1
                time.sleep(0.2)
            if not cam.health()[0]:
                cam.close()
                raise SystemExit(f"[demo] vision PC: {cam.health()[1]}")
        elif a.camera:
            import vision_d405 as vd  # noqa: WPS433
            d405 = vd.D405Camera()
            det = vd.TagDetector(d405.intrinsics(), tag_size_map)
            cam = vd.CameraWorker(d405, det, view=a.view, rotate=a.view_rotate)     # background grab + detect (+ --view window)
            detect = cam.detect
        if a.imu:
            imu = wt901c.WT901C(a.imu)
            if not setup.imu_calibrated:
                raise SystemExit("IMU not calibrated — run the teleop, press k then i")
            level = setup.imu_level()
            level_ctrl = wt901c.LevelController(level) if (a.imu_loop or a.imu_checkpoint) else None   # default: FK only
        if a.xl430:
            from xl430_adapter import XL430TeleopGripper  # noqa: WPS433
            gripper = XL430TeleopGripper(a.xl430, a.xl430_id, a.xl430_baud, object_mm=a.xl430_object_mm)
        elif a.gripper and not a.sim:
            gripper = smt.Gripper(robot)
    streamer = NeroStreamer(robot, scfg, model=model)      # reads the joints only; nothing is sent yet

    def confirm(msg):
        if a.yes or (not a.step and not sys.stdin.isatty()):
            print(msg)
            return True
        return input(msg + "  — Enter to run, n to stop: ").strip().lower() != "n"

    demo = Demo(streamer, detect, T_tool_cam, gripper, level_ctrl, imu, confirm,
                imu_mode=("checkpoint" if a.imu_checkpoint else "continuous"))
    demo.plate_detector, demo.plate_camera = plate_detector, cam
    if (a.rail_listen or a.rail_port) and not a.dry_run:
        import rail_remote  # noqa: WPS433
        demo.rail = rail_remote.open_rail(a.rail_listen, a.rail_port, peer=a.rail_peer or a.vision_peer)
        if any("rail" in s for s in steps) or a.rail_listen:
            t_wait = time.monotonic() + 30.0
            while not demo.rail.health()[0] and time.monotonic() < t_wait:
                time.sleep(0.2)
            if not demo.rail.health()[0]:
                demo.rail.close()
                raise SystemExit(f"[demo] rail: {demo.rail.health()[1]}")
    demo.pre_back, demo.pre_up = a.pre_back, a.pre_up
    demo.transit_m = (a.transit_mm * 1e-3) if a.transit_mm > 0 else None
    demo.replay_speed, demo._at_station = a.replay_speed, a.start_at
    demo.replay_smooth = not a.replay_raw
    demo.rail_arm_fast = not a.rail_arm_taught
    demo.replay_ease_s = a.replay_ease
    demo.rail_arm_paced = a.rail_arm_paced
    demo.du_v = max(a.du_speed, 1.0) * 1e-3
    demo.replay_tol_m, demo.replay_qdot, demo.replay_qddot = a.replay_tol_mm * 1e-3, a.replay_qdot, a.replay_qddot
    demo.replay_slow_m, demo.replay_slow_v = a.replay_slow_mm * 1e-3, a.replay_slow_speed * 1e-3
    demo.replay_fit = not a.replay_no_fit
    if a.camera and not a.dry_run and not a.no_depth_guard and demo.transit_m is not None and hasattr(cam, "latest_frame"):
        from depth_guard import DepthGuard  # noqa: WPS433
        demo.depth_guard = DepthGuard(cam, T_tool_cam, streamer, log=print)
    demo.fwd_tool = setup.M @ np.array([1.0, 0.0, 0.0])
    demo.up_tool = np.asarray((setup.d.get("imu") or {}).get("a_up_tool") or (setup.M @ np.array([0.0, 0.0, 1.0])), float)
    try:
        demo.run(steps)
    finally:
        streamer.ramp_down()
        if demo.rail is not None:
            demo.rail.close()                         # stops the rail if it is still moving
        print(f"[demo] report: {demo.save_report()}")
        if cam is not None and hasattr(cam, "stats_line"):
            print(f"[demo] {cam.stats_line()}")
        if cam is not None and hasattr(cam, "close"):
            cam.close()


if __name__ == "__main__":
    main()
