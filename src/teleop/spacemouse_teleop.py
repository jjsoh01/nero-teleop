#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SpaceMouse teleop for the AgileX Nero over direct CAN — a 100 Hz streaming
loop with IMU leveling, tool-camera station teaching and dataset recording.

One process: read the SpaceMouse → integrate a TCP target → IK → stream
`move_j` (NeroStreamer). No ROS, no MoveIt.

Why this is smooth where the keyboard jog was not
    * the target moves continuously (velocity integrated at 100 Hz), so
      consecutive joint targets differ by a fraction of a degree;
    * `move_j` is the SDK's position-velocity mode — it smooths consecutive
      targets and each call overwrites the previous one, i.e. it IS the
      servo path on this arm (Nero has no command called ServoJ);
    * velocity / acceleration caps and the joint-step guard run on the PC.

Frames
    * world up = setup file "up" (default base +X, the sideways-mounted Nero); --up to change
      (table-mounted Nero: base +Z, i.e. --up 0 0 1)
    * SpaceMouse read in the ROS convention (x fwd, y left, z up). M_TOOL_FROM_MOUSE
      maps those onto TCP axes: pushing the puck moves the TCP along ITS OWN
      axes, "forward" follows the gripper when it yaws. --calib prints the map.

Modes (puck button 1 / key l)
    LOCK  roll/pitch locked: the tool's up-axis stays up (glides level within
          ~1 s when entering), twist = yaw about world up. With --imu the
          lock is CLOSED-LOOP: the IMU's measured tilt is integrated into the
          commanded orientation, so the tool is level in reality, not just in FK.
    FREE  full 6 DoF.

Keys                                   puck buttons
    l  lock / free                      btn0 (hold) fine ×0.2
    f  fine toggle                      btn1        lock / free
    SPACE hold     S  resync     q  quit     s (or X) rail stop
    p  save point (nero_cli waypoint JSON)
    t  save STATION (pose + tag snapshot if --camera sees one)
    a  set APPROACH of the last station = current pose (drive down first)
    r  path record on/off     e  episode record on/off
    g  gripper open/close (--gripper)
    v  print the tags the camera sees (+ correction toward the last station)
  calibration wizards — results go to src/data/nero_setup.json, no code edits:
    m  MOUSE MAP: arm moves 1.5 cm along each TCP axis, you push the puck that way
    c  CAMERA: with a tag in view, ±2 cm / ±6° moves → T_tool_cam
    k  IMU MOUNT: arm tilts ±4° by itself (~8 s) → R_tool_imu
    i  IMU LEVEL: tool / gripped plate resting on a flat surface NOW → level reference

Run
    sudo bash .venv/lib/python3.10/site-packages/pyAgxArm/scripts/linux/can_activate.sh can0 1000000
    python src/teleop/spacemouse_teleop.py --can can0 --fw v112 \
        --imu /dev/ttyUSB0 --camera --tag-size 0.03 --gripper
    python src/teleop/spacemouse_teleop.py --dry-run               # no arm, real mouse
    python src/teleop/spacemouse_teleop.py --dry-run --synthetic-mouse --seconds 5
    python src/teleop/spacemouse_teleop.py --calib                 # puck axes

SAFETY: the arm moves as soon as the puck is touched. Start with --v-lin 0.05.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass, field

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _d in (_HERE, os.path.join(_SRC, "orientation_constrained_nero_ctrl"),
           os.path.join(_SRC, "nero_ctrl"), os.path.join(_SRC, "demo")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from nero_stream import (NeroStreamer, StreamConfig, FakeRobot, orthonormalize,  # noqa: E402
                         rpy_of, exp_rot, log_rot, make_T, inv_T)
import arm_models  # noqa: E402
import wt901c  # noqa: E402
import calib_wizards as cw  # noqa: E402
from setup_store import Setup, setup_path  # noqa: E402

DATA_DIR = os.path.join(_SRC, "data")
PATHS_DIR = os.path.join(DATA_DIR, "paths")
EPISODES_DIR = os.path.join(DATA_DIR, "episodes")
IMU_CALIB_DEFAULT = os.path.join(DATA_DIR, "imu_calib.json")

# Mouse (ROS: fwd, left, up) → TCP axes; columns = TCP-frame images of the three
# puck axes. Default for level_path's YAW_REF pose (arm along base +Z, gripper
# down, container-up = TCP -x): fwd = TCP -y, left = TCP +z, up = TCP -x.
M_TOOL_FROM_MOUSE = np.array([[0.0, 0.0, -1.0],
                              [-1.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0]])
# D405 on the tool: camera (OpenCV x right, y down, z fwd) in the TCP frame.
# Measure from the CAD / with a ruler; 1-2 cm / few degrees of error is fine
# (teach-by-showing cancels it). Default: looking along the tool's down axis.
T_TOOL_CAM_DEFAULT = np.array([[0.0, 0.0, 1.0, 0.00],
                               [1.0, 0.0, 0.0, 0.06],
                               [0.0, 1.0, 0.0, 0.00],
                               [0.0, 0.0, 0.0, 1.0]])


@dataclass
class TeleopConfig:
    v_lin_max: float = 0.15
    v_ang_max: float = 0.6
    a_lin_max: float = 0.8
    a_ang_max: float = 2.5
    fine_scale: float = 0.2
    deadband: float = 0.06
    expo: float = 1.6
    level_rate: float = 0.4           # rad/s glide when entering LOCK (halved 2026-12-01: gentler levelling)
    M: np.ndarray = field(default_factory=lambda: M_TOOL_FROM_MOUSE.copy())
    frame: str = "tool"
    imu_gain: float = 1.0
    imu_max_deg: float = 6.0
    imu_rate_dps: float = 1.5         # max rate of change of the IMU correction [deg/s] (halved 2026-12-01)
    imu_deadband_deg: float = 0.0     # LevelController: ignore tilts below this
    imu_v_gate: float = 0.03          # integrate only below these speeds [m/s, rad/s]
    imu_w_gate: float = 0.15
    imu_loop: bool = False            # real-time IMU leveling correction (off: FK only, IMU calibrates/monitors)
    imu_mode: str = "continuous"      # "continuous": integrate whenever still in LOCK; "checkpoint": only at level_checkpoint()
    imu_cp_gain: float = 2.0          # checkpoint: integrator gain [1/s] while levelling
    imu_cp_tol_deg: float = 0.15      # checkpoint: done when the tilt stays below this for imu_cp_hold_s
    imu_cp_hold_s: float = 0.3
    imu_cp_timeout_s: float = 2.5
    hold_release_m: float = 0.04      # IMU hold (hover / d / g / u) is released once the puck has driven this far from the hover


# ----------------------------------------------------------------------------
def _shape(u, deadband, expo):
    u = np.clip(np.asarray(u, float), -1.0, 1.0)
    mag = np.abs(u)
    out = np.where(mag > deadband, (mag - deadband) / (1.0 - deadband), 0.0)
    return np.sign(u) * out ** expo


def _slew(v, v_des, a_max, dt):
    """Rate-limit the commanded twist towards v_des — except on release: when the puck
    reads zero the command drops to zero in the same cycle, so the TCP target stops
    being integrated the moment the hand comes off (no coast-down)."""
    if not np.any(v_des):
        return np.zeros_like(v)
    return v + np.clip(v_des - v, -a_max * dt, a_max * dt)


# ---- inputs ------------------------------------------------------------------
class SpaceMouse:
    """pyspacemouse wrapper that survives a USB drop-out: when the hidraw read
    fails (cable knocked, port reset -> "Failed to read from HID device: -1")
    read() returns (None, None) — the teleop treats that as "puck released" and
    stops — and the device is re-opened in the background every 0.5 s."""

    REOPEN_EVERY = 0.5

    def __init__(self, device=None, required=True):
        import pyspacemouse  # noqa: WPS433
        self._psm, self._device_name = pyspacemouse, device
        self.dev = self._open()
        self.last_t = time.monotonic()
        self._last_dev_t = None
        self._lost_since = None
        self._next_reopen = 0.0
        self.n_reconnects = 0
        if not self.dev:
            if required:
                raise RuntimeError("SpaceMouse not found (udev hidraw rule / cable?)")
            # 2026-12-22 (user): start without it — panel / keys / cycle work; plugged in later it is picked up
            print("[teleop] SpaceMouse not found — starting WITHOUT it (panel, keys and cycles work; "
                  "re-opening every 0.5 s, plug it in any time)")
            self._lost_since = time.monotonic()

    def _open(self):
        try:
            return self._psm.open(device=self._device_name, nonblocking=True,
                                  axis_convention=self._psm.AxisConvention.ROS)
        except Exception:  # noqa: BLE001  (no device yet / still re-enumerating)
            return None

    def _lose(self, err):
        if self._lost_since is None:
            self._lost_since = time.monotonic()
            print(f"\n[teleop] SpaceMouse lost ({err.__class__.__name__}: {err}) — holding; "
                  "re-opening every 0.5 s (check the USB cable / port)")
        self.close()
        self.dev = None
        self._next_reopen = time.monotonic() + self.REOPEN_EVERY

    def _try_reopen(self):
        now = time.monotonic()
        if now < self._next_reopen:
            return
        self._next_reopen = now + self.REOPEN_EVERY
        dev = self._open()
        if dev:
            self.dev, self._last_dev_t = dev, None
            self.n_reconnects += 1
            print(f"[teleop] SpaceMouse back after {now - self._lost_since:.1f} s "
                  f"(reconnect #{self.n_reconnects})")
            self._lost_since = None

    def read(self):
        if self.dev is None:
            self._try_reopen()
            return None, None
        try:
            s = self.dev.read()
        except Exception as e:  # noqa: BLE001  HIDException / OSError when the USB device vanished
            self._lose(e)
            return None, None
        if s is None:
            return None, None
        if s.t != self._last_dev_t:
            self._last_dev_t, self.last_t = s.t, time.monotonic()
        return np.array([s.x, s.y, s.z, s.roll, s.pitch, s.yaw], float), list(s.buttons)

    @property
    def connected(self):
        return self.dev is not None

    def close(self):
        try:
            if self.dev is not None:
                self.dev.close()
        except Exception:  # noqa: BLE001
            pass

class SyntheticMouse:
    def __init__(self, period=4.0):
        self.t0 = self.last_t = time.monotonic()
        self.period = period

    def read(self):
        t = time.monotonic() - self.t0
        w = 2 * math.pi / self.period
        self.last_t = time.monotonic()
        return np.array([0.6 * math.sin(w * t), 0.4 * math.sin(w * t / 2), 0.3 * math.cos(w * t),
                         0.0, 0.0, 0.5 * math.sin(w * t / 3)]), [0, 0]

    def close(self):
        pass


class RawKeys:
    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.old = None

    def __enter__(self):
        if self.fd is not None:
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.fd is not None and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self):
        if self.fd is None:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1) if r else None


# ---- recorder ----------------------------------------------------------------
class Recorder:
    def __init__(self, directory, prefix, meta):
        os.makedirs(directory, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(directory, f"{prefix}_{ts}")
        self.meta = dict(meta, started=ts)
        self.rows = []

    def add(self, **row):
        self.rows.append(row)

    def save(self):
        if not self.rows:
            return None
        cols = {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]}
        np.savez_compressed(self.base + ".npz", **cols)
        with open(self.base + ".json", "w", encoding="utf-8") as f:
            json.dump(dict(self.meta, n=len(self.rows),
                           duration_s=float(cols["t"][-1] - cols["t"][0])), f, indent=2)
        return self.base + ".npz"


# ---- gripper -----------------------------------------------------------------
class Gripper:
    """AgxGripper through pyAgxArm. Width mode; the full-open
    width comes from the teaching-pendant parameter when it is set."""

    DEFAULT_MAX_WIDTH_M = 0.07

    def __init__(self, robot, open_m=None, closed_m=0.0, force=3.0):
        self.effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.mode = "width"
        if open_m is None:
            open_m = self.DEFAULT_MAX_WIDTH_M
            try:
                param = self.effector.get_gripper_teaching_pendant_param()
                if param is not None and param.msg.max_range_config:
                    open_m = float(param.msg.max_range_config)
            except Exception:  # noqa: BLE001
                pass
        self.open_m, self.closed_m, self.force = open_m, closed_m, force
        self.is_open = True

    def set(self, open_):
        self.effector.move_gripper_m(self.open_m if open_ else self.closed_m, self.force)
        self.is_open = bool(open_)

    def toggle(self):
        self.set(not self.is_open)


# ----------------------------------------------------------------------------
class SpaceMouseTeleop:
    def __init__(self, streamer: NeroStreamer, mouse, cfg: TeleopConfig, keys,
                 imu=None, level: wt901c.ImuLevel | None = None, imu_calib_path=None,
                 camera=None, detector=None, tag_size=0.03, T_tool_cam=None,
                 gripper=None, source="spacemouse", hud=True, setup: Setup | None = None, auto_up=True):
        self.s, self.mouse, self.cfg, self.keys = streamer, mouse, cfg, keys
        self.setup = setup
        self.auto_up = auto_up          # let the IMU MOUNT wizard (k) correct the world-up axis
        self.pre_back, self.pre_up = 0.0, 0.0     # b / 1-9: 0 = straight to the taught hover, then align (like a replayed route); --pre-back/--pre-up add an approach offset
        self.hover_m = 0.015                      # h/j: lift this much (world up) to read the tag, then save
        self.hover_back_m = 0.0                   # h/j: ... and back this much (horizontal, opposite the tool forward axis)
        self.transit_m = 0.15                     # b/1-9: fly this high above the higher of start/goal (None = joint move)
        self.path_rec = None                      # {"from": st_name, "t0": t, "t": [], "q": []} while recording a transit
        self.level_frozen = False                 # IMU loop held (after tag alignment, through d / g / u)
        self.yaw_locked = False                   # y: ignore all puck rotation (orientation fully held)
        self.yaw_lock_on_hold = True              # also while the IMU hold is on (rack: grasp, lift, lower)
        self.replay_speed = 3.0                   # raw replay speed-up (only with replay_smooth = False)
        self.replay_smooth = True                 # replay the smoothed, re-timed version of the recorded drive
        self.replay_tol_m, self.replay_qdot, self.replay_qddot = 0.015, 2.0, 4.0   # x2 on 2026-12-21, x2 twice more 12-22 (users: too slow)
        self.replay_slow_m, self.replay_slow_v = 0.05, 0.030   # drive's first / last 50 mm as driven, <= 30 mm/s (15 until 12-22)
        self.replay_fit = True                    # fit those ends onto the arm / the (H re-taught) station
        self.transit_level = True                 # IMU leveling while a recorded drive is replayed (--no-transit-level)
        self.rail_arm_fast = True                 # arm moves during a rail move at the replay caps, then waits (2026-12-22)
        self.rail_arm_paced = False               # --rail-arm-paced: arm's rail part stretched to the taught time
        self.replay_ease_s = 0.8                  # S-curve easing of the smoothed drive (2026-12-22, 0 = trapezoid)
        self.entry_clear = {}                     # station → enter from at least this high above its grasp pose
        self.vertical_entry = True                # the drive's last straight-down part as an exact vertical line
        self.plate_detector = self.plate_settings = self.plate_pick_id = None
        self.depth_guard = None                   # set in main when the camera worker is present
        self.elbow_joint = 3                      # , . : null-space nudge on this joint (1-based) = elbow swivel
        self.elbow_rate = 0.4                     # rad/s while a key is held (terminal key repeat)
        self.imu, self.level, self.imu_calib_path = imu, level, imu_calib_path
        # IMU closed loop: OFF by default — the IMU calibrates the FK level (i / k) and is shown in
        # the HUD; control uses FK only. --imu-loop turns the real-time correction back on.
        self.imu_loop = bool(cfg.imu_loop)
        self.imu_mode = cfg.imu_mode if self.imu_loop else "off"
        self._cp_running = False                  # a level_checkpoint() is integrating right now
        self.n_checkpoints = 0
        self.level_ctrl = (wt901c.LevelController(level, cfg.imu_gain, cfg.imu_max_deg, rate_max_dps=cfg.imu_rate_dps,
                                                  v_gate=cfg.imu_v_gate, w_gate=cfg.imu_w_gate, deadband_deg=cfg.imu_deadband_deg)
                           if (self.imu_loop and imu is not None and level is not None) else None)
        self.camera, self.detector, self.tag_size = camera, detector, tag_size
        self.T_tool_cam = T_TOOL_CAM_DEFAULT if T_tool_cam is None else np.asarray(T_tool_cam, float)
        self.gripper = gripper
        self.source, self.hud = source, hud
        # tool axis that must point up when level. Nominal: the puck's "up" column of the
        # mouse map. Once the IMU level reference exists (i after k), the IMU-measured axis
        # replaces it so the FK-based LOCK target coincides with "flat as it rested".
        self.a_up_nominal = cfg.M @ np.array([0.0, 0.0, 1.0])
        self.a_up_nominal /= np.linalg.norm(self.a_up_nominal)
        self.a_up_tool = self.a_up_nominal.copy()
        if self.level is not None:
            if setup is not None and setup.imu_calibrated and getattr(level, "a_up_tool", None) is not None:
                self.a_up_tool = np.asarray(level.a_up_tool, float) / np.linalg.norm(level.a_up_tool)
            self.level.a_up_tool = self.a_up_tool.copy()

        self.v = np.zeros(6)
        self.locked = True
        self.fine = False
        self._fine_key = False
        self.hold = False
        self.buttons_prev = [0, 0]
        self.episode = self.path = None
        self.last_station = None
        self.n_stations = 0
        self._last_pick = None
        self.quit = False
        self.n_overrun = 0
        self.late_max = 0.0                       # worst lateness of a 100 Hz cycle start [s]
        self.n_reject_run = 0                     # consecutive IK rejections (deadlock watchdog)
        self._digit_buf, self._digit_t = "", 0.0  # multi-digit tag id entry
        self._recent_p = []                       # last ~10 s of TCP positions (insertion-axis estimate for h / j)
        self._sat_since, self._sat_warned = 0.0, 0.0
        self.n_deadlocks = 0
        self._last_hud = 0.0
        self._last_overlay = 0.0
        self._last_tags = {}
        self.rail = None                          # rail_remote.RailRemote / RailLocal (--rail-listen / --rail-port)
        self._rail_armed_t = 0.0                  # x pressed: the next 1..4 within 3 s moves the rail
        self.control = None                       # control_link.ControlServer (--control-listen, tools/gui_pc.py)
        self._estop_release_req = False           # set by the panel link thread, done by the loop (step)
        self.cycle_pairs, self.cycle_repeat = [], 1   # --cycle / the panel's cycle field
        self._cycle_stop = False                  # panel: stop after the current pair (link thread)
        self._cycle_tag = None                    # "1/2 pick pick_30" while a cycle runs (status / panel)
        self.cycle_release_mm = 10.0              # cycle release: jaws this much wider than the grip
        self.cycle_grip_mm = 10.0
        self.cycle_grip_pct = 12.0                # cycle grip output % (g uses CLOSE_PWM_PCT 7; 7 closed too slowly)
        self.inner_grip = {"pick_29"}            # picks gripped from inside (disk lid): close on the way, open to grip
        self.cycle_inner_mm = 10.0
        self.inner_close_delay_s = 3.0            # user 2026-12-20: closing right at the start was too early
        self._pair_place, self._inner_place, self._gap_restore = {}, None, None                 # cycle pick: close at most this much (nothing held = go on)
        self.hover_at = {}                        # station → H re-teaches its hover this many m above the grasp pose
        self.lift_up = {}                         # station → u is a straight world-up lift of this many m only
        self.du_v = 0.02                          # d / u speed [m/s] (--du-speed; 10 mm/s until 2026-12-22)
        self._t_step = time.monotonic()           # last 100 Hz cycle (older = the loop is inside a blocking move)
        self._busy_what = None                    # what that blocking move is (wizards)
        self._stations_cache, self._stations_t = [], 0.0
        self.s.on_resync = self._after_resync
        self._sync_target()

    # ---- target bookkeeping -------------------------------------------------
    @property
    def p(self):
        return self.s.p

    @property
    def R(self):
        return self.s.R

    def _level_filter(self, R, v_lin, v_ang, dt):
        if self.imu_mode == "checkpoint" and not self._cp_running:
            # between checkpoints the correction is held (folded into the target after each one);
            # keep the HUD tilt fresh
            t = self.level.tilt_deg(self.imu.latest()) if self.level is not None else None
            if t is not None:
                self.level_ctrl.last_tilt_deg = t
            self.level_ctrl.active = False
            return self.level_ctrl.R_corr @ R
        # anti-windup: only when the IK has been rejecting for a while (not on a single miss) stop
        # integrating and unwind the correction gently, so a demand the wrist cannot meet cannot lock
        # every move — single rejections leave the correction untouched (no flicker)
        if self.n_reject_run >= 20:
            rv = log_rot(self.level_ctrl.R_corr)
            self.level_ctrl.R_corr = exp_rot(0.97 * rv)
            return self.level_ctrl.R_corr @ R
        R_out = self.level_ctrl.update(self.imu.latest(), R, v_lin, v_ang, dt)
        if self.level_ctrl.saturated:
            self._sat_since = self._sat_since or time.monotonic()
            if time.monotonic() - self._sat_since > 3.0 and time.monotonic() - self._sat_warned > 10.0:
                self._sat_warned = time.monotonic()
                print(f"[teleop] IMU correction saturated at {self.cfg.imu_max_deg:.0f}° for 3 s while the IMU still reports "
                      f"{self.level_ctrl.last_tilt_deg:.1f}° tilt — the IMU reference/mount no longer matches the arm "
                      "(IMU moved on the tool?). Re-do i (tool FLAT on the table) then k.")
        else:
            self._sat_since = 0.0
        return R_out

    def level_checkpoint(self, why="", force=False):
        """Level the tool on the IMU once, now, while standing still: run the IMU integrator (gain
        imu_cp_gain) until the tilt stays under imu_cp_tol_deg for imu_cp_hold_s (or imu_cp_timeout_s),
        fold the correction into the target and stop. Called at the hover after a station move and
        right before a descent (--imu-checkpoint), or by key L (force: also in FREE / while the loop
        is held). Returns the final tilt [deg] or None when nothing could be measured."""
        if self.level_ctrl is None or self.imu is None or self.level is None or self.level.u_ref_imu is None:
            if force:
                print("[level] checkpoint needs --imu-loop/--imu-checkpoint and an IMU level reference (i)")
            return None
        if not force and not self.locked:
            return None
        self.v[:] = 0.0
        ctrl = self.level_ctrl
        saved = (ctrl.gain, ctrl.deadband_deg, self.s.R_filter)
        ctrl.gain, ctrl.deadband_deg = self.cfg.imu_cp_gain, 0.0
        self._cp_running = True
        self.s.R_filter = self._level_filter
        t0 = time.monotonic()
        tilt0 = self.level.tilt_deg(self.imu.latest())
        tilt, ok_since, n_static = None, None, 0
        try:
            while time.monotonic() - t0 < self.cfg.imu_cp_timeout_s:
                self.s.track(self.s.p, self.s.R)           # v = 0 → the controller integrates when the IMU is still
                self.s.update_measurement()
                if ctrl.active:
                    n_static += 1
                tilt = ctrl.last_tilt_deg
                if tilt is not None and tilt < self.cfg.imu_cp_tol_deg:
                    ok_since = ok_since or time.monotonic()
                    if time.monotonic() - ok_since >= self.cfg.imu_cp_hold_s:
                        break
                else:
                    ok_since = None
                time.sleep(self.s.dt)
        finally:
            corr = math.degrees(float(np.linalg.norm(log_rot(ctrl.R_corr))))
            if not self.locked or self.level_frozen:
                # FREE (no FK re-levelling) or attitude hold (hover → d → g → u): the trim can live in the
                # target itself, where wizards see it
                self.s.R = orthonormalize(ctrl.R_corr @ self.s.R)
                ctrl.reset()
            # LOCK driving: the trim stays in R_corr; _level_filter applies it to every command, so the FK
            # re-levelling of the target does not erase it
            ctrl.gain, ctrl.deadband_deg = saved[0], saved[1]
            self.s.R_filter = self._level_filter if self.locked else saved[2]
            self._cp_running = False
        self.n_checkpoints += 1
        dt_s = time.monotonic() - t0
        if n_static == 0:
            print(f"[level] checkpoint{(' ' + why) if why else ''}: IMU never reported 'still' in {dt_s:.1f} s — no correction "
                  f"(tilt {tilt0 if tilt0 is None else round(tilt0, 2)}°)")
        else:
            print(f"[level] checkpoint{(' ' + why) if why else ''}: tilt {tilt0:.2f}° → {tilt:.2f}° in {dt_s:.1f} s, "
                  f"attitude corrected {corr:.2f}°" + ("" if (tilt is not None and tilt < self.cfg.imu_cp_tol_deg) else "  (timeout)"))
        return tilt

    def _freeze_level(self, why=""):
        """Hold the IMU leveling loop: fold the accumulated correction into the
        target (no jump) and stop integrating. Used from the tag-aligned hover
        pose through descend / grip / lift, so contact with a jig cannot be
        'corrected' into a fight."""
        if self.level_frozen:
            return
        if self.level_ctrl is not None and self.imu_mode == "checkpoint":
            pass                                  # trim stays in R_corr (constant) — nothing integrates anyway
        elif self.level_ctrl is not None:
            self.s.R = orthonormalize(self.level_ctrl.R_corr @ self.s.R)
            self.level_ctrl.reset()
            self.s.R_filter = None
            print(f"[teleop] IMU leveling HELD{(' — ' + why) if why else ''}")
        self.level_frozen = True                  # also: attitude hold (yaw lock, no re-leveling) during d / g / u
        self._hold_p = self.p.copy()              # where the hold began: driving > hold_release_m away releases it

    def _release_level(self, why=""):
        if not self.level_frozen:
            return
        self.level_frozen = False
        if self.level_ctrl is not None:
            print(f"[teleop] IMU leveling resumed{(' — ' + why) if why else ''}")

    def _sync_target(self, fold=True):
        """Refresh the teleop target. fold=True: the IMU correction accumulated so far is folded
        into the target before the controller restarts from zero, so the commanded attitude does
        not jump; fold=False after a streamer re-sync (the target is already the measured pose)."""
        self.v[:] = 0.0
        if self.level_ctrl and self.imu_mode == "checkpoint":
            # wizards fold the trim at their start (_wizard_begin); whatever is left here belongs to a target
            # that is being re-derived from the arm (re-sync / joint move) → drop it, never fold a stale trim
            self.level_ctrl.reset()
        elif self.level_ctrl and not self.level_frozen:
            if fold:
                self.s.R = orthonormalize(self.level_ctrl.R_corr @ self.s.R)
            self.level_ctrl.reset()
        self._f0 = self._horizontal_forward(self.R)       # yaw reference for the HUD
        if self.level_frozen:
            # the hold's "hover" is where the automatic move ended, not where it began: otherwise a go-back /
            # replay of 20-60 cm released the hold right after the tag alignment (IMU loop re-tilted the tool
            # before d — place accuracy, 2026-12-08)
            self._hold_p = self.p.copy()
        tilt = self._tilt(self.R)
        if self.locked and tilt > math.radians(10):
            self.locked = False
            print(f"[teleop] tool is {math.degrees(tilt):.1f} deg off level — starting in FREE "
                  "(press l to lock; it glides level)")
        print(f"[teleop] synced: p={np.round(self.p, 3)} rpy={np.round(np.degrees(rpy_of(self.R)), 1)} "
              f"deg  mode={'LOCK' if self.locked else 'FREE'}")

    def _after_resync(self):
        self._sync_target(fold=False)

    def _tilt(self, R):
        b = R @ self.a_up_tool
        return math.acos(max(-1.0, min(1.0, float(b @ self.s.up))))

    def _horizontal_forward(self, R):
        f = R @ (self.cfg.M @ np.array([1.0, 0.0, 0.0]))
        f = f - self.s.up * float(f @ self.s.up)
        n = np.linalg.norm(f)
        return f / n if n > 1e-6 else None

    def _yaw_deg(self):
        f = self._horizontal_forward(self.R)
        if f is None or getattr(self, "_f0", None) is None:
            return float("nan")
        return math.degrees(math.atan2(float(np.cross(self._f0, f) @ self.s.up), float(self._f0 @ f)))

    # ---- one cycle ------------------------------------------------------------
    def step(self, dt, t_now):
        cfg = self.cfg
        self._t_step = time.monotonic()
        axes, buttons = self.mouse.read()
        if axes is None or (time.monotonic() - self.mouse.last_t) > 0.25 and np.any(np.abs(axes) > 0.02):
            axes = np.zeros(6)                      # device gone → stop, don't coast
        if buttons is None:
            buttons = self.buttons_prev
        self._handle_buttons(buttons)
        self._handle_keys()
        if self.quit:
            return
        if not self.s.update_measurement(t_now):
            return                                  # resynced this cycle
        if self._estop_release_req:
            self._estop_release_req = False
            if self.s.estop.is_set():
                self.s.estop_release()
                self._sync_target(fold=False)
                print("[teleop] E-STOP released — the puck and the keys work again (target = where the arm is)")
        if self.s.estop_active():                   # latched: hold still, the puck does nothing
            self.v[:] = 0.0
            self._digit_buf = ""
            self.s.send()
            return

        # puck → desired twist (base frame)
        u = _shape(axes, cfg.deadband, cfg.expo)
        if self.hold:
            u[:] = 0.0
        scale = cfg.fine_scale if self.fine else 1.0
        v_in, w_in = u[:3] * cfg.v_lin_max * scale, u[3:] * cfg.v_ang_max * scale
        if cfg.frame == "tool":
            v_des, w_des = self.R @ (cfg.M @ v_in), self.R @ (cfg.M @ w_in)
        else:
            v_des, w_des = cfg.M @ v_in, cfg.M @ w_in
        if self.locked:
            w_des = self.s.up * float(w_des @ self.s.up)
        if self.yaw_locked or (self.yaw_lock_on_hold and self.level_frozen):
            w_des[:] = 0.0                          # orientation fully held: no twist either
            self.v[3:] = 0.0                        # and no coasting of an earlier twist
        self.v[:3] = _slew(self.v[:3], v_des, cfg.a_lin_max, dt)
        self.v[3:] = _slew(self.v[3:], w_des, cfg.a_ang_max, dt)

        # integrate the target
        p_new = self.p + self.v[:3] * dt
        R_new = exp_rot(self.v[3:] * dt) @ self.R
        # the hold is for the hover → d → g → u sequence; once you drive away from the hover with the puck
        # the IMU loop comes back on its own (otherwise the attitude drifts until the next u / s)
        if (self.level_frozen and getattr(self, "_hold_p", None) is not None
                and float(np.linalg.norm(p_new - self._hold_p)) > self.cfg.hold_release_m):
            self._release_level(f"drove {np.linalg.norm(p_new - self._hold_p)*1e2:.0f} cm from the hover")
        if self.locked and not self.level_frozen:
            R_new = self._level_step(R_new, dt)
        R_new = orthonormalize(R_new)

        # IMU closed-loop leveling is the streamer's orientation filter (LOCK only)
        self.s.R_filter = (self._level_filter if (self.level_ctrl is not None and self.locked
                                                  and (not self.level_frozen or self.imu_mode == "checkpoint"))
                           else None)
        imu_row = None
        if self.imu is not None:
            smp = self.imu.latest()
            tilt = self.level.tilt_deg(smp) if self.level else None
            imu_row = dict(imu_accel=smp.accel.copy(), imu_gyro=smp.gyro.copy(),
                           imu_angle=smp.angle.copy(), imu_tilt_deg=np.nan if tilt is None else tilt)

        ok = self.s.track(p_new, R_new)
        if ok:
            self._recent_p.append(self.s.p.copy())
            if len(self._recent_p) > 1000:
                del self._recent_p[:500]
        if self.path_rec is not None and (not self.path_rec["t"] or t_now - self.path_rec["t"][-1] >= 0.05):
            self.path_rec["t"].append(t_now)                       # 20 Hz joint trajectory of your drive
            self.path_rec["q"].append(self.s.q_cmd.copy())
        self.n_reject_run = self.n_reject_run + 1 if not ok else 0
        if self.n_reject_run >= 50:
            # 0.5 s of nothing but rejections: the target has become unreachable from here (joint
            # limit / wound-up correction / level demand). Do what a restart does: target := the
            # arm's actual pose, IMU correction := 0, velocity := 0 — then the puck works again.
            self.n_deadlocks += 1
            self.n_reject_run = 0
            print(f"[teleop] IK deadlock ({self.s.last_reject}) — re-synced the target to the arm "
                  f"(#{self.n_deadlocks}); if it repeats here, use , . to turn the elbow or l for FREE")
            if self.level_ctrl is not None:
                self.level_ctrl.reset()
            self.resync()
            return
        if not ok:
            self.v *= 0.5
            if self.s.n_ik_fail % 50 == 1:
                print(f"[teleop] IK rejected ({self.s.last_reject}) — holding")

        if self.episode is not None or self.path is not None:
            row = dict(t=t_now, q_cmd=self.s.q_cmd.copy(), q_meas=self.s.q_meas.copy(),
                       p=self.p.copy(), rpy=np.array(rpy_of(self.R)), R=self.R.ravel().copy(),
                       R_sent=self.s.R_sent.ravel().copy(), mouse=axes.copy(), v_base=self.v.copy(),
                       locked=int(self.locked), fine=int(self.fine),
                       buttons=np.array(list(buttons)[:2] + [0, 0], int)[:2], ik_ok=int(ok),
                       gripper_open=int(self.gripper.is_open) if self.gripper else -1)
            if imu_row:
                row.update(imu_row)
            if self.episode is not None:
                self.episode.add(**row)
            if self.path is not None:
                self.path.add(**row)
        if self.hud and t_now - self._last_hud > 1.0:
            self._last_hud = t_now
            self._print_hud()
        if self.camera is not None and hasattr(self.camera, "latest") and t_now - self._last_overlay > 0.2:
            self._last_overlay = t_now
            self._update_overlay(self.camera.latest())

    def _level_step(self, R, dt):
        b = R @ self.a_up_tool
        c = max(-1.0, min(1.0, float(b @ self.s.up)))
        tilt = math.acos(c)
        if tilt < 1e-6:
            return R
        axis = np.cross(b, self.s.up)
        n = np.linalg.norm(axis)
        if n < 1e-9:
            axis = np.cross(self.s.up, [0.0, 0.0, 1.0])
            if np.linalg.norm(axis) < 1e-6:
                axis = np.cross(self.s.up, [0.0, 1.0, 0.0])
            n = np.linalg.norm(axis)
        return exp_rot(axis / n * min(tilt, self.cfg.level_rate * dt)) @ R

    def _print_hud(self):
        print("[hud] " + "  ".join(self._hud_parts()))

    def _hud_parts(self):
        parts = (["E-STOP (release: E / panel)"] if self.s.estop.is_set() else []) + [f"{'LOCK' if self.locked else 'FREE'}{'/fine' if self.fine else ''}",
                 f"p={np.round(self.p, 3)}", f"yaw={self._yaw_deg():+.1f}"]
        if self.level_ctrl and self.level_ctrl.last_tilt_deg is not None:
            corr = math.degrees(float(np.linalg.norm(log_rot(self.level_ctrl.R_corr))))
            parts.append(f"imu tilt={self.level_ctrl.last_tilt_deg:.2f}° corr={corr:.2f}°"
                         f"{'*' if self.level_ctrl.active else ''}{' SAT' if self.level_ctrl.saturated else ''}"
                         + (" (checkpoint; L)" if self.imu_mode == "checkpoint" else ""))
        elif self.imu is not None and self.level is not None and self.level.u_ref_imu is not None:
            t = self.level.tilt_deg(self.imu.latest())
            parts.append((f"imu tilt={t:.2f}° (ref set; LOCK to correct)" if self.imu_loop else f"imu tilt={t:.2f}° (monitor)")
                         if t is not None else f"imu {self.imu.rate_hz():.0f} Hz (no sample)")
        if self.imu is not None and self.level is not None:
            smp = self.imu.latest()
            age = time.monotonic() - smp.t_accel if smp.t_accel else float("inf")
            if not getattr(self.imu, "connected", True):
                parts.append("IMU LOST (USB) — reconnecting")
            elif age > 1.0:
                parts.append(f"IMU STALE {age:.0f}s")
            elif not self.level.static:
                parts.append("IMU moving")
        elif self.imu is not None:
            parts.append(f"imu {self.imu.rate_hz():.0f} Hz (NOT calibrated: i flat on table, then k)")
        if self._last_tags:
            parts.append("tags " + ",".join(str(k) for k in self._last_tags))
        health = getattr(self.camera, "health", None)
        if health is not None:
            ok, why = health()
            cs = self.camera.stats.summary() if hasattr(self.camera, "stats") else None
            if not ok:
                parts.append(f"VISION DOWN: {why}")
            elif cs is not None:
                parts.append(f"{'vision' if getattr(self.camera, 'mode', '') == 'remote' else 'cam'} "
                             f"{cs['result_fps']:.0f}/{cs['grab_fps']:.0f} fps {cs['lat_ms_mean']:.0f} ms")
        if not getattr(self.mouse, "connected", True):
            parts.append("PUCK LOST (USB) — holding")
        if self.gripper is not None and hasattr(self.gripper, "status_line"):
            parts.append(self.gripper.status_line)
        if self.rail is not None:
            parts.append(self.rail.status_line())
        if self.level_frozen:
            parts.append("IMU HELD" if self.level_ctrl is not None else "ATTITUDE HOLD")
        if self.yaw_locked or (self.yaw_lock_on_hold and self.level_frozen):
            parts.append("YAW-LOCK")
        if self.path_rec is not None and self.path_rec["t"]:
            parts.append(f"REC drive from {self.path_rec['from']} {self.path_rec['t'][-1]-self.path_rec['t'][0]:.0f}s")
        return parts

    # ---- button panel (control_link, tools/gui_pc.py) ------------------------
    def control_status(self):
        """Snapshot for the button panel; runs on the link thread (reads only)."""
        now = time.monotonic()
        if now - self._stations_t > 2.0:
            import stations as _stn  # noqa: WPS433
            self._stations_cache, self._stations_t = _stn.list_stations(), now
        busy = now - self._t_step > 0.3
        rail = None
        if self.rail is not None:
            ok, why = self.rail.health()
            rail = dict(line=self.rail.status_line(), up=ok, why=why, pos=self.rail.pos, busy=self.rail.busy())
        vision = None
        if self.camera is not None and getattr(self.camera, "health", None) is not None:
            ok, why = self.camera.health()
            vision = dict(up=ok, why=why)
        rec = self.path_rec
        return dict(
            estop=self.s.estop.is_set(),
            busy=busy, busy_what=((f"[cycle {self._cycle_tag}] " if self._cycle_tag else "")
                                  + (self._busy_what or "automatic move")) if busy else None,
            cycle=self._cycle_tag,
            mode="LOCK" if self.locked else "FREE", fine=bool(self.fine), hold=bool(self.hold),
            yaw_locked=bool(self.yaw_locked), level_frozen=bool(self.level_frozen),
            p=[round(float(v), 4) for v in self.p], yaw=round(self._yaw_deg(), 1),
            hud="  ".join(self._hud_parts()),
            gripper=(self.gripper.status_line if self.gripper is not None and hasattr(self.gripper, "status_line")
                     else None),
            gripper_ok=self.gripper is not None, rail=rail, vision=vision, camera=self.camera is not None,
            rec=(dict(src=rec["from"], s=round(rec["t"][-1] - rec["t"][0], 1) if rec["t"] else 0.0)
                 if rec is not None else None),
            recording=dict(path=self.path is not None, episode=self.episode is not None),
            stations=list(self._stations_cache), last_station=getattr(self.last_station, "name", None),
            digits=self._digit_buf, imu=self.imu is not None, imu_mode=self.imu_mode,
            puck=bool(getattr(self.mouse, "connected", True)))

    def control_pose(self):
        """~20 Hz for the PC's 3D view: measured / commanded joints [rad] and world up (base frame)."""
        return dict(q=[round(float(v), 4) for v in self.s.q_meas], qc=[round(float(v), 4) for v in self.s.q_cmd],
                    up=[round(float(v), 4) for v in self.s.up])

    def _control_cmd(self, msg):
        """Panel commands that are not keys (run on the loop thread, like a key)."""
        if self.s.estop.is_set() and msg.get("cmd") in ("rail_jog", "cycle"):
            print(f"[teleop] E-STOP is latched: {msg.get('cmd')} ignored — release first")
            return
        if msg.get("cmd") == "cycle":
            try:
                pairs = self.parse_cycle(msg.get("spec"))
                rep_n = max(1, min(int(msg.get("repeat") or 1), 100))
            except (ValueError, TypeError) as e:
                print(f"[cycle] not started: {e}")
                return
            self.cycle_pairs, self.cycle_repeat = pairs, rep_n
            self.run_cycle()
            return
        if msg.get("cmd") == "rail_jog":
            self.rail_jog(msg.get("dir"), msg.get("s"))
            return
        if msg.get("cmd") != "delete_station":
            print(f"[control] unknown command {msg.get('cmd')!r}")
            return
        import stations as _stn  # noqa: WPS433
        name = str(msg.get("name", ""))
        if self.path_rec is not None and self.path_rec.get("from") == name:
            print(f"[teleop] {name} NOT deleted: the drive from it is being recorded (finish with w / j first)")
            return
        try:
            moved = _stn.trash_station(name)
        except (ValueError, OSError) as e:
            print(f"[teleop] delete {name} failed: {e}")
            return
        if getattr(self.last_station, "name", None) == name:
            self.last_station = None
        self._stations_t = 0.0                    # the panel's list refreshes now
        where = " + ".join(sorted({os.path.relpath(os.path.dirname(b), DATA_DIR) for _, b in moved}))
        print(f"[teleop] {name} deleted with {len(moved) - 1} path/recipe file(s) "
              f"({', '.join(os.path.basename(a) for a, _ in moved[1:]) or 'none'}) — moved to src/data/{where} (move back to restore)")

    def control_urgent(self, what):
        """Link thread: actions that must work even while the loop is blocked."""
        if what == "arm_stop":
            self.s.estop.set()                    # the streaming thread freezes the arm within one 10 ms cycle
            if self.rail is not None:
                self.rail.stop()                  # the arm rides on the rail: a replay may be moving it
            print("[teleop] ARM E-STOP (button panel): automatic move aborted, arm held where it is"
                  + (", rail stopped" if self.rail is not None else "") + " — puck / keys locked until released")
            return
        if what == "cycle_stop":
            self._cycle_stop = True
            print("[cycle] stop requested — ends after the current pick & place (part placed); E-stop to stop now")
            return
        if what == "arm_release":
            self._estop_release_req = True        # done by the loop thread (it owns the streamer target)
            return
        if what == "rail_stop":
            if self.rail is None:
                print("[teleop] no rail to stop")
                return
            self.rail.stop()
            print("[teleop] rail STOP (button panel)")
        else:
            print(f"[control] unknown urgent action {what!r}")

    # ---- UI ----------------------------------------------------------------
    def _handle_buttons(self, buttons):
        b = list(buttons) + [0, 0]
        self.fine = bool(b[0]) or self._fine_key
        if b[1] and not self.buttons_prev[1]:
            self.toggle_lock()
        self.buttons_prev = b[:2]

    def _commit_digits(self):
        """Act on the collected digits: '0' = list stations, else go to the station of that tag id."""
        import stations as stn  # noqa: WPS433
        buf, self._digit_buf = self._digit_buf, ""
        print()
        tid = int(buf)
        if tid == 0:
            names = stn.list_stations()
            print("[teleop] stations: " + (", ".join(
                f"{n} (tags {', '.join(str(a.tag_id) for a in stn.Station.load(n).all_anchors) or '-'})" for n in names)
                if names else "none"))
            return
        hits = [n for n in stn.list_stations() if n.endswith(f"_{tid}")]
        if not hits:
            print(f"[teleop] no station for tag {tid} (saved: {', '.join(stn.list_stations()) or 'none'})")
            return
        name = self._choose_station(hits) if len(hits) > 1 else hits[0]
        self.go_back_to_station(name)

    def _choose_station(self, hits):
        """Several stations on one tag (pick_30 and place_30): the one with a recorded drive from the
        station we are at (either direction), else the one we are at (re-align), else the other kind
        (at a pick → the place, at a place → the pick), else the first."""
        import stations as stn  # noqa: WPS433
        cur = getattr(self.last_station, "name", None)
        why, name = None, None
        if cur is not None:
            for n in hits:
                if n == cur:
                    continue
                try:
                    rec, _ = stn.load_path_any(cur, n)
                except (OSError, ValueError, KeyError):
                    rec = None
                if rec is not None:
                    why, name = f"recorded drive from {cur}", n
                    break
            if name is None and cur in hits:
                why, name = "the station we are at", cur
            if name is None:
                want = "place_" if cur.startswith("pick_") else "pick_" if cur.startswith("place_") else None
                for n in hits:
                    if want and n.startswith(want):
                        why, name = f"after {cur}", n
                        break
        if name is None:
            why, name = "first", hits[0]
        print(f"[teleop] tag has several stations {hits} — using {name} ({why})")
        return name

    def _handle_keys(self):
        if self.keys is None and self.control is None:
            return
        if self._digit_buf and time.monotonic() - self._digit_t > 0.6:
            self._commit_digits()
        if self.control is not None:
            cmd = self.control.poll_cmd()
            if cmd:
                self._control_cmd(cmd)
                return
        k = self.keys.poll() if self.keys is not None else None
        if not k and self.control is not None:
            k = self.control.poll()
        if not k:
            return
        if self.s.estop.is_set() and k not in ("E", "s", "X", "q"):
            print(f"[teleop] E-STOP is latched: {k!r} ignored — release first (panel button, or key E)")
            return
        actions = {"l": self.toggle_lock, "S": self.resync, "p": self.save_point,
                   "t": self.save_station, "a": self.set_approach,
                   "r": lambda: self.toggle_record("path"), "e": lambda: self.toggle_record("episode"),
                   "g": self.gripper_toggle, "o": lambda: self.gripper_toggle(True),
                   "G": lambda: self.gripper_toggle(False), "i": self.imu_set_level, "k": self.imu_fit_mount,
                   "V": self.save_camera_frame, "v": self.show_tags, "m": self.mouse_map, "c": self.camera_fit,
                   "b": self.go_back_to_station, "h": lambda: self.teach_hover("pick"), "j": lambda: self.teach_hover("place"),
                   "H": lambda: self.teach_hover(pose_only=True),
                   "w": self.save_mid, "d": self.descend, "u": self.lift,
                   "L": lambda: self.level_checkpoint("(key L)", force=True),
                   "x": self.rail_arm, "s": self.rail_stop, "X": self.rail_stop,
                   "E": self.estop_release_key, "C": self.run_cycle, "R": self.record_drive}
        if self._rail_armed_t and k != "x":
            armed, self._rail_armed_t = time.monotonic() - self._rail_armed_t < 3.0, 0.0
            if armed and k in "0123456789":
                # a digit right after x is a rail key, never a tag id: with no rail (or a wrong digit)
                # it must not send the arm to a station
                if self.rail is None:
                    print(f"[teleop] x{k}: no rail — ignored (the arm does not move)")
                elif k in "1234":
                    self.rail_key(k)
                else:
                    print(f"[teleop] x{k}: rail sensors are 1 / 2 / 3 / 4 — ignored")
                return
        if k in actions:
            actions[k]()
        elif k in "0123456789":
            # multi-digit tag ids: digits are collected for 0.6 s (or until Enter), then acted on
            self._digit_buf += k
            self._digit_t = time.monotonic()
            print(f"\r[teleop] tag {self._digit_buf}_  (Enter = go, or wait)      ", end="", flush=True)
        elif k in "\r\n":
            if self._digit_buf:
                self._commit_digits()
        elif k in "[]":
            if self.gripper is None or not hasattr(self.gripper, "jog"):
                print("[teleop] gap jog needs the XL430 gripper (--xl430)")
            else:
                self.gripper.jog(-5.0 if k == "[" else 5.0)
        elif k in ",.":
            self.nudge_elbow(-1.0 if k == "," else 1.0)
        elif k == "y":
            self.yaw_locked = not self.yaw_locked
            print(f"[teleop] yaw lock {'ON — orientation fully held, puck twist ignored' if self.yaw_locked else 'OFF'}")
        elif k == "n":
            self.set_posture_pref()
        elif k == "N":
            self.set_posture_pref(reset=True)
        elif k == "f":
            self._fine_key = not self._fine_key
            print(f"[teleop] fine mode {'ON' if self._fine_key else 'OFF'}")
        elif k == " ":
            self.hold = not self.hold
            print(f"[teleop] {'HOLD' if self.hold else 'resume'}")
        elif k == "q":
            self.quit = True

    # ---- rail -------------------------------------------------------------------
    def rail_arm(self):
        """x: the next key 1 / 2 / 3 / 4 (within 3 s) sends the rail to that photo sensor."""
        self._rail_armed_t = time.monotonic()     # also with no rail: the digit after x is swallowed, not a tag id
        if self.rail is None:
            print("[teleop] no rail — start with --rail-listen HOST:PORT (Uno on the PC, tools/rail_pc.py) or --rail-port auto")
            return
        print(f"[teleop] rail ({self.rail.status_line()}): 1 = SW1 (up end)  2 = SW2  3 = SW3  4 = SW4 (down end) within 3 s;  s = stop")

    def rail_key(self, k):
        rec = self.path_rec
        pos0 = self.rail.pos
        ev = None

        def done(job):
            here = job.get("stopped_at")                  # s between sensors: a spot the replay can reach again
            import rail_remote as rr  # noqa: WPS433
            if ev is not None:
                ev.update(i_d=len(rec["t"]), t_d=time.monotonic(), ok=bool(job["ok"] or here),
                          ran_s=round(float(job.get("ran_s") or 0.0), 2))
                if here:
                    d, secs, _ = rr.parse_pos(here)[1][-1]
                    ev.update(to=here, via=[d, secs])
            if here:
                print(f"\n[teleop] rail stopped at {rr.label(here)}"
                      + ("  — recorded: the replay stops the rail here too" if ev is not None else
                         "  — position kept (a station or drive taught here replays it)"))
                return
            print(f"\n[teleop] rail {'OK' if job['ok'] else 'FAILED'}: {job['msg']}"
                  + ("" if job["ok"] or ev is None else "  — the drive being recorded is now unusable (re-teach it)"))
        if rec is not None and pos0 is None:
            print("[teleop] rail position unknown — a rail move inside a recorded drive needs a known start; not moving")
            return
        job, msg = self.rail.start(f"sw{k}", on_done=done)
        if job is not None and rec is not None:
            ev = dict(i_s=len(rec["t"]), i_d=None, t_s=time.monotonic(), t_d=None, ok=True,
                      cmd=job["cmd"], **{"from": pos0, "to": job["target"]})
            rec.setdefault("rail_events", []).append(ev)
        print(f"[teleop] {msg}" + ("  — the arm stays free meanwhile, s = stop" if job else "")
              + (f"  [recorded in the drive from {rec['from']}]" if ev is not None else ""))

    def rail_jog(self, d, secs):
        """Panel ▲u / ▼d: a short timed move (no sensor needed) — e.g. the rail ran past an end sensor.
        Position becomes unknown afterwards unless it ends on a sensor. Not inside a recorded drive."""
        if self.rail is None:
            print("[teleop] rail jog: no rail")
            return
        try:
            secs = float(secs)
        except (TypeError, ValueError):
            secs = 0.0
        if d not in ("u", "d") or not 0.05 <= secs <= 10.0:
            print(f"[teleop] rail jog {d!r} {secs}: needs u/d and 0.05..10 s")
            return
        if self.path_rec is not None:
            print("[teleop] rail jog NOT sent: a drive is being recorded (use x1..x4, or finish with w / j first)")
            return
        job, msg = self.rail.start(f"{d},{secs:g}")
        print(f"[teleop] rail jog {'up (u)' if d == 'u' else 'down (d)'} {secs:g} s: {msg}"
              + ("  — position unknown afterwards unless it stops on a sensor; s = stop" if job else ""))

    def estop_release_key(self):
        """E: release the software E-stop (same as the panel's release button)."""
        if not self.s.estop.is_set():
            print("[teleop] E: no E-stop latched (the E-stop itself is the panel's red button / Esc there)")
            return
        self._estop_release_req = True

    def rail_stop(self):
        if self.rail is None:
            return
        self.rail.stop()
        print("[teleop] rail STOP (s sent)")

    def _rail_here(self, what):
        """Rail sensor to store with a station (None = no rail, or not standing at a sensor)."""
        if self.rail is None:
            return None
        why = ("is moving" if (self.rail.busy() or self.rail.moving) else
               "is down: " + self.rail.health()[1] if not self.rail.health()[0] else
               "position is unknown" if self.rail.pos is None else None)
        if why:
            print(f"[teleop] WARNING: rail {why} — {what} saved WITHOUT a rail position")
            return None
        return self.rail.pos

    def _rail_to(self, st, when):
        """The arm rides on the rail: bring the rail to the station's sensor with the arm standing still
        (moves recorded inside a drive are replayed by rail_path instead). → ok to continue."""
        need = getattr(st, "rail", None)
        if need is None or (self.rail is not None and self.rail.pos == need):
            return True
        if self.s.estop.is_set():
            print(f"[teleop] rail to {need} NOT sent: E-STOP is latched")
            return False
        if self.rail is None:
            print(f"[teleop] {st.name} was taught with the rail at {need} — no rail connected (--rail-listen / --rail-port); not going")
            return False
        print(f"[teleop] rail to {need} for {st.name} {when} (now {self.rail.pos or 'unknown'}; arm holds)")
        ok, msg = self.rail.goto(need, idle=self.s.hold)
        print(f"[teleop] rail {'at ' + need if ok else 'FAILED: ' + msg}")
        return ok

    def resync(self):
        self._release_level("resync")
        self.s.resync()                      # the streamer calls on_resync → _sync_target

    def nudge_elbow(self, sign):
        """, / . : swing the elbow through the null space (TCP pose stays). Hold the
        key — the terminal repeats it. Direction depends on the arm's configuration."""
        if self.s.n <= 6:
            print("[teleop] elbow nudge needs a 7-DoF arm")
            return
        d = np.zeros(self.s.n)
        d[self.elbow_joint - 1] = sign
        self.s.nudge_null(d, rate=self.elbow_rate, seconds=0.25)
        q = self.s.q_cmd
        print(f"\r[teleop] elbow {'-' if sign < 0 else '+'}  j{self.elbow_joint}={math.degrees(q[self.elbow_joint-1]):+.0f}°  "
              f"(q={np.round(np.degrees(q)).astype(int).tolist()})      ", end="")

    def set_posture_pref(self, reset=False):
        """n: from now on the free (null-space) motion drifts toward THIS posture
        instead of the joint mid-range — saved in the setup file. N: back to mid-range."""
        if reset:
            self.s.set_pref(None)
            if self.setup and "q_pref" in self.setup.d:
                self.setup.d.pop("q_pref")
                self.setup.save()
            print("[teleop] posture preference reset to joint mid-range")
            return
        self.s.set_pref(self.s.q_cmd)
        if self.setup:
            self.setup.set("q_pref", self.s.q_cmd, "posture preference (n)")
        print(f"[teleop] posture preference := current joints {np.round(np.degrees(self.s.q_cmd)).astype(int).tolist()} "
              f"— the elbow will settle here (drift {self.s.cfg.ns_rate:.2f} rad/s); saved")

    def toggle_lock(self):
        if self.locked and self.level_ctrl is not None:
            # fold the IMU correction into the target so FREE starts without a jump
            self.s.R = orthonormalize(self.level_ctrl.R_corr @ self.s.R)
            self.level_ctrl.reset()
            self.s.R_filter = None
        self.locked = not self.locked
        self.level_frozen = False
        print(f"[teleop] mode → {'LOCK (roll/pitch 0, yaw only)' if self.locked else 'FREE (6 DoF)'}")

    def gripper_toggle(self, open_=None):
        """g toggles; o opens, G grips (2026-12-18: separate buttons — the toggle could go the wrong way)."""
        if self.gripper is None:
            print("[teleop] no gripper (--gripper)")
            return
        now = time.monotonic()
        if now - getattr(self, "_t_grip_key", 0.0) < 0.5:     # repeats (held key / repeated clicks) are dropped
            self._t_grip_key = now
            return
        self._t_grip_key = now
        if open_ is None:
            self.gripper.toggle()
        else:
            self.gripper.set(bool(open_))
        print(f"[teleop] gripper → {'OPEN' if self.gripper.is_open else 'GRIP/CLOSE'}")

    # ---- saving ---------------------------------------------------------------
    def save_point(self):
        """Waypoint JSON. Uses the repo's nero_cli format when nero_ctrl is
        importable, otherwise a plain JSON with the same fields."""
        name = "sm_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        pose6 = list(self.p) + list(rpy_of(self.R))
        try:
            import waypoints as wpm  # noqa: WPS433
            rec = wpm.make_waypoint(name, description="spacemouse teleop",
                                    cartesian=wpm.cartesian_from_pose(pose6),
                                    joints_deg=wpm.joints_deg_from_rad(self.s.q_cmd),
                                    extra=dict(frame="base_link", rpy_convention="urdf Rz*Ry*Rx",
                                               source="spacemouse_teleop", locked=self.locked))
            path, _ = wpm.save_waypoint(rec)
        except ImportError:
            d = os.path.join(DATA_DIR, "waypoints")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, name + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(dict(name=name, xyz_m=pose6[:3], rpy_rad=pose6[3:], joints_rad=self.s.q_cmd.tolist(),
                               locked=self.locked, source="spacemouse_teleop"), f, indent=2)
        print(f"[teleop] point saved: {path}")

    def _tag_size_of(self, tag_id):
        f = getattr(self.detector, "size_for", None)
        return float(f(tag_id)) if f else self.tag_size

    def _vision_ok(self, what):
        """Before an automatic move that relies on the camera: is there a fresh view (and, in the
        distributed setup, a live PC link)? Prints the reason and returns False otherwise."""
        health = getattr(self.camera, "health", None)
        if health is None:
            return True
        ok, why = health()
        if not ok:
            print(f"[vision] {what}: NOT started — {why}")
        return ok

    def detect_tags(self):
        if self.camera is None or self.detector is None:
            return {}
        if hasattr(self.camera, "detect"):          # CameraWorker / FakeCamera
            tags = self.camera.detect()
        else:                                       # bare D405Camera
            color, depth = self.camera.frames()
            tags = self.detector.detect(color, depth)
        self._last_tags = tags
        self._update_overlay(tags)
        return tags

    def _update_overlay(self, tags):
        """Text for the live camera window: correction toward the last station."""
        if not hasattr(self.camera, "overlay"):
            return
        lines = [f"{'LOCK' if self.locked else 'FREE'}  p={np.round(self.p*1e3).astype(int).tolist()} mm"]
        st = self.last_station
        if st is not None and st.all_anchors:
            import visual_align as va  # noqa: WPS433
            sc = va.station_correction(st, tags, self.T_tool_cam)
            ids = "/".join(str(a.tag_id) for a in st.all_anchors)
            if sc:
                a, dp, rv = sc
                lines.append(f"{st.name} (tag {a.tag_id} of {ids}): {np.linalg.norm(dp)*1e3:.1f} mm  "
                             f"{math.degrees(np.linalg.norm(rv)):.2f} deg off  [b / 1-9 = go back + align]")
            else:
                lines.append(f"{st.name} (tags {ids}): none in view")
        else:
            lines.append("no station yet  [t = save station]")
        self.camera.overlay = lines

    def save_camera_frame(self):
        if not hasattr(self.camera, "latest_frame"):
            print("[camera] no D405 frame")
            return
        import cv2
        frame, _, _, timestamp = self.camera.latest_frame()
        if frame is None or time.monotonic() - timestamp > getattr(self.camera, "fresh_s", 0.4):
            print("[camera] no fresh D405 frame")
            return
        directory = os.path.join(DATA_DIR, "logs")
        os.makedirs(directory, exist_ok=True)
        filename = "hover_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"
        path = os.path.join(directory, filename)
        print(f"[camera] {path}" if cv2.imwrite(path, frame) else "[camera] saving image failed")

    def show_tags(self):
        import visual_align as va  # noqa: WPS433
        if self.camera is not None and not self._vision_ok("v (show tags)"):
            return
        tags = self.detect_tags()
        if not tags:
            print("[teleop] camera: no tag" if self.camera is not None else "[teleop] no camera (--camera)")
        for tid, d in tags.items():
            t = d.T_cam_tag[:3, 3] * 1e3
            px = getattr(d, 'tag_px', 0)
            print(f"[teleop] tag {tid}: {t[0]:+.1f} {t[1]:+.1f} {t[2]:+.1f} mm, {px:.0f} px, "
                  f"reproj {d.reproj_err_px:.2f} px" + ("  (SMALL — pose noisy)" if px and px < va.MIN_TAG_PX else ""))
        st = self.last_station
        if st is not None:
            import visual_align as va  # noqa: WPS433
            sc = va.station_correction(st, tags, self.T_tool_cam)
            if sc:
                a, dp, rv = sc
                print(f"[teleop] → to re-align with {st.name} (tag {a.tag_id}): move TCP {np.round(dp*1e3, 1)} mm, "
                      f"rotate {np.round(np.degrees(rv), 2)} deg (tool frame)")

    def save_station(self):
        import stations as stn  # noqa: WPS433
        if self.camera is not None and not self._vision_ok("t (save station with its tag snapshot)"):
            return
        existing = stn.list_stations()
        self.n_stations = max(self.n_stations, len(existing))
        self.n_stations += 1
        name = f"st_{self.n_stations:02d}"
        detection, detections = None, []
        tags = self.detect_tags()
        if getattr(tags, "unavailable", False):
            self.n_stations -= 1
            print(f"[teleop] station NOT saved: no camera data ({tags.reason})")
            return
        if tags:
            tid = min(tags, key=lambda k: np.linalg.norm(tags[k].T_cam_tag[:3, 3]))
            d = tags[tid]
            detection = (tid, self._tag_size_of(tid), d.T_cam_tag, d.reproj_err_px)
            detections = [(k, self._tag_size_of(k), v.T_cam_tag, v.reproj_err_px) for k, v in sorted(tags.items())]
        st = stn.make_station(name, self.s.q_cmd, self.p, self.R, self.locked, detection,
                              note=f"taught via {self.source}", detections=detections)
        st.rail = self._rail_here(f"station {name}")
        path = st.save()
        self.last_station = st
        n = int(name.split("_")[-1])
        print(f"[teleop] station {name} saved ({'rail ' + st.rail + ', ' if st.rail else ''}{'tags ' + ', '.join(str(d[0]) for d in detections) + ' (primary ' + str(detection[0]) + ')' if detection else 'NO tag'}): {path}"
              + (f"   [key {n} = go back to it]" if 1 <= n <= 9 else ""))

    def go_back_to_station(self, name=None):
        """b / 1-9: return to a station the safe way — joint move to a PRE-POSE
        (pre_back behind, pre_up above the taught pose, in the tool frame), then
        camera-align down onto whichever taught tag is in view. Prints the errors."""
        import stations as stn  # noqa: WPS433
        import visual_align as va  # noqa: WPS433
        if name is not None:
            try:
                st = stn.Station.load(name)
            except FileNotFoundError:
                print(f"[teleop] no station {name} (saved: {', '.join(stn.list_stations()) or 'none'})")
                return
        else:
            st = self.last_station
            if st is None:
                names = stn.list_stations()
                if not names:
                    print("[teleop] no station yet — press t over a tag first")
                    return
                st = stn.Station.load(names[-1])
        if self.camera is not None and st.anchor is not None and not self._vision_ok(f"go back to {st.name} + align"):
            return
        if self.rail is not None and self.rail.busy():
            print(f"[teleop] rail still moving ({self.rail.status_line()}) — wait, or s to stop it")
            return
        self._freeze_level("station move + tag alignment use the arm's FK; IMU loop resumes after u")
        if st.name.startswith("pick_"):
            self._last_pick = st.name      # a place taught next (j, then w) joins this pick, also after a restart
        if self.last_station is None:
            self.last_station = self._guess_last_station(st)     # e.g. right after a restart
        if self.last_station is not None and self.last_station.name != st.name:
            r = self.replay_transit(st)            # the recorded drive moves the rail where it was taught
            if r is not None:
                return
        if not self._rail_to(st, "before the arm moves"):
            self._release_level("rail")
            return
        self.last_station = st
        tags_s = ", ".join(str(a.tag_id) for a in st.all_anchors) or "no tag"
        self._wizard_begin(f"GO BACK to {st.name} (tags {tags_s}; "
                           + ("to the taught hover, then align)" if self.pre_back == 0 and self.pre_up == 0 else
                              f"pre-pose {self.pre_back*1e2:.0f} cm back, {self.pre_up*1e2:.0f} cm up)"))
        fwd_tool = self.cfg.M @ np.array([1.0, 0.0, 0.0])
        if st.anchor is None or self.camera is None:
            self.s.goto_joints(st.q_np, qdot=0.5)
            self.s.R, self.s.p = st.R_np.copy(), st.p_np.copy()
            self.s.hold(0.4)
            self._wizard_end()
            self._sync_target()
            print(f"[teleop] at {st.name} by joint replay ({'no tag snapshot' if st.anchor is None else 'no camera'}) — no align")
            return
        out = va.return_and_align(self.s, self.detect_tags, st, self.T_tool_cam, self.pre_back, self.pre_up,
                                  fwd_tool, self.a_up_tool, log=print, transit_m=self.transit_m,
                                  guard=self.depth_guard, cam_fwd_tool=np.asarray(self.T_tool_cam, float)[:3, 2])
        self.s.hold(0.4)
        res = out["result"]
        if out.get("path") == "blocked":
            self._wizard_end()
            self._sync_target()
            print(f"[teleop] {st.name}: transit stopped ({res.reason}). "
                  + ("Move the obstacle (or the arm) and press the key again." if out["path"] == "blocked"
                     else "Press the key again to retry; --transit-mm 0 falls back to a joint move."))
            return
        tags = self.detect_tags()
        sc = va.station_correction(st, tags, self.T_tool_cam)
        self._wizard_end()
        self._sync_target()
        moved = np.linalg.norm(self.s.p - st.p_np) * 1e3
        if out["anchor"] is None:
            print(f"[teleop] {st.name}: at the pre-pose but none of its tags ({tags_s}) in view "
                  f"(seen {sorted(tags) or 'none'}) — staying here, no align")
            return
        tail = (f"{np.linalg.norm(sc[1])*1e3:.2f} mm / {math.degrees(np.linalg.norm(sc[2])):.2f}°" if sc else "tag lost")
        print(f"[teleop] {st.name}: from the pre-pose {out['pre_cam_mm']:.1f} mm / {out['pre_cam_deg']:.1f}° away "
              f"(tag {out['anchor'].tag_id}) → align {res.iters} it → {tail}  "
              f"(TCP now {moved:.1f} mm from the taught pose) {'OK' if res.ok else 'FAIL: ' + res.reason}")

    def teach_hover(self, kind="pick", pose_only=False):
        """h = PICK, j = PLACE: the TCP is at the grasp / place pose now (tag probably
        not visible). Lift `hover_m` along world up, read the tag there, save that
        hover pose as station <kind>_<tag id> and the grasp pose as its approach.
        The drive since the previous teach is saved as the transit path; a new
        recording starts. Replay: <tag digit> → d → g → u.
        H (pose_only, 2026-12-11): the same for an EXISTING pick/place of the tag seen at the hover, but the
        recorded drives, mid point and recipes stay as they are (no path saved, no new recording)."""
        import stations as stn  # noqa: WPS433
        if pose_only:
            kind = "re-teach"
        import visual_align as va  # noqa: WPS433
        if self.camera is None:
            print(f"[teleop] {kind} teach needs the camera (--camera)")
            return
        if not self._vision_ok(f"{kind} teach"):
            return
        cur_name = getattr(self.last_station, "name", None)
        # per-station hover height (2026-12-20, disk place 30 mm): H at the grasp pose of that station
        hover_m = self.hover_m
        if pose_only and self.hover_at:
            at = cur_name if cur_name in self.hover_at else None
            if at is None:                    # e.g. driven there with the puck after a restart (2026-12-20)
                for n in self.hover_at:
                    try:
                        if n in stn.list_stations() and self._near_station(stn.Station.load(n)):
                            at = n
                            break
                    except Exception:  # noqa: BLE001
                        pass
            if at is not None:
                hover_m, cur_name = self.hover_at[at], at
                print(f"[teleop] H at {at}: hover {hover_m*1e3:.0f} mm above the grasp pose (--hover-at)")
        self._freeze_level("hover-teach lift")
        p_grasp, R_grasp = self.p.copy(), self.R.copy()
        # tags as seen from the grasp pose itself (camera still sees them inserted) → camera-guided descent
        grasp_tags = self.detect_tags()
        if getattr(grasp_tags, "unavailable", False):          # else the station would silently lose its guided descent
            self._release_level("teach aborted")
            print(f"[teleop] {kind} teach: no camera data at the grasp pose ({grasp_tags.reason}) — nothing saved")
            return
        grasp_dets = []
        if grasp_tags:
            g_id = min(grasp_tags, key=lambda k: np.linalg.norm(grasp_tags[k].T_cam_tag[:3, 3]))
            T_g = va.average_detection(self.detect_tags, g_id, n=12)
            if T_g is None:
                T_g = grasp_tags[g_id].T_cam_tag
            grasp_dets = [(k, self._tag_size_of(k), (T_g if k == g_id else v.T_cam_tag), v.reproj_err_px)
                          for k, v in sorted(grasp_tags.items(), key=lambda kv: (kv[0] != g_id, kv[0]))]
        self._wizard_begin(f"HOVER-TEACH: lifting {hover_m*1e3:.0f} mm"
                           + (f" and backing {self.hover_back_m*1e3:.0f} mm" if self.hover_back_m else "") + " to read the tag")
        up = self._insertion_axis_up()                              # the rack's own axis if you just drove in, else world up
        fwd = self.R @ (self.cfg.M @ np.array([1.0, 0.0, 0.0]))
        fwd = fwd - up * float(fwd @ up)                            # horizontal part of the tool forward axis
        fwd = fwd / np.linalg.norm(fwd) if np.linalg.norm(fwd) > 0.2 else np.zeros(3)
        p_hover = p_grasp + up * hover_m - fwd * self.hover_back_m
        if not self.s.move_line(p_hover, R_grasp, v=0.01, w=0.1):
            self._wizard_end()
            self._sync_target()
            self._release_level("teach aborted")
            print(f"[teleop] lift rejected ({self.s.last_reject}) — nothing saved")
            return
        self.s.hold(0.6)
        tags = self.detect_tags()
        if getattr(tags, "unavailable", False):
            self._wizard_end()
            self._sync_target()
            self._release_level("teach aborted")
            print(f"[teleop] {kind} teach: no camera data at the hover ({tags.reason}) — staying here, nothing saved")
            return
        if not tags:
            self._wizard_end()
            self._sync_target()
            self._release_level("teach aborted")
            print(f"[teleop] no tag visible {hover_m*1e3:.0f} mm above the grasp pose — staying here. "
                  "Try --hover-mm 60, or drive so a tag is in view and press t then a.")
            return
        tid = min(tags, key=lambda k: np.linalg.norm(tags[k].T_cam_tag[:3, 3]))
        T_avg = va.average_detection(self.detect_tags, tid, n=12)
        if T_avg is None:
            T_avg = tags[tid].T_cam_tag
        px = getattr(tags[tid], "tag_px", 0.0)
        if px and px < va.MIN_TAG_PX:
            print(f"[teleop] WARNING: tag {tid} is only {px:.0f} px in the image (dist {np.linalg.norm(T_avg[:3, 3])*1e3:.0f} mm) — "
                  f"orientation from a tag this small is noisy; use a bigger tag (≥ {va.MIN_TAG_PX} px ≈ "
                  f"{va.MIN_TAG_PX * np.linalg.norm(T_avg[:3, 3]) / self.detector.intr.fx * 1e3 if hasattr(self.detector, 'intr') else 0:.0f} mm edge at this distance) or hover closer")
        if pose_only:
            cands = [n for n in (f"pick_{tid}", f"place_{tid}") if n in stn.list_stations()]
            if not cands:
                self._wizard_end()
                self._sync_target()
                self._release_level("teach aborted")
                print(f"[teleop] H: no pick_{tid} / place_{tid} to re-teach — teach it with h (pick) or j (place)")
                return
            cur = getattr(self.last_station, "name", None)
            name = cur if cur in cands else (cands[0] if len(cands) == 1 else self._choose_station(cands))
            kind = name.split("_")[0]
        else:
            name = f"{kind}_{tid}"
        other = f"{'place' if kind == 'pick' else 'pick'}_{tid}"
        if not pose_only and other in stn.list_stations():
            print(f"[teleop] WARNING: tag {tid} is already used by {other} — pick and place should have different tags")
        if pose_only and hover_m != self.hover_m and name != cur_name:
            self._wizard_end()
            self._sync_target()
            self._release_level("teach aborted")
            print(f"[teleop] H: lifted {hover_m*1e3:.0f} mm for {cur_name}, but the tag here belongs to {name} — nothing saved")
            return
        if name in stn.list_stations():
            print(f"[teleop] {name} exists — overwriting")
        detections = [(k, self._tag_size_of(k), (T_avg if k == tid else v.T_cam_tag), v.reproj_err_px)
                      for k, v in sorted(tags.items())]
        # the size identification (stereo depth) may only have settled at the hover: rescale grasp snapshots
        grasp_dets = [(k, self._tag_size_of(k), T if abs(self._tag_size_of(k) - sz) < 1e-6 else
                       make_T(np.asarray(T, float)[:3, :3], np.asarray(T, float)[:3, 3] * (self._tag_size_of(k) / sz)), e)
                      for (k, sz, T, e) in grasp_dets]
        st = stn.make_station(name, self.s.q_cmd, self.p, self.R, self.locked,
                              (tid, self._tag_size_of(tid), T_avg, tags[tid].reproj_err_px),
                              note=f"{kind} hover-teach {hover_m*1e3:.0f} mm above the grasp pose ({self.source})",
                              detections=detections, detections_grasp=grasp_dets)
        stn.set_approach(st, p_grasp, R_grasp)
        previous_plate = (kind == "pick" and name in stn.list_stations()
                          and stn.Station.load(name).plate_reference is not None)
        if kind == "pick" and (self.plate_pick_id is not None or previous_plate):
            from plate_vision import observe
            try:
                if self.plate_pick_id is None:
                    raise ValueError("existing plate station: supply --plate-pick-id when re-teaching")
                if tid != self.plate_pick_id:
                    raise ValueError(f"primary hotel tag is {tid}, expected {self.plate_pick_id}")
                center, axis = observe(self.plate_detector, self.camera, self.s, self.T_tool_cam,
                                       st, self.plate_settings)
            except (ValueError, RuntimeError) as exc:
                self._wizard_end()
                self._sync_target()
                self._release_level("plate teach aborted")
                if not pose_only:
                    self.path_rec = None
                print(f"[plate] station not saved: {exc}")
                return
            st.plate_reference = dict(self.plate_settings, center=center.tolist(), axis=axis.tolist())
        st.rail = self._rail_here(name)
        path = st.save()
        if pose_only:
            self.last_station = st
            self._wizard_end()
            self._sync_target()
            self._release_level("station saved")
            dp = st.T_pre_grasp_np[:3, 3] * 1e3
            print(f"[teleop] {name} RE-TAUGHT (pose only: hover, tag snapshot{', grasp snapshot' if grasp_dets else ''}, approach "
                  f"{np.round(dp, 1)} mm; {'rail ' + st.rail + '; ' if st.rail else ''}drives / mid / recipes kept) → {path}")
            if kind == "pick":
                self._last_pick = name
            return
        self._finish_path_recording(st, p_grasp)
        self.last_station = st
        self._wizard_end()
        self._sync_target()
        self._release_level("station saved")
        self.path_rec = dict(**{"from": name}, t=[], q=[], rail_events=[],                # record the drive to the NEXT station
                             rail0=self.rail.pos if self.rail is not None else None)
        dp = st.T_pre_grasp_np[:3, 3] * 1e3
        key = str(tid) if tid <= 9 else f"b (tag {tid} > 9: use 0 to list, b = newest)"
        print(f"[teleop] {name} saved at the hover pose ({'rail ' + st.rail + ', ' if st.rail else ''}tags {', '.join(str(d[0]) for d in detections)}, primary {tid} at "
              f"{np.linalg.norm(T_avg[:3, 3])*1e3:.0f} mm) with approach {np.round(dp, 1)} mm (tool frame) → {path}")
        if st.plate_reference is not None:
            print("[plate]   d will check the rim at hover before the taught descent")
        elif grasp_dets:
            print(f"[teleop]   grasp-pose snapshot: tags {', '.join(str(d[0]) for d in grasp_dets)} "
                  f"({np.linalg.norm(np.asarray(grasp_dets[0][2])[:3, 3])*1e3:.0f} mm) → d will descend with the camera watching")
        else:
            print("[teleop]   no tag visible at the grasp pose → d will descend blind (taught relative move)")
        print(f"[teleop]   replay: {key} (go + align)  d (descend)  g (grip)  u (lift)   | recording your drive from {name} "
              + ("— drive to a mid point and press w (or straight to the place pose and press j)" if kind == "pick"
                 else "— drive back near the mid point and press w to join pick → place (or h for the next pick)"))
        if kind == "place" and self._last_pick is not None:
            if stn.load_path(self._last_pick, "mid") is not None and stn.load_path(self._last_pick, name) is None:
                self._compose_via_mid(name)              # mid known from the pick half: join now (w later overwrites)
            else:
                self._write_recipe(self._last_pick, name)
        if kind == "pick":
            self._last_pick = name

    def _write_recipe(self, pick, place):
        """src/data/recipes/<pick>_<place>.json: return → approach → grip → retreat → return → approach → open → retreat."""
        d = os.path.join(DATA_DIR, "recipes")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{pick}_{place}.json")
        steps = [{"return": pick}, {"approach": pick, "speed": 0.01}, {"gripper": "close", "wait": 1.0},
                 {"retreat": pick, "speed": 0.01}, {"return": place}, {"approach": place, "speed": 0.01},
                 {"gripper": "open", "wait": 1.0}, {"retreat": place, "speed": 0.01}]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(comment=f"auto: {pick} → {place} (teleop h/j); 'return' replays the recorded drive when one exists",
                           steps=steps), f, indent=2)
        print(f"[teleop] recipe written → {path}")
        print(f"[teleop]   python src/demo/run_demo.py --recipe {path} --camera --xl430 --start-at {pick} --step")

    def save_mid(self):
        """w: save the drive recorded since the last h / j as <from> → mid and stop recording.
        After a PICK: drive to a comfortable mid point, w. After a PLACE (taught at the rack):
        drive back near that mid point, w — the two halves are joined into pick → place."""
        import stations as stn  # noqa: WPS433
        rec = self.path_rec
        if rec is None or len(rec["t"]) < 2:
            print("[teleop] w: nothing recorded — press h (pick) or j (place) first, then drive, then w")
            return
        name_from = rec["from"]
        t, q = np.asarray(rec["t"]), np.asarray(rec["q"])
        path = stn.save_path(name_from, "mid", t - t[0], q, note=f"drive from {name_from} to the mid waypoint ({len(q)} samples)",
                             rail0=rec.get("rail0"), rail_events=rec.get("rail_events"))
        self.path_rec = None
        print(f"[teleop] mid waypoint: drive {name_from} → mid saved ({t[-1]-t[0]:.1f} s) → {path}")
        if name_from.startswith("pick_"):
            self._last_pick = name_from
            print("[teleop]   now drive INTO the place pose (rack) and press j; after j, drive back near this mid point and press w")
        elif name_from.startswith("place_"):
            self._compose_via_mid(name_from)

    def _compose_via_mid(self, place_name):
        """pick → mid (as driven) + reverse(place → mid) → pick → place, joined at the mid point."""
        import stations as stn  # noqa: WPS433
        pick = self._last_pick
        if pick is None:                                     # newest pick → mid drive (not the last by name)
            picks = [n for n in stn.list_stations() if n.startswith("pick_") and os.path.exists(stn.path_file(n, "mid"))]
            pick = max(picks, key=lambda n: os.path.getmtime(stn.path_file(n, "mid"))) if picks else None
            if pick is not None:
                print(f"[teleop] no pick visited in this run — joining the newest pick → mid drive ({pick}); "
                      f"go to the right pick (its tag key) or press h there first if that is wrong")
        A = stn.load_path(pick, "mid") if pick else None
        B = stn.load_path(place_name, "mid")
        if A is None:
            print(f"[teleop] cannot join: no path {pick or 'pick_?'} → mid (press w at the mid point after the pick)")
            return
        qA, tA = A["q"], A["t"]
        if B is not None:
            qB = B["q"][::-1]                                # place → mid, reversed = mid → place hover
            tB = (B["t"][-1] - B["t"])[::-1]
            how = "reverse(place→mid)"
        else:
            # no drive back recorded yet: mid → place hover as a plain joint interpolation (smoothed at
            # replay). Press w after driving back near the mid point to replace it with the taught route.
            q_hover = stn.Station.load(place_name).q_np
            gap_b = float(np.abs(qA[-1] - q_hover).max())
            qB = np.vstack([qA[-1], q_hover])
            tB = np.array([0.0, max(gap_b / 0.3, 1.0)])
            how = f"joint bridge mid→place ({math.degrees(gap_b):.0f}° — drive back near the mid and press w for a taught route)"
            print(f"[teleop] note: {place_name} → mid was not recorded; {how}")
        gap = float(np.abs(qA[-1] - qB[0]).max())
        t_bridge = max(gap / 0.3, 0.5)                       # short joint-space bridge between the two mid poses
        q_hover = stn.Station.load(place_name).q_np                 # end exactly at the place hover joints
        q = np.vstack([qA, qB, q_hover])
        t = np.concatenate([tA, tA[-1] + t_bridge + tB, [tA[-1] + t_bridge + tB[-1] + 0.5]])
        import rail_path  # noqa: WPS433
        ev = rail_path.events(A)
        railA_end = rail_path.rail_end(A)
        if B is not None:
            evB, railB0 = rail_path.reverse(B.get("rail_events") or [], len(qB), B.get("rail0"))
        else:
            evB, railB0 = [], stn.Station.load(place_name).rail
        if railA_end is not None and railB0 is not None and railA_end != railB0:
            print(f"[teleop] rail: {pick} → mid ends at {railA_end}, the place half starts at {railB0} — "
                  f"the rail moves at the mid point (during the bridge)")
            ev.append(dict(i_s=len(qA) - 1, i_d=len(qA), t_s=None, t_d=None, ok=True, cmd="",
                           **{"from": railA_end, "to": railB0}))
        ev += rail_path.shift(evB, len(qA))
        pA, pB = self.s.fk(qA[-1])[1], self.s.fk(qB[0])[1]
        path = stn.save_path(pick, place_name, t, q,
                             note=f"pick→mid + {how}; mid poses {np.linalg.norm(pA-pB)*1e3:.0f} mm / "
                                  f"{math.degrees(gap):.0f} deg apart, bridged over {t_bridge:.1f} s",
                             rail0=A.get("rail0"), rail_events=ev)
        print(f"[teleop] transit {pick} → {place_name} composed via the mid point: {t[-1]:.1f} s, mid poses "
              f"{np.linalg.norm(pA-pB)*1e3:.0f} mm / {math.degrees(gap):.0f}° apart (bridged) → {path}")
        self._write_recipe(pick, place_name)

    def _finish_path_recording(self, st_to, p_grasp):
        """Save the drive recorded since the previous h as path_<from>_to_<st_to>.
        The tail is cut where the TCP was last >= hover_m above the grasp pose
        (that final descent is replaced by the tag-aligned descend at replay) and
        the hover joints of st_to are appended, so the replay ends at the hover pose."""
        import stations as stn  # noqa: WPS433
        rec, self.path_rec = self.path_rec, None
        if rec is None or len(rec["t"]) < 2 or rec["from"] == st_to.name:
            return
        t, q = np.asarray(rec["t"]), np.asarray(rec["q"])
        heights = np.array([float((self.s.fk(qi)[1] - p_grasp) @ self.s.up) for qi in q])
        above = np.where(heights >= self.hover_m * 0.9)[0]
        k = int(above[-1]) + 1 if len(above) else len(q)
        t_cut, q_cut = t[:k], q[:k]
        # append the hover joints as the final point (short joint move from the cut point)
        t_end = t_cut[-1] + max(0.5, float(np.abs(st_to.q_np - q_cut[-1]).max()) / 0.5)
        t_out = np.concatenate([t_cut, [t_end]]) - t_cut[0]
        q_out = np.vstack([q_cut, st_to.q_np])
        path = stn.save_path(rec["from"], st_to.name, t_out, q_out,
                             note=f"spacemouse drive, {len(q)} samples, cut at {k}/{len(q)} (last >= {self.hover_m*1e3:.0f} mm above the grasp)",
                             rail0=rec.get("rail0"), rail_events=rec.get("rail_events"))
        print(f"[teleop] transit path {rec['from']} → {st_to.name} saved: {t_out[-1]:.1f} s of drive "
              f"({len(q_out)} pts, {len(q)-k} trailing samples replaced by the aligned descend) → {path}")

    def record_drive(self):
        """R (2026-12-19): record ONLY a drive between two existing stations — no station is re-taught (h / j
        would re-save the pose and, with a recording running, overwrite that drive). First R at a station:
        start recording from it. Drive with the puck (x1..x4 for the rail as usual) to the hover of the other
        station and press R again there: the drive is saved as path_<from>_to_<that station>.
        The station is the one whose hover is nearest the TCP (<= 40 mm, same rail sensor)."""
        import stations as stn  # noqa: WPS433
        rec = self.path_rec
        if rec is None:
            st = self.last_station
            if st is None:
                print("[teleop] R: go to the start station first (its tag key), then R")
                return
            d_mm = float(np.linalg.norm(self.p - st.p_np)) * 1e3
            if d_mm > 40:
                print(f"[teleop] R: the arm is {d_mm:.0f} mm from {st.name}'s hover — go there first (its tag key), then R")
                return
            self.path_rec = dict(**{"from": st.name}, t=[], q=[], rail_events=[], only_path=True,
                                 rail0=self.rail.pos if self.rail is not None else None)
            print(f"[teleop] R: recording a drive from {st.name} (no station changes). Drive to the other station's "
                  f"hover and press R there (rail: x1..x4). Stations stay as they are.")
            return
        best = None
        rail_now = self.rail.pos if self.rail is not None else None
        for n in stn.list_stations():
            if n == rec["from"]:
                continue
            try:
                st = stn.Station.load(n)
            except (OSError, ValueError, KeyError):
                continue
            if st.rail and rail_now and st.rail != rail_now:
                continue
            d = float(np.linalg.norm(self.p - st.p_np))
            if best is None or d < best[0]:
                best = (d, st)
        if best is None or best[0] > 0.04:
            print(f"[teleop] R: no station hover within 40 mm here"
                  + (f" (nearest {best[1].name}, {best[0]*1e3:.0f} mm)" if best else "")
                  + " — drive closer and press R again (still recording)")
            return
        d, st = best
        if st.T_pre_grasp is not None:
            p_grasp = st.p_np + st.R_np @ np.asarray(st.T_pre_grasp_np, float)[:3, 3]
        else:
            p_grasp = st.p_np - self.hover_m * np.asarray(self.s.up, float)
        old = stn.path_file(rec["from"], st.name)
        if os.path.exists(old):
            os.replace(old, old + ".bak")
            print(f"[teleop] R: the earlier drive {rec['from']} → {st.name} kept as {os.path.basename(old)}.bak")
        self._finish_path_recording(st, p_grasp)
        self.path_rec = None
        self.last_station = st
        print(f"[teleop] R: drive {rec['from']} → {st.name} saved ({d*1e3:.0f} mm from its hover); stations unchanged. "
              f"Press {st.name.split('_')[-1]} to align there.")

    GUESS_TOL_RAD = 0.25                          # arm this close (joint norm) to a recorded drive = it is on it

    def _guess_last_station(self, st_to):
        """No station visited yet in this run (teleop restarted with the arm at pick_30, say): take the station
        whose recorded drive to st_to passes closest to the arm, if the arm is on it. None = go straight."""
        import stations as stn  # noqa: WPS433
        q = np.asarray(self.s.q_meas, float)
        best = None
        for n in stn.list_stations():
            if n == st_to.name:
                continue
            try:
                rec, _ = stn.load_path_any(n, st_to.name)
            except (OSError, ValueError, KeyError):
                continue
            if rec is None or len(rec["q"]) < 2:
                continue
            d = float(np.min(np.linalg.norm(np.asarray(rec["q"], float) - q, axis=1)))
            if best is None or d < best[0]:
                best = (d, n)
        if best is None:
            return None
        if best[0] > self.GUESS_TOL_RAD:
            print(f"[teleop] no station visited since the start, and the arm is {np.degrees(best[0]):.0f}° (joint norm) "
                  f"from the nearest recorded drive to {st_to.name} ({best[1]}) — going straight to it")
            return None
        print(f"[teleop] no station visited since the start: the arm is on the recorded drive {best[1]} → {st_to.name} "
              f"({np.degrees(best[0]):.1f}° away) — following it")
        try:
            return stn.Station.load(best[1])
        except (OSError, ValueError):
            return None

    def _transit_leveler(self):
        """IMU leveling for an automatic drive between stations (user 2026-12-08: IMU while moving, camera
        at the station). Integrates only when the IMU is quasi-static (LevelController gates), so it trims
        during slow parts / rail waits and keeps that tilt while fast. None = no IMU reference."""
        if (self.level_ctrl is None or self.imu is None or self.level is None
                or getattr(self.level, "u_ref_imu", None) is None or not self.transit_level):
            return None
        ctrl = self.level_ctrl
        ctrl.reset()
        last = {}

        def rot_corr(R, p, dt):
            v = float(np.linalg.norm(p - last["p"])) / dt if "p" in last else 0.0
            w = float(np.linalg.norm(log_rot(R @ last["R"].T))) / dt if "R" in last else 0.0
            last["p"], last["R"] = p, R
            if rot_corr.hold:                      # rack zone: keep the tilt found so far, do not trim here
                return ctrl.R_corr @ R
            return ctrl.update(self.imu.latest(), R, v, w, dt)
        rot_corr.hold = False                      # set by path_smooth for the slow rack zones (2026-12-18)
        return rot_corr

    def _near_station(self, st, mm=60.0):
        """Is the arm still at st (TCP within mm of its hover, or of its grasp pose, and on st's rail)?"""
        rail_now = self.rail.pos if self.rail is not None else None
        if rail_now and getattr(st, "rail", None) and rail_now != st.rail:
            return False
        p = np.asarray(self.s.fk(self.s.q_meas)[1], float)
        d = float(np.linalg.norm(p - st.p_np))
        if st.T_pre_grasp is not None:
            pg = st.p_np + st.R_np @ np.asarray(st.T_pre_grasp_np, float)[:3, 3]     # = (hover @ T_pre_grasp).p
            d = min(d, float(np.linalg.norm(p - pg)))
        return d <= mm * 1e-3

    def _entry_from_clear(self, rec, st_to, clear_m, rail_path):
        """Entry with a minimum height: cut the drive at its last sample (after the last rail move) that is
        >= clear_m above the grasp pose, its end shifted by the station's drift only. → (rec_cut, drop_to)
        with drop_to = (q_goal, p_hover, R_hover, h, p_over), p_over = clear_m above the grasp, right above
        the hover; None when the drive never gets that high there (normal entry then)."""
        up = np.asarray(self.s.up, float) / np.linalg.norm(self.s.up)
        R_h, p_h = self.s.fk(st_to.q_np)
        p_g = p_h + R_h @ np.asarray(st_to.T_pre_grasp_np, float)[:3, 3]
        h_app = float((p_h - p_g) @ up)                       # hover above the grasp pose
        h = clear_m - h_app
        if h <= 0.002:
            return None
        q = np.asarray(rec["q"], float)
        p = np.array([self.s.fk(x)[1] for x in q])
        h_rec = (p - p[-1]) @ up + h_app                      # above the grasp pose, as recorded
        ev_end = max((e["i_d"] for e in rail_path.events(rec)), default=-1)
        ks = [i for i in range(max(ev_end + 1, 1), len(q)) if h_rec[i] >= clear_m - 1e-4]
        if not ks:
            print(f"[teleop]   entry: the drive is never {clear_m*1e3:.0f} mm above {st_to.name}'s floor after the rail "
                  "— normal entry")
            return None
        k = ks[-1]
        drift = p_h - p[-1]                                   # station now vs where the drive ended
        R_k, p_k = self.s.fk(q[k])
        q_goal = self.s.ik_near(q[k], p_k + drift, R_k)
        if q_goal is None:
            q_goal = q[k]
        p_over = p_h + h * up
        side = float(np.linalg.norm((p_k + drift - p_over) - ((p_k + drift - p_over) @ up) * up))
        print(f"[teleop]   entry: leave the drive {h_rec[k]*1e3:.0f} mm above {st_to.name}'s floor, across "
              f"{side*1e3:.0f} mm at that height, then straight down from {clear_m*1e3:.0f} mm")
        rec = dict(rec, t=np.asarray(rec["t"])[:k + 1], q=q[:k + 1])
        return rec, (q_goal, p_h, R_h, h, p_over)

    def replay_transit(self, st_to):
        """Follow the recorded drive from the last station to st_to (sped up), then align."""
        import stations as stn  # noqa: WPS433
        import visual_align as va  # noqa: WPS433
        name_from = self.last_station.name if self.last_station is not None else None
        rec, reverse = stn.load_path_any(name_from, st_to.name) if name_from else (None, False)
        if rec is None and name_from and not self._near_station(self.last_station):
            # 2026-12-20: driven away with the puck / rail after the last station (e.g. place_2, then rail to SW1):
            # its drives say nothing about where the arm is now — go straight as before, no join
            print(f"[teleop] the arm is no longer at {name_from} — no drive to join, going straight to {st_to.name}")
            return None
        if rec is None and name_from:
            # e.g. 96-well place → 24-well pick: no drive between them — join their drives to the mid point
            # (2026-12-18: without one the arm went straight and hit things)
            rec, why = stn.compose_via_mid(name_from, st_to.name, fk=self.s.fk)
            if rec is None:
                print(f"[teleop] no recorded drive {name_from} ↔ {st_to.name}, and joining via the mid points "
                      f"is not possible: {why} — NOT going (drive there with the puck, or record that drive)")
                return False
            print(f"[teleop] no recorded drive {name_from} ↔ {st_to.name}: {why}")
        if rec is None:
            return None
        if reverse:
            print(f"[teleop] no recorded drive {name_from} → {st_to.name}: playing {st_to.name} → {name_from} backwards")
        rec, skipped = stn.trim_path_to_start(rec, self.s.q_meas, rail_now=self.rail.pos if self.rail is not None else None,
                                               fk=self.s.fk)
        if skipped > 0:
            print(f"[teleop] starting the route at the point nearest the arm ({skipped:.1f} s of it lies behind us)")
        if len(rec["q"]) < 2:
            return None
        import rail_path  # noqa: WPS433
        why = rail_path.check(rec, self.rail)
        if why:
            print(f"[teleop] {name_from} → {st_to.name}: {why} — not moving")
            return False
        n_ev = len(rail_path.events(rec))
        eff = self.replay_speed
        drop_to = None                            # the end: straight vertical line down onto the hover
        clear = self.entry_clear.get(st_to.name)
        if self.replay_smooth and self.replay_fit and clear and st_to.T_pre_grasp is not None:
            # 2026-12-20 disk pick: the drive (R) ended 41 mm to the side, 12 mm above the floor, and slid in
            # sideways — leave the drive where it is last >= clear above the grasp pose, cross over at that
            # height to the point right above the hover, then straight down
            got = self._entry_from_clear(rec, st_to, clear, rail_path)
            if got is not None:
                rec, drop_to = got
        elif self.replay_smooth and self.replay_fit and self.vertical_entry:
            import path_smooth as psm  # noqa: WPS433
            vt = psm.vertical_tail(rec["q"], self.s.fk, self.s.up)
            ev_end = max((e["i_d"] for e in rail_path.events(rec)), default=-1)
            if vt is not None and vt[0] > ev_end and vt[0] >= 1:
                k, h = vt
                R_h, p_h = self.s.fk(st_to.q_np)
                q_top = self.s.ik_near(rec["q"][k], p_h + h * np.asarray(self.s.up, float), R_h)
                if q_top is not None:
                    rec = dict(rec, t=np.asarray(rec["t"])[:k + 1], q=np.asarray(rec["q"])[:k + 1])
                    drop_to = (q_top, p_h, R_h, h, None)
                    print(f"[teleop]   entry: the drive ends {h*1e3:.0f} mm right above {st_to.name}, then straight down")
        lev = self._transit_leveler()             # IMU ON while driving between stations, OFF at the station
        if lev is None and not self.transit_level:
            print("[teleop]   IMU leveling during the drive: OFF (--no-transit-level) — joints as recorded")

        t_last = float(rec["t"][-1])
        seg = {"first": True}

        def follow_smooth(t, q, fill=False):
            nonlocal eff
            if self.replay_smooth:
                import path_smooth as psm  # noqa: WPS433
                # the drive starts / ends inside a rack: its first / last replay_slow_m as driven, slowly
                first, last = seg["first"], abs(float(t[-1]) - t_last) < 1e-9
                seg["first"] = False
                ok = psm.follow_with_slow_ends(
                    self.s, t, q, dict(tol_m=self.replay_tol_m, qdot_max=self.replay_qdot, qddot_max=self.replay_qddot,
                                       ease_s=self.replay_ease_s),
                    zone_m=self.replay_slow_m, v_slow=self.replay_slow_v, slow_start=first, slow_end=last,
                    rot_corr=lev, log=print, tag="[teleop]", fill=fill,
                    q_start=self.s.q_cmd.copy() if (first and self.replay_fit) else None,
                    q_goal=(drop_to[0] if drop_to is not None else st_to.q_np) if (last and self.replay_fit) else None)
            else:
                ok, eff = self.s.follow_joint_path(q, t, speedup=self.replay_speed, log=print, rot_corr=lev)
            return ok

        def follow_raw(t, q):                      # while the rail runs
            if self.replay_smooth and self.rail_arm_fast:
                # 2026-12-22 (user): the arm too at the replay caps (eased), done early and waits for the rail;
                # --rail-arm-paced stretches it to the taught time instead (user: that felt slow again)
                return follow_smooth(t, q, fill=self.rail_arm_paced)
            import path_smooth as psm  # noqa: WPS433
            return psm.follow_raw(self.s, t, q, rot_corr=lev, log=print, tag="[teleop]")   # taught pace

        self._wizard_begin(f"REPLAY {name_from} → {st_to.name}: {'smoothed' if self.replay_smooth else f'x{self.replay_speed:.0f}'} drive, "
                           f"recorded {rec['t'][-1]:.1f} s" + (f", {n_ev} rail move(s) at the taught points" if n_ev else ""))
        ok, msg = rail_path.replay(rec, self.rail, follow_smooth, follow_raw, self.s.hold, log=print)
        if ok and drop_to is not None:
            import visual_align as va  # noqa: WPS433
            q_top, p_h, R_h, h, p_over = drop_to
            self.s.hold(0.2)
            ok = True
            if p_over is not None:                 # across at the clear height to right above the hover
                ok = self.s.move_line(p_over, R_h, v=self.replay_slow_v, w=0.1 * self._slow_k(), **va._acc_kw(self._slow_k() ** 2))
            ok = ok and self.s.move_line(p_h, R_h, v=self.replay_slow_v, w=0.1 * self._slow_k(), **va._acc_kw(self._slow_k() ** 2))
            msg = "" if ok else f"straight entry down onto {st_to.name} rejected"
        if lev is not None:
            corr = math.degrees(float(np.linalg.norm(log_rot(self.level_ctrl.R_corr))))
            self.level_ctrl.reset()                # the tilt is in the streamed joints now; IMU off from here (camera)
            print(f"[teleop]   IMU leveling during the drive: {corr:.2f}° at the end — now OFF, the tag takes over")
        self.s.hold(0.4)
        if not ok:
            self._wizard_end()
            self._sync_target()
            print(f"[teleop] replay stopped: {msg}" + (f" ({self.s.last_reject})" if self.s.last_reject else ""))
            return False
        if not self._rail_to(st_to, "after the drive"):
            self._wizard_end()
            self._sync_target()
            return False
        self.last_station = st_to
        res = va.align(self.s, self.detect_tags, st_to, self.T_tool_cam, log=print) if self.camera is not None else None   # same align + tolerances as b / digit return; iterations shown
        self.s.hold(0.3)
        tags = self.detect_tags() if self.camera is not None else {}
        sc = va.station_correction(st_to, tags, self.T_tool_cam) if tags else None
        self._wizard_end()
        self._sync_target()
        tail = (f"{np.linalg.norm(sc[1])*1e3:.2f} mm / {math.degrees(np.linalg.norm(sc[2])):.2f}°" if sc else "tag not seen")
        print(f"[teleop] {st_to.name}: drive replayed{' (smoothed)' if self.replay_smooth else f' x{eff:.1f}'} → align "
              f"{res.iters if res else 0} it → {tail}  {'OK' if (res and res.ok) else ('FAIL: ' + res.reason if res else 'no camera')}")
        return True

    def descend(self):
        """d: go from the aligned hover pose down to the stored grasp pose of the last station.
        → True when the grasp pose was reached (the cycle runner checks it)."""
        import visual_align as va  # noqa: WPS433
        st = self.last_station
        if st is None or st.T_pre_grasp is None:
            print("[teleop] no approach stored for the last station (teach with h, or t then a)")
            return False
        if (self.camera is not None and (st.plate_reference is not None or st.anchors_grasp)
                and not self._vision_ok(f"d (camera-checked descent into {st.name})")):
            return False                            # never fall back to a blind descent when the view is missing
        self._wizard_begin(f"DESCEND to the grasp pose of {st.name}" + (" (camera-guided)" if st.anchors_grasp and self.camera is not None else ""))
        if self.imu_mode == "checkpoint":
            self._fold_trim()                       # no leveling here: the hover was camera-aligned last
        self._freeze_level("entering the jig")
        if st.plate_reference is not None:
            from plate_vision import approach
            ok = approach(self.plate_detector, self.camera, self.s, self.T_tool_cam, st, speed=0.01)
            self._wizard_end()
            self._sync_target()
            print("[plate] at grasp pose" if ok else "[plate] grasp pose not reached")
            return bool(ok)
        if st.anchors_grasp and self.camera is not None:
            r = va.servo_descend(self.s, self.detect_tags, st, self.T_tool_cam, v=self.du_v, w=self._du_w(), log=lambda *m: None)
            self.s.hold(0.4)
            self._wizard_end()
            self._sync_target()
            print(f"[teleop] {st.name} grasp pose: {r['steps']} guided steps (translation only), blind {r['blind_mm']:.0f} mm, "
                  f"final {r['final_mm']:.2f} mm / {r['final_deg']:.2f}° vs the taught view, attitude turned "
                  f"{r.get('turned_deg', 0):.2f}°  {'OK' if r['ok'] else 'FAIL: ' + r['reason']}")
            # the final alignment may stop just above its tolerance (0.6 mm / 0.7 deg "did not converge"): that
            # grasp pose is still good — the cycle only stops on a real miss
            why = str(r.get("reason", ""))
            near = (math.isfinite(r["final_mm"]) and r["final_mm"] < 1.5 and r["final_deg"] < 1.5
                    and not any(w in why for w in ("rejected", "E-STOP", "unavailable", "not seen", "lost")))
            return bool(r["ok"] or near)
        ok = va.apply_relative(self.s, st.T_pre_grasp_np, v=self.du_v, w=self._du_w())
        self.s.hold(0.4)
        self._wizard_end()
        self._sync_target()
        print(f"[teleop] at the grasp pose of {st.name} (blind descent)" if ok else f"[teleop] descend rejected: {self.s.last_reject}")
        return bool(ok)

    def _slow_k(self):
        """--replay-slow-speed vs the 15 mm/s the rack-zone accelerations were tuned at (>= 1)."""
        return max(1.0, self.replay_slow_v / 0.015)

    def _du_w(self):
        """d / u turn-rate cap [rad/s]: 0.1 at 10 mm/s, scaled with --du-speed."""
        return 0.1 * self.du_v / 0.01

    def lift(self, align=True):
        """u: back up from the grasp pose to the hover pose (inverse of the approach).
        align=False (the cycle, 2026-12-20): no tag re-align at the hover — the next drive leaves from there anyway
        and its start fit takes up the small offset."""
        import visual_align as va  # noqa: WPS433
        from nero_stream import inv_T  # noqa: WPS433
        st = self.last_station
        if st is None or st.T_pre_grasp is None:
            print("[teleop] no approach stored for the last station")
            return False
        up_m = self.lift_up.get(st.name)
        if up_m:
            # e.g. TIPBOX place (2026-12-18: the top touched on the way out): straight up only, no tag align
            self._wizard_begin(f"LIFT {st.name}: straight up {up_m*1e3:.0f} mm")
            self._freeze_level("leaving the jig")
            ok = self.s.move_line(self.s.p + up_m * np.asarray(self.s.up, float), self.s.R.copy(), v=self.du_v,
                                  w=self._du_w(), **va._acc_kw(va.du_acc_scale(self.du_v)))
            self.s.hold(0.3)
            self._wizard_end()
            self._sync_target()
            print(f"[teleop] {st.name}: lifted straight up {up_m*1e3:.0f} mm" if ok
                  else f"[teleop] lift rejected: {self.s.last_reject}")
            return bool(ok)
        align = align and st.anchor is not None and self.camera is not None
        self._wizard_begin(f"LIFT back to the hover pose of {st.name}" + (" (then tag-aligned)" if align else ""))
        self._freeze_level("leaving the jig")
        ok = va.apply_relative(self.s, inv_T(st.T_pre_grasp_np), v=self.du_v, w=self._du_w())
        self.s.hold(0.3)
        res = None
        if ok and align:
            # back at the hover: the tag (not the IMU) puts it exactly on the taught hover view
            res = va.align(self.s, self.detect_tags, st, self.T_tool_cam, log=print)
            self.s.hold(0.2)
        self._wizard_end()
        self._sync_target()
        # IMU stays OFF at the station; it comes back when you drive away (> hold_release_m) or on the next drive
        if not ok:
            print(f"[teleop] lift rejected: {self.s.last_reject}")
        else:
            print(f"[teleop] back at the hover pose of {st.name}"
                  + (f" → tag align {res.iters} it {'OK' if res.ok else 'FAIL: ' + res.reason}" if res is not None else ""))
        return bool(ok)

    # ---- pick & place cycle (2026-12-18) ---------------------------------------------
    def parse_cycle(self, spec):
        """'pick_30>place_2, pick_25>place_1' (or tag ids '30>2, 25>1': first = pick_N, second = place_N)
        → [(pick, place), ...] of existing stations, or raises ValueError with the reason."""
        import stations as stn  # noqa: WPS433
        have = set(stn.list_stations())
        pairs = []
        for item in str(spec or "").replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            if ">" not in item:
                raise ValueError(f"{item!r}: write pick>place, e.g. pick_30>place_2")
            a, b = (x.strip() for x in item.split(">", 1))
            a = f"pick_{a}" if a.isdigit() else a
            b = f"place_{b}" if b.isdigit() else b
            for n in (a, b):
                if n not in have:
                    raise ValueError(f"no station {n} (saved: {', '.join(sorted(have)) or 'none'})")
            pairs.append((a, b))
        if not pairs:
            raise ValueError("empty cycle — e.g. pick_30>place_2, pick_25>place_1")
        return pairs

    def _gripper_wait(self, timeout=12.0):
        """Keep streaming until the gripper worker has nothing queued and is idle."""
        g = self.gripper
        t_end = time.monotonic() + timeout
        self.s.hold(0.3)                                   # let the worker pick the command up
        while time.monotonic() < t_end:
            if not getattr(g, "busy", False) and (not hasattr(g, "_q") or g._q.empty()):
                return True
            self.s.hold(0.1)
        return False

    def _cycle_aligned(self, st, mm=2.5, deg=1.5):
        """At st's hover and on its tag (the cycle does not go down on a failed alignment). → (ok, text)."""
        import visual_align as va  # noqa: WPS433
        if self.last_station is None or self.last_station.name != st:
            return False, (f"the move to {st} did not happen (still at {getattr(self.last_station, 'name', None)}) — "
                           f"the reason is in the line above")
        if self.camera is None:
            return True, "no camera"
        sc = va.station_correction(self.last_station, self.detect_tags(), self.T_tool_cam)
        if sc is None:
            return False, "its tag is not in view"
        e_mm, e_deg = float(np.linalg.norm(sc[1])) * 1e3, math.degrees(float(np.linalg.norm(sc[2])))
        return (e_mm < mm and e_deg < deg), f"{e_mm:.2f} mm / {e_deg:.2f}° from the taught view"

    def _cycle_station(self, name, pick, tag):
        """go → check the alignment → d → grip / release → u. → (ok, why)."""
        what = "pick" if pick else "place"
        if self.s.estop.is_set():
            return False, "E-STOP"
        inner = pick and name in self.inner_grip
        g_fail0 = getattr(self.gripper, "n_fail", 0)
        if self.gripper is not None and pick:
            # set the jaws while the arm drives there (2026-12-20, user: not above the pick)
            if inner:
                # disk lid: jaws together, in, then spread inside the lid; the gap before is restored afterwards
                if self._gap_restore is None:
                    self._gap_restore = getattr(self.gripper, "gap_mm", None)
                print(f"[cycle] {tag} {name}: closing the jaws fully on the way, starting in "
                      f"{self.inner_close_delay_s:.0f} s (inner grip)")
                self.gripper.close_full(self.inner_close_delay_s)
            elif self._gap_restore is not None:
                print(f"[cycle] {tag} {name}: jaws back to {self._gap_restore:.1f} mm on the way (after the inner grip)")
                self.gripper.set_gap(self._gap_restore)
                self._gap_restore = None
        print(f"[cycle] {tag} {what} {name}: go")
        self.go_back_to_station(name)
        if self.s.estop.is_set():
            return False, "E-STOP"
        if self.gripper is not None and pick:
            if not self._gripper_wait():
                return False, "the gripper did not finish on the way"
            if getattr(self.gripper, "n_fail", 0) != g_fail0:
                return False, f"the gripper command on the way to {name} failed (see [gripper]) — not going down"
        ok, txt = self._cycle_aligned(name)
        print(f"[cycle] {tag} at {name}: {txt}")
        if not ok:
            return False, f"not aligned at {name}: {txt}"
        print(f"[cycle] {tag} {name}: d")
        if not self.descend() or self.s.estop.is_set():
            return False, f"descend into {name} failed"
        if self.gripper is not None:
            # release = jaws only cycle_release_mm wider than the grip (2026-12-18, user: the full open did not
            # work well; nothing else) — the next pick grips from there
            inner_place = not pick and name == self._inner_place
            print(f"[cycle] {tag} {name}: " + (f"grip inside (open +{self.cycle_inner_mm:.0f} mm)" if inner else
                                               "grip" if pick else
                                               f"release (close {self.cycle_inner_mm:.0f} mm, inner grip)" if inner_place else
                                               f"release (+{self.cycle_release_mm:.0f} mm)"))
            n_fail = getattr(self.gripper, "n_fail", 0)
            if inner:
                self.gripper.open_by(self.cycle_inner_mm, pct=self.cycle_grip_pct)
                self._inner_place = self._pair_place.get(name)
            elif pick:
                self.gripper.grip_by(self.cycle_grip_mm, pct=self.cycle_grip_pct)   # at most 10 mm; runs without parts too
            elif inner_place:
                self.gripper.grip_by(self.cycle_inner_mm, pct=self.cycle_grip_pct)
                self._inner_place = None
            else:
                self.gripper.jog(self.cycle_release_mm)
            if not self._gripper_wait():
                return False, "the gripper did not finish"
            if getattr(self.gripper, "n_fail", 0) != n_fail:
                return False, f"the gripper command failed at {name} (see [gripper]) — not lifting"
            if pick and not getattr(self.gripper, "grasped", True):
                print(f"[cycle] {tag} {name}: nothing held — going on (empty runs allowed)")
        print(f"[cycle] {tag} {name}: u")
        if not self.lift(align=False) or self.s.estop.is_set():
            return False, f"lift out of {name} failed"
        return True, ""

    def run_cycle(self, pairs=None, repeat=None):
        """C / panel ▶: pick → place for each pair in turn (go, align, d, grip, u, go, align, d, release, u),
        repeat times. Stops at the first failure (alignment off, descend / lift rejected, nothing gripped,
        E-stop) where it is; the panel's cycle-stop ends it after the current pair (part placed)."""
        pairs = pairs if pairs is not None else self.cycle_pairs
        repeat = max(1, int(repeat if repeat is not None else self.cycle_repeat))
        if not pairs:
            print("[cycle] no cycle set — --cycle 'pick_30>place_2, pick_25>place_1' or the panel's cycle field")
            return False
        if self.gripper is None:
            print("[cycle] no gripper (--xl430) — not starting")
            return False
        if self.s.estop.is_set():
            print("[cycle] E-STOP is latched — release first")
            return False
        if self.path_rec is not None:
            print(f"[cycle] a drive from {self.path_rec.get('from')} is being recorded — finish it (w / j) first")
            return False
        self._cycle_stop = False
        self._pair_place = dict(pairs)
        self._inner_place = None
        self._gap_restore = None
        total = len(pairs) * repeat
        print(f"[cycle] START: {' , '.join(f'{a} → {b}' for a, b in pairs)}" + (f"  x{repeat}" if repeat > 1 else ""))
        t0 = time.monotonic()
        n = 0
        for _ in range(repeat):
            for pick, place in pairs:
                n += 1
                tag = f"{n}/{total}"
                for name, is_pick in ((pick, True), (place, False)):
                    self._cycle_tag = f"{tag} {'pick' if is_pick else 'place'} {name}"
                    try:
                        ok, why = self._cycle_station(name, is_pick, tag)
                    finally:
                        self._cycle_tag = None
                    if not ok:
                        print(f"[cycle] STOPPED at {tag} ({name}): {why} — the arm stays here")
                        return False
                print(f"[cycle] {tag} done: {pick} → {place}  ({time.monotonic() - t0:.0f} s so far)")
                if self._cycle_stop and n < total:
                    print(f"[cycle] stopped after {tag} (cycle stop)")
                    return False
        print(f"[cycle] DONE: {total} pick & place in {time.monotonic() - t0:.0f} s")
        return True

    def set_approach(self):
        import stations as stn  # noqa: WPS433
        if self.last_station is None:
            print("[teleop] save a station first (t), then drive to the grasp pose and press a")
            return
        stn.set_approach(self.last_station, self.p, self.R)
        path = self.last_station.save()
        dp = self.last_station.T_pre_grasp_np[:3, 3] * 1e3
        print(f"[teleop] approach for {self.last_station.name}: {np.round(dp, 1)} mm (tool frame) → {path}")

    def toggle_record(self, kind):
        attr = "episode" if kind == "episode" else "path"
        rec = getattr(self, attr)
        if rec is None:
            meta = dict(kind=kind, source=self.source, rate_hz=self.s.cfg.rate_hz,
                        tcp_xyz=list(self.s.cfg.tcp_xyz), tcp_rpy=list(self.s.cfg.tcp_rpy),
                        up=self.s.up.tolist(), frame=self.cfg.frame, imu=self.imu is not None,
                        action="absolute TCP pose p,R (+R_sent incl. IMU correction) and q_cmd")
            setattr(self, attr, Recorder(EPISODES_DIR if kind == "episode" else PATHS_DIR,
                                         "ep" if kind == "episode" else "path", meta))
            print(f"[teleop] {kind} recording started")
        else:
            print(f"[teleop] {kind} saved: {rec.save()}")
            setattr(self, attr, None)

    # ---- calibration wizards (results → nero_setup.json) ------------------------
    def _fold_trim(self):
        """Checkpoint mode: move the IMU trim from the controller into the target (no jump) and clear it.
        Wizards (align / descend / lift / replay) then work on a consistent target; joint-space moves
        never see a stale trim, and attitude hold (level_frozen) keeps the fold through d / g / u."""
        if self.level_ctrl is None or self.imu_mode != "checkpoint":
            return
        rv = log_rot(self.level_ctrl.R_corr)
        if float(np.linalg.norm(rv)) > 1e-9:
            self.s.R = orthonormalize(self.level_ctrl.R_corr @ self.s.R)
        self.level_ctrl.reset()

    def _wizard_begin(self, what):
        self._busy_what = what
        print(f"[teleop] {what}: the arm moves by itself — keep clear, puck is ignored")
        self.v[:] = 0.0
        self._fold_trim()

    def _wizard_end(self):
        self._busy_what = None
        self.v[:] = 0.0
        self.s.hold(0.2)

    def mouse_map(self, attempts=1):
        """Arm moves +1.5 cm along each TCP axis and back; you push the puck the
        way it went. Up to `attempts` tries (a wrong push gives det = -1 or a
        reused puck axis). Returns True when a map was saved."""
        for k in range(1, attempts + 1):
            self._wizard_begin("MOUSE MAP wizard" + (f" (try {k}/{attempts})" if attempts > 1 else ""))
            print("[teleop]   3 axes: watch which way the TOOL moves, then push the puck that way "
                  "and hold ~0.5 s. Translation only — twists follow the same map.")
            M, ok, msg = cw.mouse_map_wizard(self.s, self.mouse)
            self._wizard_end()
            if ok:
                break
            print(f"[teleop] mouse map NOT saved: {msg}")
            if k < attempts:
                print("[teleop] retrying in 2 s … (Ctrl-C / q to give up)")
                self.s.hold(2.0)
        else:
            return False
        self.cfg.M = M
        self.a_up_tool = M @ np.array([0.0, 0.0, 1.0])
        if self.level is not None:
            self.level.a_up_tool = self.a_up_tool.copy()
        if self.setup:
            self.setup.set("M_tool_from_mouse", M, "mouse_map_wizard")
            print(f"[teleop] mouse map saved → {self.setup.path}")
        print(f"[teleop] M_tool_from_mouse =\n{M.astype(int)}")
        return True

    def camera_fit(self):
        if self.camera is None:
            print("[teleop] no camera (--camera)")
            return
        if not self._vision_ok("c (camera fit)"):
            return
        self._wizard_begin("CAMERA extrinsic wizard")
        T, ok, info = cw.camera_fit_wizard(self.s, self.detect_tags)
        self._wizard_end()
        if T is None:
            print(f"[teleop] camera fit failed: {info.get('msg')}")
            return
        print(f"[teleop] T_tool_cam:\n{np.round(T, 3)}")
        if not ok:
            print("[teleop] residuals are large — check that the tag stayed in view and the arm settled; NOT saved")
            return
        self.T_tool_cam = T
        if self.setup:
            if setup_was := self.setup.was_set("T_tool_cam"):
                self.setup.set("T_tool_cam_prev", self.setup.d["T_tool_cam"], "previous camera extrinsic (for tools/migrate_stations.py)")
            self.setup.set("T_tool_cam", T, f"camera_fit_wizard tag {info['tag_id']}")
            if setup_was:
                print("[teleop] camera mounting changed? stations taught with the OLD extrinsic need "
                      "`python tools/migrate_stations.py` (or re-teach them with t)")
            print(f"[teleop] camera extrinsic saved → {self.setup.path}")

    def imu_fit_mount(self):
        if self.imu is None or self.level is None:
            print("[teleop] no IMU (--imu)")
            return
        self._wizard_begin("IMU MOUNT wizard")
        print("[teleop]   the arm tilts ±8° about two tool axes (4 poses, ~15 s); the same data also "
              "tells which base axis is 'up'")
        rms, info = cw.imu_mount_fit(self.s, self.imu, self.level, angle_deg=8.0, estimate_world_up=True)
        self._wizard_end()
        if info is not None and info.get("up_changed"):
            new_up = np.asarray(info["up"], float)
            if self.auto_up:
                print(f"[teleop] world up is base {info['best']} (setup had {info['current']}) → "
                      f"using up = {new_up.astype(int).tolist()}")
                self.s.up = new_up
                if self.setup:
                    self.setup.set("up", new_up, f"imu_mount_fit auto-up (rms {info['rms']:.2f} deg)")
                # refit the mount with the corrected up, then resync (may switch to FREE if far off level)
                rms = self.level.fit_mount([(R, u, new_up) for R, u in cw._last_pairs]) if cw._last_pairs else rms
                self._sync_target()
            else:
                print(f"[teleop] WARNING: the IMU says world up is base {info['best']}, but up was set "
                      f"explicitly to {info['current']} — keeping yours (drop --up / edit the setup to accept)")
        elif info is not None and not info["clear"]:
            print("[teleop] world-up check ambiguous — keeping the current up; redo k with the tool roughly level")
        if self.level.u_ref_imu is not None:
            self._adopt_imu_level_axis()
            self._sync_target()
        if self.level_ctrl:
            self.level_ctrl.reset()
        self._save_imu()
        if self.level.u_ref_imu is None:
            print("[teleop] now rest the tool / gripped plate on a flat surface and press i")
        else:
            print("[teleop] mount fitted — press l to LOCK and watch 'imu tilt' in the HUD")

    def imu_set_level(self):
        if self.imu is None or self.level is None:
            print("[teleop] no IMU (--imu)")
            return
        print("[teleop] IMU LEVEL: taking the current attitude as level (tool must rest flat!)")
        self._measure_world_up()
        # LOCK level axis := the tool axis that points along world up RIGHT NOW (tool resting flat),
        # from the arm's FK. Independent of the IMU mount; absorbs a base tilt. The IMU only trims it.
        R_meas, _ = self.s.fk(self.s.q_meas)
        a_fk = R_meas.T @ np.asarray(self.s.up, float)
        a_fk /= np.linalg.norm(a_fk)
        d_nom = math.degrees(math.acos(max(-1.0, min(1.0, float(a_fk @ self.a_up_nominal)))))
        cw.imu_level_reference(self.s, self.imu, self.level)
        self.a_up_tool = a_fk
        self.level.a_up_tool = a_fk.copy()
        print(f"[teleop] LOCK level axis := FK at the flat pose {np.round(a_fk, 3)} ({d_nom:.1f}° from the puck-up axis)")
        self._report_imu_axis()
        if self.level_ctrl is None and self.imu is not None and self.imu_loop:
            self.level_ctrl = wt901c.LevelController(self.level, self.cfg.imu_gain, self.cfg.imu_max_deg,
                                                     rate_max_dps=self.cfg.imu_rate_dps, v_gate=self.cfg.imu_v_gate,
                                                     w_gate=self.cfg.imu_w_gate, deadband_deg=self.cfg.imu_deadband_deg)
        if self.level_ctrl:
            self.level_ctrl.reset()
        self._save_imu()
        self._sync_target()
        if self.level.R_tool_imu is None or np.allclose(self.level.R_tool_imu, np.eye(3)):
            print("[teleop] level reference saved — now press k (mount fit) so the IMU tilt maps onto tool axes")
        else:
            print("[teleop] level reference saved — press l to LOCK; HUD 'imu tilt' should go → 0")

    def _insertion_axis_up(self, min_travel_m=0.008, max_dev_deg=15.0):
        """Direction to lift out of the rack: the reverse of the last ~2 cm you drove in
        (the rack walls constrain that motion, so it is the rack's true axis), accepted
        when it lies within max_dev_deg of world up; otherwise world up. Fixes the
        sideways creep of u / d when the base is mounted a degree or two off."""
        up = np.asarray(self.s.up, float)
        pts = np.asarray(self._recent_p[-600:], float)              # last 6 s
        if len(pts) < 20:
            return up
        p_end = pts[-1]
        d = np.linalg.norm(pts - p_end, axis=1)
        far = np.where(d >= 0.02)[0]                                 # first point >= 2 cm (path-wise recent) before the end
        if len(far) == 0:
            far = np.where(d >= min_travel_m)[0]
            if len(far) == 0:
                print(f"[teleop] insertion axis: too little recent travel ({d.max()*1e3:.0f} mm) — lifting along world up")
                return up
        i0 = int(far[-1])
        seg = pts[i0:]
        v = seg[-1] - seg[0]
        n = np.linalg.norm(v)
        if n < min_travel_m:
            return up
        axis_in = v / n
        lift = -axis_in
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(lift @ up)))))
        if ang > max_dev_deg:
            print(f"[teleop] insertion axis is {ang:.0f}° from world up (sideways drive?) — lifting along world up")
            return up
        print(f"[teleop] insertion axis from your last {n*1e3:.0f} mm of drive: {ang:.1f}° from world up → "
              f"lifting / descending along it (base tilt or rack lean absorbed)")
        return lift

    def _measure_world_up(self):
        """The tool rests flat NOW, so FK ⋅ (puck-up tool axis) IS world up in the base
        frame. Snap to the nearest base axis (mounts are axis-aligned; FK sag is 1-2°)."""
        R_meas, _ = self.s.fk(self.s.q_meas)
        up_meas = R_meas @ self.a_up_nominal
        up_meas /= np.linalg.norm(up_meas)
        axes = cw.BASE_AXES
        name = min(axes, key=lambda k: -float(up_meas @ np.asarray(axes[k])))
        cand = np.asarray(axes[name], float)
        off = math.degrees(math.acos(max(-1.0, min(1.0, float(up_meas @ cand)))))
        cur = np.asarray(self.s.up, float)
        cur_off = math.degrees(math.acos(max(-1.0, min(1.0, float(up_meas @ cur)))))
        print(f"[teleop] world up measured from the flat tool: {np.round(up_meas, 3)} → base {name} "
              f"({off:.1f}° off it); current up {np.round(cur, 2)} is {cur_off:.1f}° off")
        if not self.auto_up:
            if cur_off > 8:
                print("[teleop] WARNING: --up / saved up disagrees with the flat tool by "
                      f"{cur_off:.0f}° — LOCK will not be level. Remove --up to let i set it.")
            return
        if off > 8:
            print(f"[teleop] WARNING: the tool's puck-up axis is {off:.0f}° away from any base axis while "
                  "resting flat — is the plate ⟂ to the tool axis? is the arm mounted at an angle? up unchanged. "
                  f"If the mount is really tilted, start with --up {' '.join(f'{x:.3f}' for x in up_meas)}")
            return
        if np.linalg.norm(cand - cur) > 1e-6:
            print(f"[teleop] up := base {name} (was {np.round(cur, 2)}) — saved")
            self.s.up = cand
            if self.setup:
                self.setup.set("up", cand, f"imu level (i): flat tool measured {off:.1f} deg off {name}")
            if self.level_ctrl:
                self.level_ctrl.reset()
            if cw._last_pairs:
                rms = self.level.fit_mount([(R, u, cand) for R, u in cw._last_pairs])
                print(f"[teleop] mount refitted with the new up: rms {rms:.2f}°")
            elif not np.allclose(self.level.R_tool_imu, np.eye(3)):
                print("[teleop] the mount fit (k) was done with the OLD up — press k again")

    def _report_imu_axis(self):
        """Diagnostic only: compare the IMU's idea of the level axis (R_tool_imu @ u_ref) with the
        LOCK axis. A large difference means the IMU moved on the tool or the k fit is stale —
        the IMU loop is capped at imu_max_deg, so it cannot pull LOCK far, but it will saturate."""
        if self.level is None or self.level.u_ref_imu is None or np.allclose(self.level.R_tool_imu, np.eye(3)):
            return
        a_imu = self.level.R_tool_imu @ self.level.u_ref_imu
        a_imu /= np.linalg.norm(a_imu)
        d = math.degrees(math.acos(max(-1.0, min(1.0, float(a_imu @ self.a_up_tool)))))
        if d > 5:
            print(f"[teleop] WARNING: the IMU's level axis is {d:.1f}° from the LOCK axis — IMU moved on the tool or the "
                  "mount fit is stale: re-run k (then i). Until then the IMU loop will saturate.")
        else:
            print(f"[teleop] IMU level axis agrees with the LOCK axis within {d:.1f}°")

    def _adopt_imu_level_axis(self):
        """Kept for the k wizard: no longer replaces the LOCK axis (that comes from FK at i); reports only."""
        self._report_imu_axis()

    def _save_imu(self):
        if self.setup:
            self.setup.set_imu(self.level, "teleop wizard")
            print(f"[teleop] IMU calibration saved → {self.setup.path}")
        elif self.imu_calib_path:
            os.makedirs(os.path.dirname(self.imu_calib_path), exist_ok=True)
            self.level.save(self.imu_calib_path)

    # ---- main loop -------------------------------------------------------------
    def run(self, seconds=None):
        dt = self.s.dt
        t0 = next_t = time.perf_counter()
        n = 0
        print("[teleop] running — l lock/free  f fine  p point  y yaw-lock  h PICK-teach  w mid-point  j PLACE-teach  H re-teach pose only  <tag id digits>/b go+align  d descend  u lift  , . elbow  n posture  0 list  t/a station  "
              "r path  e episode  g gripper  [ ] gap-/+  L level-now  i level-ref  k mount-fit  c cam-fit  v tags  SPACE hold  S resync  s rail-stop  E release E-stop (panel red button)  C cycle (--cycle)  R record a drive only  o open  G grip  q quit")
        try:
            while not self.quit:
                now = time.perf_counter()
                if n:
                    self.late_max = max(self.late_max, now - next_t)
                if now > next_t + dt:
                    self.n_overrun += 1
                    next_t = now
                self.step(dt, now - t0)
                n += 1
                if seconds is not None and now - t0 >= seconds:
                    break
                next_t += dt
                sleep = next_t - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
        finally:
            self.s.ramp_down()
            for attr in ("episode", "path"):
                rec = getattr(self, attr)
                if rec is not None:
                    print(f"[teleop] {attr} saved: {rec.save()}")
            self.mouse.close()
            if self.imu is not None:
                self.imu.close()
            if self.gripper is not None and hasattr(self.gripper, "close_driver"):
                self.gripper.close_driver()
            if self.rail is not None:
                self.rail.close()                 # stops the rail if it is moving
            if self.control is not None:
                self.control.close()
            print(f"[teleop] stopped after {n} cycles, {self.s.n_ik_fail} IK rejections, "
                  f"{self.n_overrun} overruns (worst cycle start {self.late_max*1e3:.1f} ms late)")
            if self.camera is not None and hasattr(self.camera, "stats_line"):
                print(f"[teleop] {self.camera.stats_line()}")


# ----------------------------------------------------------------------------
def calib_mouse(mouse, cfg):
    print("push / twist the puck one axis at a time; Ctrl-C to stop")
    names = ["fwd", "left", "up", "roll", "pitch", "yaw"]
    try:
        while True:
            axes, buttons = mouse.read()
            if axes is None:
                time.sleep(0.01)
                continue
            i = int(np.argmax(np.abs(axes)))
            if abs(axes[i]) < 0.3:
                time.sleep(0.01)
                continue
            vec = np.zeros(3)
            vec[i % 3] = np.sign(axes[i])
            kind = "move along TCP" if i < 3 else "rotate about TCP"
            print(f"\rmouse {names[i]:5s} {axes[i]:+.2f}  →  {kind} axis {np.round(cfg.M @ vec, 0)}"
                  f"   buttons {buttons}      ", end="")
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def connect_real(can, fw, speed_percent, stream, arm="nero"):
    if arm_models.nero_control_available():
        # nero-control repo present: its connect / enable helpers (firmware detection, LEADER check)
        import connect_check as cc  # noqa: WPS433
        import move_to_pose as mp  # noqa: WPS433
        robot, detected = cc.connect(can, fw)
        modes = cc.read_modes(robot)
        if modes.get("linkage_role") == "LEADER":
            raise SystemExit("arm is in LEADER mode — switch to FOLLOWER first (nero_ctrl/mode_control.py)")
        if not mp.enable_with_timeout(robot):
            raise SystemExit("could not enable the motors")
        robot.set_speed_percent(speed_percent)
        try:
            robot.set_motion_mode("js" if stream == "move_js" else "j")
            robot.set_auto_set_motion_mode_enabled(False)
        except Exception:  # noqa: BLE001
            pass
        print(f"[teleop] connected on {can}, firmware {detected or fw}, {cc.format_mode_oneline(modes)}, "
              f"stream={stream}")
        return robot
    # stand-alone: pyAgxArm Nero driver directly
    return arm_models.connect_nero(can, fw, speed_percent, stream)


def _parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="nero", choices=["nero"])
    ap.add_argument("--can", default="can0")
    ap.add_argument("--fw", default="auto", help="firmware: auto / v111 / v112 / v120 / v121")
    ap.add_argument("--dry-run", action="store_true", help="no arm: simulated follower in this process")
    ap.add_argument("--sim", action="store_true", help="drive the Isaac Sim arm via tools/isaac_nero_bridge.py (UDP)")
    ap.add_argument("--sim-port", type=int, default=5800)
    ap.add_argument("--synthetic-mouse", action="store_true")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--calib", action="store_true", help="print puck axis → TCP axis map")
    ap.add_argument("--calib-mouse", action="store_true",
                    help="run the MOUSE MAP wizard right after connecting (arm moves, you push the puck), "
                         "even if a map is already saved")
    ap.add_argument("--no-calib-mouse", action="store_true",
                    help="never run the wizard at start-up (by default it runs once on an arm/sim when "
                         "no mouse map has been saved to the setup file yet)")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--v-lin", type=float, default=0.15)
    ap.add_argument("--v-ang", type=float, default=0.6)
    ap.add_argument("--a-lin", type=float, default=0.8)
    ap.add_argument("--a-ang", type=float, default=2.5)
    ap.add_argument("--liquid", action="store_true", help="gentle preset (0.08 m/s, 0.8 m/s², 0.4 rad/s)")
    ap.add_argument("--free", action="store_true", help="start in FREE mode")
    ap.add_argument("--lock-yaw", action="store_true", help="start with the yaw lock on (y toggles; all puck rotation ignored)")
    ap.add_argument("--no-yaw-lock-on-hold", action="store_true",
                    help="do not lock yaw automatically while the IMU hold is on after a tag alignment")
    ap.add_argument("--frame", choices=["tool", "base"], default="tool")
    ap.add_argument("--stream", choices=["move_j", "move_js"], default="move_j")
    ap.add_argument("--speed", type=int, default=100)
    ap.add_argument("--tcp-xyz", type=float, nargs=3, default=None)
    ap.add_argument("--tcp-rpy", type=float, nargs=3, default=None)
    ap.add_argument("--up", type=float, nargs=3, default=None, help="world up in base_link (default: setup file)")
    ap.add_argument("--box", type=float, nargs=6, default=None,
                    metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    ap.add_argument("--q0", type=float, nargs="+", default=None, help="dry-run start joints [rad]")
    ap.add_argument("--imu", default=None, help="WT901C serial port, e.g. /dev/ttyUSB1, or 'auto' to scan")
    ap.add_argument("--imu-baud", type=int, default=115200)
    ap.add_argument("--setup", default=None, help="setup JSON (default src/data/<arm>_setup.json)")
    ap.add_argument("--imu-calib", default=IMU_CALIB_DEFAULT, help="legacy IMU calibration JSON")
    ap.add_argument("--imu-gain", type=float, default=None, help="leveling integrator gain [1/s] (default 1.0)")
    ap.add_argument("--imu-rate", type=float, default=1.5, help="max rate of change of the IMU correction [deg/s] (no jumps)")
    ap.add_argument("--imu-loop", action="store_true",
                    help="enable the real-time IMU leveling correction (default OFF: the IMU only calibrates the FK level at i/k "
                         "and is shown in the HUD; control is FK only)")
    ap.add_argument("--imu-checkpoint", action="store_true",
                    help="IMU leveling only at checkpoints: once at the hover after a station move / replay, once right before "
                         "d (descend), and on key L — the correction is then held. No continuous loop while driving.")
    ap.add_argument("--plate-model", metavar="WEIGHTS", help="FastSAM .pt file for plate stations")
    ap.add_argument("--plate-pick-id", type=int, help="teach this fixed hotel tag with plate correction on h")
    ap.add_argument("--plate-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="box around the plate in the raw unrotated hover image")
    ap.add_argument("--plate-rim-mm", type=float, help="rim height minus hotel tag center height in mm")
    ap.add_argument("--plate-size-mm", nargs=2, type=float, default=(127.76, 85.48), metavar=("LONG", "SHORT"))
    ap.add_argument("--camera", action="store_true", help="D405 + AprilTag for station teaching")
    ap.add_argument("--view", action="store_true", help="with --camera: live window with the detected tags")
    ap.add_argument("--view-rotate", type=int, default=180, choices=[0, 90, 180, 270],
                    help="rotate the live window (display only; 180 for a camera mounted upside down)")
    ap.add_argument("--pre-back", type=float, default=0.0, help="b/1-9: go first to this far BEHIND the station [m] (tool fwd); 0 = straight to the taught hover")
    ap.add_argument("--pre-up", type=float, default=0.0, help="b/1-9: ... and this far ABOVE it [m] (tool up axis); 0 = none")
    ap.add_argument("--elbow-joint", type=int, default=3, help=", . keys nudge this joint through the null space (1-based)")
    ap.add_argument("--elbow-rate", type=float, default=0.4, help="rad/s of the elbow nudge while the key repeats")
    ap.add_argument("--ns-rate", type=float, default=None, help="null-space drift toward the preferred posture [rad/s] (default 0.05)")
    ap.add_argument("--transit-mm", type=float, default=0.0,
                    help="b/1-9: fly over the top this high above the higher of start/goal [mm]; 0 = plain joint move")
    ap.add_argument("--no-depth-guard", action="store_true", help="do not use the D405 depth during transits")
    vg = ap.add_argument_group("distributed vision (Jetson grabs, desktop PC detects; see README)")
    vg.add_argument("--vision-listen", metavar="HOST:PORT", default=None,
                    help="with --camera: do NOT detect here; send frames to tools/vision_pc.py on the PC, which "
                         "connects to this address (the direct-link IP, e.g. 192.168.50.2:5810)")
    vg.add_argument("--vision-peer", metavar="IP", default=None, help="accept the vision PC only from this IP")
    vg.add_argument("--vision-fps", type=float, default=15.0,
                    help="max frames/s sent to the PC (raw 1280x720 colour+depth ≈ 37 Mbit per frame)")
    vg.add_argument("--vision-color", choices=["raw", "jpeg"], default="raw",
                    help="raw = bit-exact BGR8 (default); jpeg = much smaller colour (scene-dependent), lossy; depth is always raw Z16")
    vg.add_argument("--vision-jpeg-quality", type=int, default=95)
    vg.add_argument("--vision-timeout", type=float, default=1.5,
                    help="a vision-guided step waits at most this long for a PC result of a NEW frame [s]")
    vg.add_argument("--vision-plate-timeout", type=float, default=10.0, help="... for the PC's plate (FastSAM) answer [s]")
    vg.add_argument("--vision-source", default="d405",
                    help="d405 (default) | synthetic (rendered tag, for dry runs) | COLOR.png[,DEPTH16.png]")
    vg.add_argument("--camera-fps", type=int, default=30, help="D405 frame rate (5/15/30 at 1280x720)")
    rg = ap.add_argument_group("linear rail (Arduino Uno, photo sensors SW1..SW4; keys x1..x4, s = stop)")
    rg.add_argument("--rail-listen", metavar="HOST:PORT", default=None,
                    help="the Uno is on the PC: tools/rail_pc.py --jetson HOST:PORT connects here (e.g. 192.168.50.2:5811)")
    rg.add_argument("--rail-peer", metavar="IP", default=None, help="accept the rail PC only from this IP (default: --vision-peer)")
    rg.add_argument("--rail-port", metavar="DEV", default=None, help="the Uno is plugged in HERE: auto | /dev/ttyACMx")
    cg = ap.add_argument_group("button panel (tools/gui_pc.py on the PC)")
    cg.add_argument("--control-listen", metavar="HOST:PORT", default=None,
                    help="accept the PC's button panel here (e.g. 192.168.50.2:5812); puck and terminal keys keep working")
    cg.add_argument("--control-peer", metavar="IP", default=None, help="accept the panel only from this IP (default: --vision-peer)")
    ap.add_argument("--replay-speed", type=float, default=3.0, help="RAW replay speed-up (only with --replay-raw)")
    ap.add_argument("--replay-raw", action="store_true", help="replay the recorded drive as-is (sped up) instead of the smoothed version")
    ap.add_argument("--replay-tol-mm", type=float, default=15.0, help="smoothing: how far the replay may cut your path's wiggles [mm]")
    ap.add_argument("--replay-qdot", type=float, default=2.0, help="smoothing: joint speed cap [rad/s] (0.25 until 2026-12-21, then 0.5, 1.0)")
    ap.add_argument("--replay-qddot", type=float, default=4.0, help="smoothing: joint acceleration cap [rad/s^2] (0.5 until 2026-12-21, then 1.0, 2.0)")
    ap.add_argument("--replay-slow-mm", type=float, default=50.0,
                    help="replayed drive: its first / last this many mm (TCP distance from the station, i.e. pulling out "
                         "of / going into the rack) follow your recorded path unsmoothed at --replay-slow-speed; 0 = off "
                         "(before 2026-12-18: smoothed and fast up to the station)")
    ap.add_argument("--replay-slow-speed", type=float, default=30.0,
                    help="TCP speed cap [mm/s] in that zone (acceleration scaled to match; 15 until 2026-12-22)")
    ap.add_argument("--cycle", default="", metavar="'pick_30>place_2, pick_25>place_1'",
                    help="pick & place cycle for key C / the panel (pick>place pairs in order; tag ids work: 30>2)")
    ap.add_argument("--cycle-repeat", type=int, default=1, help="how many times C runs the whole cycle")
    ap.add_argument("--cycle-release-mm", type=float, default=10.0,
                    help="cycle: release by opening the jaws only this much wider than the grip (needs the mm calibration)")
    ap.add_argument("--cycle-grip-pct", type=float, default=12.0,
                    help="cycle grip / inner-grip output %% (g stays at 7 %%; 7 closed too slowly)")
    ap.add_argument("--inner-grip", default="pick_29", metavar="PICK[,...]",
                    help="cycle picks gripped from inside (disk lid): jaws closed on the way there, after d open "
                         "--cycle-inner-mm; its place closes that much; the next pick gets the gap back. '' = off")
    ap.add_argument("--cycle-inner-mm", type=float, default=10.0)
    ap.add_argument("--inner-close-delay", type=float, default=3.0,
                    help="inner grip: start closing the jaws this many s after leaving the last station")
    ap.add_argument("--cycle-grip-mm", type=float, default=10.0,
                    help="cycle pick: close the jaws at most this much (stops on a part; nothing held = go on)")
    ap.add_argument("--entry-clear", default="pick_29:30", metavar="STATION:MM[,...]",
                    help="replayed drives enter these stations from at least MM above the grasp pose: across at "
                         "that height, then straight down (disk pick caught on a sideways entry). '' = off")
    ap.add_argument("--hover-at", default="place_26:30", metavar="STATION:MM[,...]",
                    help="H at these stations puts the hover MM above the grasp pose (else --hover-mm; disk place). '' = off")
    ap.add_argument("--du-speed", type=float, default=20.0, metavar="MM_S",
                    help="d / u speed [mm/s] (acceleration scales with its square, same profile; 10 = before 2026-12-22)")
    ap.add_argument("--lift-up", default="place_27:30", metavar="STATION:MM[,...]",
                    help="u at these stations is a straight world-up lift of MM only (no tag align; TIPBOX place "
                         "touched on the way out). '' = off")
    ap.add_argument("--replay-ease", type=float, default=0.8,
                    help="smoothing: S-curve easing [s] of the smoothed middle (acceleration ramps instead of jumping, "
                         "+~this long per stretch; 0 = trapezoid as before 2026-12-22)")
    ap.add_argument("--rail-arm-paced", action="store_true",
                    help="while the rail moves, the arm's (smoothed) motion is stretched to its taught time so it ends "
                         "with the rail; default: at the replay caps, then it waits")
    ap.add_argument("--rail-arm-taught", action="store_true",
                    help="while the rail moves inside a drive, the arm follows the taught motion at the TAUGHT pace "
                         "(before 2026-12-22); default: at the replay caps, then it waits for the rail")
    ap.add_argument("--no-transit-level", action="store_true",
                    help="no IMU leveling while a recorded drive is replayed (the joints as recorded; test for wrist "
                         "nodding: the leveler trims in bursts wherever the drive is slow)")
    ap.add_argument("--no-vertical-entry", action="store_true",
                    help="end the drive as recorded (default: its last straight-down part becomes an exact vertical "
                         "line onto the station — the fitted replay came down slanted into the 24-well rack)")
    ap.add_argument("--replay-no-fit", action="store_true",
                    help="ROLLBACK: do not shift the drive's first / last --replay-slow-mm onto the arm / the re-taught "
                         "station (encoder drift; before 2026-12-18 the drive ended at the old pose)")
    ap.add_argument("--hover-back-mm", type=float, default=0.0,
                    help="h/j: also back off this much horizontally (opposite the tool forward axis) before reading the tag — "
                         "use when the tag falls out of the camera's view straight above the grasp")
    ap.add_argument("--hover-mm", type=float, default=15.0,
                    help="h: lift this much (world up) from the grasp pose to read the tag and save the station")
    ap.add_argument("--align-yaw-only", action="store_true",
                    help="ROLLBACK: LOCK stations align translation + yaw only (before 2026-12-18); default = all 6 axes")
    ap.add_argument("--align-jerky", action="store_true",
                    help="ROLLBACK: tag-alignment steps timed by speed only + fixed 0.35 s settle (before 2026-12-18); "
                         "default = acceleration-capped steps, look when the joints have stopped")
    ap.add_argument("--tag-size", type=float, default=None, help="AprilTag edge [m] (default: setup file)")
    ap.add_argument("--tag-black", default=None, metavar="ID:MM,...",
                    help="per-tag size, edge of the BLACK square in mm, e.g. 12:24.2,13:30")
    ap.add_argument("--tag-overall", default=None, metavar="ID:MM,...",
                    help="per-tag size given as the OVERALL printed size incl. the white border, e.g. 12:30.2 "
                         "(black edge = overall x 8/(8+2*quiet modules))")
    ap.add_argument("--quiet-modules", type=int, default=1, help="white border width in modules for --tag-overall (default 1)")
    ap.add_argument("--tag-candidates", default=None, metavar="MM,MM", help="possible BLACK-edge sizes; each tag's size is identified from the stereo depth (default: setup, 24,32)")
    ap.add_argument("--tag-overall-candidates", default=None, metavar="MM,MM", help="possible OVERALL sizes incl. the white border, e.g. 30,40")
    ap.add_argument("--save-tag-sizes", action="store_true", help="store the per-tag sizes in the setup file")
    ap.add_argument("--gripper", action="store_true", help="AgileX gripper through pyAgxArm")
    ap.add_argument("--gripper-force", type=float, default=3.0)
    ap.add_argument("--xl430", nargs="?", const="auto", default=None, metavar="PORT",
                    help="XL430 rack-and-pinion gripper (src/xl430_gripper.py) on the OpenRB-150; "
                         "'auto' or a port like /dev/ttyACM1. Works in --dry-run too.")
    ap.add_argument("--xl430-id", type=int, default=1, help="Dynamixel ID (XM430-W350 as found: 1)")
    ap.add_argument("--xl430-baud", type=int, default=57600, help="bus baud rate (XM430-W350 as found: 57600)")
    ap.add_argument("--xl430-force", type=float, default=None, help="g output limit %% = squeeze force (default 7; the startup line prints it)")
    ap.add_argument("--xl430-object-mm", type=float, default=0.0, help="object width for g (0 = close fully)")
    ap.add_argument("--xl430-no-home", action="store_true", help="do not home at start (jaws will not move until you home)")
    ap.add_argument("--xl430-stop-load", type=float, default=None,
                    help="load %% that counts as the hard stop / fully closed (default 20; raise if a light touch ends the move)")
    ap.add_argument("--xl430-grasp-load", type=float, default=None,
                    help="load %% that counts as 'object grasped' (default 18; capped at 0.6 x --xl430-force)")
    ap.add_argument("--no-hud", action="store_true")
    return ap.parse_args()


class _Tee:
    """Duplicate stdout into src/data/logs/teleop_<ts>.log (and teleop_latest.log)."""

    def __init__(self, path):
        import io  # noqa: WPS433
        self._out = sys.stdout
        self._f = io.open(path, "a", encoding="utf-8", buffering=1)
        self.listener = None                      # control_link.ControlServer.push_log (button panel)

    def write(self, s):
        self._out.write(s)
        try:
            self._f.write(s)
        except Exception:  # noqa: BLE001
            pass
        if self.listener is not None:
            self.listener(s)

    def flush(self):
        self._out.flush()
        self._f.flush()

    def isatty(self):
        return self._out.isatty()

    def fileno(self):
        return self._out.fileno()


def main():
    a = _parse()
    import visual_align as va  # noqa: WPS433
    va.FULL_6DOF = not a.align_yaw_only
    va.SMOOTH = not a.align_jerky
    plate_detector = None
    remote = a.vision_listen is not None
    if remote and not a.camera:
        raise SystemExit("--vision-listen requires --camera")
    if remote and a.plate_model:
        raise SystemExit("distributed mode: FastSAM runs on the PC — give --plate-model to tools/vision_pc.py there, "
                         "not to the Jetson (keep --plate-pick-id/--plate-roi/--plate-rim-mm here)")
    if a.plate_pick_id is not None:
        if not ((a.plate_model or remote) and a.plate_roi and a.plate_rim_mm is not None):
            raise SystemExit("plate teaching requires --plate-model (or --vision-listen + the PC's --plate-model), "
                             "--plate-roi and --plate-rim-mm")
        if not (all(np.isfinite(a.plate_size_mm)) and a.plate_size_mm[0] > a.plate_size_mm[1] > 0
                and np.isfinite(a.plate_rim_mm)):
            raise SystemExit("invalid plate dimensions or rim height")
    if a.plate_model:
        if not a.camera:
            raise SystemExit("--plate-model requires --camera")
        from plate_vision import PlateDetector
        plate_detector = PlateDetector(a.plate_model)
    try:
        logdir = os.path.join(DATA_DIR, "logs")
        os.makedirs(logdir, exist_ok=True)
        logpath = os.path.join(logdir, "teleop_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".log")
        sys.stdout = _Tee(logpath)
        latest = os.path.join(logdir, "teleop_latest.log")
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(os.path.basename(logpath), latest)
        print(f"[teleop] log → {logpath}  (argv: {' '.join(sys.argv[1:])})")
        print(f"[teleop] station tag alignment: {'translation + yaw only (--align-yaw-only)' if a.align_yaw_only else 'all 6 axes (roll/pitch too)'}, "
              f"{'speed-timed steps + fixed settle (--align-jerky)' if a.align_jerky else 'smooth steps, look when still'}")
    except Exception as e:  # noqa: BLE001
        print(f"[teleop] file log disabled: {e}")
    setup = Setup(a.setup, arm=a.arm)
    model = arm_models.get_model(a.arm)
    print("[teleop] " + setup.summary())
    cfg = TeleopConfig(v_lin_max=a.v_lin, v_ang_max=a.v_ang, a_lin_max=a.a_lin, a_ang_max=a.a_ang,
                       frame=a.frame, imu_gain=(a.imu_gain if a.imu_gain is not None else 1.0), imu_rate_dps=a.imu_rate,
                       imu_loop=(a.imu_loop or a.imu_checkpoint), imu_mode=("checkpoint" if a.imu_checkpoint else "continuous"), M=setup.M)
    if a.liquid:
        cfg.v_lin_max, cfg.a_lin_max, cfg.v_ang_max = 0.08, 0.8, 0.4
    scfg = StreamConfig(rate_hz=a.rate, stream=a.stream, speed_percent=a.speed,
                        tcp_xyz=tuple(a.tcp_xyz or setup.d["tcp_xyz"]), tcp_rpy=tuple(a.tcp_rpy or setup.d["tcp_rpy"]),
                        up=np.asarray(a.up if a.up is not None else setup.d["up"], float))
    if a.box is not None:
        scfg.box_min, scfg.box_max = np.array(a.box[:3]), np.array(a.box[3:])
    if a.ns_rate is not None:
        scfg.ns_rate = a.ns_rate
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

    mouse = SyntheticMouse() if a.synthetic_mouse else SpaceMouse(required=bool(a.calib))
    if a.calib:
        calib_mouse(mouse, cfg)
        return

    if a.dry_run:
        if a.q0 is not None:
            q0 = np.array(a.q0)
        else:
            q0 = np.array([0.0, -1.2, 0.0, 1.6, 0.0, 0.3, 0.0])
        robot = FakeRobot(q0)
        print("[teleop] DRY RUN — no arm connected (real puck / IMU / camera are still used if given)")
    elif a.sim:
        from sim_bridge import UdpRobot  # noqa: WPS433
        robot = UdpRobot(port=a.sim_port)
        print(f"[teleop] SIM — Isaac Sim arm on udp:{a.sim_port}")
    else:
        robot = connect_real(a.can, a.fw, a.speed, a.stream, a.arm)
    streamer = NeroStreamer(robot, scfg, model=model)      # only reads the joints here; nothing is sent before the loop

    imu = level = None
    if a.imu == "auto":
        a.imu = wt901c.find_port(a.imu_baud, log=print)
        if a.imu is None:
            raise SystemExit("no WT901C found on /dev/ttyUSB* or /dev/ttyACM* (baud? tools/wt901c_check.py --list)")
        print(f"[teleop] IMU auto-detected on {a.imu}")
    if a.imu == "fake":
        if not a.dry_run:
            raise SystemExit("--imu fake is for --dry-run")
        imu = wt901c.FakeIMU(lambda: streamer.fk(robot.q_actual())[0], np.eye(3), streamer.up)
        print("[teleop] FAKE IMU (dry run): reports gravity from the fake arm's true pose (mounted as the stored calibration says)")
    elif a.imu:
        imu = wt901c.WT901C(a.imu, a.imu_baud)
        time.sleep(0.3)
    if imu is not None:
        if setup.d.get("imu"):
            level = setup.imu_level()
        elif os.path.exists(a.imu_calib):
            level = wt901c.ImuLevel.load(a.imu_calib)
        else:
            level = wt901c.ImuLevel(a_up_tool=setup.M @ [0.0, 0.0, 1.0])
        if isinstance(imu, wt901c.FakeIMU):
            imu.R_imu_tool = np.asarray(level.R_tool_imu, float).T       # consistent with the stored mount calibration
        print(f"[teleop] IMU on {a.imu}: {imu.rate_hz():.0f} Hz, "
              f"{'calibrated' if setup.imu_calibrated else 'NOT calibrated — press i (flat), then k'}; "
              f"real-time correction {'CHECKPOINT mode (--imu-checkpoint: key L only; station moves / d / g / u use the camera, never the IMU)' if a.imu_checkpoint else ('ON (--imu-loop)' if a.imu_loop else 'OFF — FK only, IMU calibrates (i/k) and monitors')}")
        if imu.rate_hz() < 50:
            print("[teleop] IMU rate is low — tools/wt901c_check.py --set-rate 200 --set-bandwidth 98")
    gripper = None
    if a.xl430:
        from xl430_adapter import XL430TeleopGripper  # noqa: WPS433
        gripper = XL430TeleopGripper(a.xl430, a.xl430_id, a.xl430_baud, a.xl430_force, a.xl430_object_mm,
                                     home=not a.xl430_no_home, stop_load_pct=a.xl430_stop_load,
                                     grasp_load_pct=a.xl430_grasp_load)
        print("[teleop] XL430 gripper ready — g open/grip, [ ] gap -/+ 5 mm")
    elif a.gripper and not (a.dry_run or a.sim):
        gripper = Gripper(robot, force=a.gripper_force)
        print(f"[teleop] gripper ready ({gripper.mode} mode, open {gripper.open_m*1e3:.0f} mm)")

    # the camera comes last: its grab thread + window are the only things that need a close() on an early exit
    camera = detector = None
    if a.camera and remote:
        import vision_remote as vr  # noqa: WPS433
        camera, detector = vr.open_remote_camera(a.vision_listen, tag_size_map, source=a.vision_source,
                                                 peer=a.vision_peer, fps=a.vision_fps, color_enc=a.vision_color,
                                                 jpeg_quality=a.vision_jpeg_quality, timeout=a.vision_timeout,
                                                 plate_timeout=a.vision_plate_timeout, camera_fps=a.camera_fps)
        plate_detector = vr.RemotePlate()          # FastSAM on the PC; stations with a plate reference work as before
        print(f"[teleop] D405 frames go to the vision PC; tag sizes (from this setup file): {detector.describe()}"
              + (" — --view ignored here: the window is tools/vision_pc.py --view on the PC" if a.view else ""))
    elif a.camera:
        import vision_d405 as vd  # noqa: WPS433
        if a.vision_source != "d405":              # same synthetic / recorded input as the distributed mode (comparisons)
            import vision_remote as vr  # noqa: WPS433
            d405 = vr.LocalAdapter(vr.make_source(a.vision_source, a.camera_fps))
        else:
            d405 = vd.D405Camera(fps=a.camera_fps)
        detector = vd.TagDetector(d405.intrinsics(), tag_size_map)
        camera = vd.CameraWorker(d405, detector, view=a.view, rotate=a.view_rotate)   # background grab + detect (+ window)
        print(f"[teleop] D405 ready, tag sizes: {detector.describe()}" + (" — live window on (--view)" if a.view else ""))

    with RawKeys() as keys:
        tele = SpaceMouseTeleop(streamer, mouse, cfg, keys, imu=imu, level=level,
                                imu_calib_path=a.imu_calib, camera=camera, detector=detector,
                                tag_size=tag_size, T_tool_cam=setup.T_tool_cam, gripper=gripper,
                                source="synthetic" if a.synthetic_mouse else "spacemouse",
                                hud=not a.no_hud, setup=setup,
                                auto_up=(a.up is None and not setup.was_set("up")))
        tele.plate_detector, tele.plate_pick_id = plate_detector, a.plate_pick_id
        tele.plate_settings = dict(roi=a.plate_roi, rim_mm=a.plate_rim_mm, size_mm=a.plate_size_mm)
        if a.rail_listen or a.rail_port:
            import rail_remote  # noqa: WPS433
            tele.rail = rail_remote.open_rail(a.rail_listen, a.rail_port, peer=a.rail_peer or a.vision_peer)
        if a.control_listen:
            import control_link  # noqa: WPS433
            from vision_link import parse_hostport  # noqa: WPS433
            try:
                tele.control = control_link.ControlServer(parse_hostport(a.control_listen, 5812),
                                                          peer=a.control_peer or a.vision_peer,
                                                          status_fn=tele.control_status, urgent_fn=tele.control_urgent,
                                                          pose_fn=tele.control_pose)
            except OSError as e:
                raise SystemExit(f"--control-listen {a.control_listen}: {e} (another teleop still running? wrong IP?)")
            if isinstance(sys.stdout, _Tee):
                sys.stdout.listener = tele.control.push_log
        if a.free:
            tele.locked = False
        tele.pre_back, tele.pre_up = a.pre_back, a.pre_up
        tele.hover_m = a.hover_mm * 1e-3
        tele.hover_back_m = a.hover_back_mm * 1e-3
        tele.replay_speed = a.replay_speed
        tele.replay_smooth = not a.replay_raw
        tele.yaw_locked, tele.yaw_lock_on_hold = a.lock_yaw, not a.no_yaw_lock_on_hold
        tele.replay_tol_m, tele.replay_qdot, tele.replay_qddot = a.replay_tol_mm * 1e-3, a.replay_qdot, a.replay_qddot
        tele.replay_slow_m, tele.replay_slow_v = a.replay_slow_mm * 1e-3, a.replay_slow_speed * 1e-3
        tele.replay_fit = not a.replay_no_fit
        tele.transit_level = not a.no_transit_level
        tele.rail_arm_fast = not a.rail_arm_taught
        tele.replay_ease_s = a.replay_ease
        tele.rail_arm_paced = a.rail_arm_paced
        tele.du_v = max(a.du_speed, 1.0) * 1e-3
        tele.vertical_entry = not a.no_vertical_entry
        tele.cycle_release_mm = float(a.cycle_release_mm)
        tele.cycle_grip_mm = float(a.cycle_grip_mm)
        tele.cycle_grip_pct = float(a.cycle_grip_pct)
        tele.cycle_inner_mm = float(a.cycle_inner_mm)
        tele.inner_close_delay_s = float(a.inner_close_delay)
        tele.inner_grip = {x.strip() for x in a.inner_grip.split(",") if x.strip()}
        for item in filter(None, (x.strip() for x in a.entry_clear.split(","))):
            try:
                n, mm = item.split(":")
                tele.entry_clear[n.strip()] = float(mm) * 1e-3
            except ValueError:
                print(f"[teleop] --entry-clear {item!r} ignored (STATION:MM)")
        for item in filter(None, (x.strip() for x in a.hover_at.split(","))):
            try:
                n, mm = item.split(":")
                tele.hover_at[n.strip()] = float(mm) * 1e-3
            except ValueError:
                print(f"[teleop] --hover-at {item!r} ignored (STATION:MM)")
        for item in filter(None, (x.strip() for x in a.lift_up.split(","))):
            try:
                n, mm = item.split(":")
                tele.lift_up[n.strip()] = float(mm) * 1e-3
            except ValueError:
                print(f"[teleop] --lift-up {item!r} ignored (STATION:MM)")
        if tele.lift_up:
            print("[teleop] u lifts straight up only at: " + ", ".join(f"{n} {m*1e3:.0f} mm" for n, m in tele.lift_up.items()))
        if a.cycle:
            try:
                tele.cycle_pairs, tele.cycle_repeat = tele.parse_cycle(a.cycle), max(1, a.cycle_repeat)
                print(f"[cycle] C runs: {', '.join(f'{x} → {y}' for x, y in tele.cycle_pairs)}"
                      + (f" x{tele.cycle_repeat}" if tele.cycle_repeat > 1 else ""))
            except ValueError as e:
                print(f"[cycle] --cycle ignored: {e}")
        tele.transit_m = (a.transit_mm * 1e-3) if a.transit_mm > 0 else None
        if camera is not None and hasattr(camera, "latest_frame") and not a.no_depth_guard and tele.transit_m is not None:
            from depth_guard import DepthGuard  # noqa: WPS433
            tele.depth_guard = DepthGuard(camera, setup.T_tool_cam, streamer)
            print(f"[teleop] transits fly {a.transit_mm:.0f} mm over the top, camera turned toward the motion, depth guard ON")
        elif tele.transit_m is not None:
            print(f"[teleop] transits fly {a.transit_mm:.0f} mm over the top (no depth guard)")
        else:
            print("[teleop] b/1-9: straight line to the pre-pose (no over-the-top transit; --transit-mm 100 to enable)")
        try:
            import stations as _stn  # noqa: WPS433
            _stn.CURRENT_TAG_SIZE = (detector.size_known if detector is not None
                                     else (lambda tid: tag_size_map.get(int(tid), tag_size)))
            _names = _stn.list_stations()
            if _names:
                print(f"[teleop] stations: {', '.join(_names)}   (digit key = tag id, b = newest)")
                _stale = [n for n in _names if not _stn.Station.load(n).check_tag_sizes(log=lambda *m: None)]
                if _stale:
                    print(f"[teleop] WARNING: tag_size_m changed (now {tag_size*1e3:.1f} mm) — these stations were taught "
                          f"with another tag size and must be re-taught (h / j): {', '.join(_stale)}")
        except Exception as e:  # noqa: BLE001
            print(f"[teleop] station check skipped: {e.__class__.__name__}: {e}")
        tele.elbow_joint, tele.elbow_rate = a.elbow_joint, a.elbow_rate
        if setup.d.get("q_pref") is not None and len(setup.d["q_pref"]) == streamer.n:
            streamer.set_pref(setup.d["q_pref"])
            print(f"[teleop] posture preference loaded: {np.round(np.degrees(streamer.q_pref)).astype(int).tolist()} (n to re-teach, N to clear)")
        # first-run calibration: the arm moves along each TCP axis, you push the puck that way
        first_run = setup is not None and not setup.mouse_map_set
        want_calib = a.calib_mouse or (first_run and not a.no_calib_mouse and not a.dry_run
                                       and not a.synthetic_mouse)
        if want_calib:
            print("[teleop] " + ("--calib-mouse: " if a.calib_mouse else
                                 "no mouse map saved yet for this arm — ") +
                  "running the MOUSE MAP wizard first (--no-calib-mouse to skip, m to redo later)")
            if not tele.mouse_map(attempts=3):
                print("[teleop] continuing with the " + ("saved" if setup.mouse_map_set else "default")
                      + " mouse map — press m any time to try again")
        if level is not None and not setup.imu_calibrated:
            tele.level_ctrl = None            # no closed loop until the level reference exists
        tele.run(seconds=a.seconds)
    if camera is not None:
        camera.close()


if __name__ == "__main__":
    main()
