#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Arm kinematics behind the streamer, so the same stack drives the Nero (7)
and the Piper (6).

    model = get_model("piper")            # or "nero", "piper_h", "piper_l", "piper_x"
    R, p  = model.fk_tcp(q, R_t, t_t)
    q, pos_err, ang_err = model.ik(q0, p, R, R_t, t_t)

MdhModel uses the modified-DH tables that pyAgxArm itself uses for its fk()
(copied from pyAgxArm.api.constants.ROBOT_MDH_PRESET, Craig convention:
T_i = Rx(alpha_i) Tx(a_i) Rz(theta_i + off_i) Tz(d_i)), so our flange pose is
the controller's flange pose. IK is damped least squares with a numeric
Jacobian, joint limits, a per-iteration step cap and (n > 6) a null-space
attractor — the same contract level_path.solve_pose offers for the Nero.

NeroUrdfModel wraps the repo's URDF kinematics (nero_kinematics / level_path)
unchanged: the Nero path behaves exactly as before.
"""
from __future__ import annotations

import math
import time
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)

# (d, a, alpha, theta_offset) per joint — identical to pyAgxArm's presets
MDH_PRESET = {
    "piper": ((0.123, 0.0, 0.0, 0.0),
              (0.0, 0.0, -math.pi / 2, -3.0058060377846343),
              (0.0, 0.28503, 0.0, -1.793849405199772),
              (0.25075, -0.02198, math.pi / 2, 0.0),
              (0.0, 0.0, -math.pi / 2, 0.0),
              (0.091, 0.0, math.pi / 2, 0.0)),
    "piper_h": ((0.123, 0.0, 0.0, 0.0),
                (0.0, 0.0, -math.pi / 2, -3.0058060377846343),
                (0.0, 0.28503, 0.0, -1.793849405199772),
                (0.25575, -0.02198, math.pi / 2, 0.0),
                (0.0, 0.0, -math.pi / 2, 0.0),
                (0.0963, 0.0, math.pi / 2, 0.0)),
    "piper_l": ((0.123, 0.0, 0.0, 0.0),
                (0.0, 0.0, -math.pi / 2, -3.0058060377846343),
                (0.0, 0.33823, 0.0, -1.793849405199772),
                (0.32075, -0.02301, math.pi / 2, 0.0),
                (0.0, 0.0, -math.pi / 2, 0.0),
                (0.091, 0.0, math.pi / 2, 0.0)),
    "piper_x": ((0.123, 0.0, 0.0, math.pi),
                (0.0, 0.0, math.pi / 2, 0.13578661580515886),
                (0.0, 0.28503, 0.0, 2.8380798966679794),
                (0.0, 0.27364, 0.0, 0.08063421144213803),
                (0.0, 0.07466, -math.pi / 2, math.pi / 2),
                (0.03526, 0.0, math.pi / 2, 0.0)),
    # Nero 7-DoF — pyAgxArm ROBOT_MDH_PRESET["nero"]; flange pose matches robot.fk() / get_flange_pose()
    "nero": ((0.138, 0.0, 0.0, 0.0),
             (0.0, 0.0, math.pi / 2, math.pi),
             (0.31, 0.0, math.pi / 2, math.pi),
             (0.0, 0.0, math.pi / 2, math.pi),
             (0.27001, 0.0, math.pi / 2, math.pi / 2),
             (0.0, 0.0, math.pi / 2, math.pi / 2),
             (0.0235, 0.0, math.pi / 2, 0.0)),
}
# rad, from pyAgxArm's default config (piper); the variants share them unless you know better
JOINT_LIMITS = {
    "piper": np.array([[-2.617994, 2.617994], [0.0, 3.141593], [-2.967060, 0.0],
                       [-1.745330, 1.745330], [-1.221730, 1.221730], [-2.094396, 2.094396]]),
}
JOINT_LIMITS["piper_h"] = JOINT_LIMITS["piper_l"] = JOINT_LIMITS["piper_x"] = JOINT_LIMITS["piper"]
# rad, pyAgxArm ROBOT_JOINT_LIMIT_PRESET_RAD["nero"] (±155, ±100, ±158, -58..123, ±158, -42..50, ±90 deg)
JOINT_LIMITS["nero"] = np.array([[-2.705261, 2.705261], [-1.745330, 1.745330], [-2.757621, 2.757621],
                                 [-1.012291, 2.146755], [-2.757621, 2.757621], [-0.733039, 0.872665],
                                 [-1.570797, 1.570797]])

MDH_PRESET_KEYS = tuple(MDH_PRESET)


def _rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def tcp_transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    return _rpy_to_R(rpy), np.asarray(xyz, float)


def _log_rot(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if math.pi - ang < 1e-6:
        # 180°: axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(A), 0.0))
        axis = axis / (np.linalg.norm(axis) or 1.0)
        return axis * ang
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(ang))
    return w * ang


class MdhModel:
    def __init__(self, name):
        if name not in MDH_PRESET:
            raise KeyError(f"unknown arm {name!r}; known: {MDH_PRESET_KEYS}")
        self.name = name
        self.mdh = MDH_PRESET[name]
        self.n = len(self.mdh)
        lim = JOINT_LIMITS[name]
        self.lo, self.hi = lim[:, 0].copy(), lim[:, 1].copy()

    # -- FK --------------------------------------------------------------------
    def fk_flange(self, q):
        T = np.eye(4)
        for (d, a, alpha, off), qi in zip(self.mdh, q):
            ca, sa = math.cos(alpha), math.sin(alpha)
            ct, st = math.cos(qi + off), math.sin(qi + off)
            L = np.array([[ct, -st, 0.0, a],
                          [ca * st, ca * ct, -sa, -sa * d],
                          [sa * st, sa * ct, ca, ca * d],
                          [0.0, 0.0, 0.0, 1.0]])
            T = T @ L
        return T[:3, :3], T[:3, 3]

    def fk_tcp(self, q, R_t=None, t_t=None):
        R, p = self.fk_flange(q)
        if R_t is None:
            return R, p
        return R @ R_t, p + R @ t_t

    def jac_tcp(self, q, R_t=None, t_t=None, eps=1e-6):
        """Numeric 6 x n geometric Jacobian (v; w in the base frame)."""
        R0, p0 = self.fk_tcp(q, R_t, t_t)
        J = np.zeros((6, self.n))
        for i in range(self.n):
            dq = np.array(q, float)
            dq[i] += eps
            Ri, pi = self.fk_tcp(dq, R_t, t_t)
            J[:3, i] = (pi - p0) / eps
            J[3:, i] = _log_rot(Ri @ R0.T) / eps
        return J

    # -- IK --------------------------------------------------------------------
    def ik(self, q0, p_target, R_target, R_t=None, t_t=None, iters=30, damping=1e-3,
           pos_tol=5e-4, ang_tol=2e-4, step_max=0.25, k_ns=0.0, attract=None, **_):
        """Damped least squares from q0. Returns (q, pos_err, ang_err)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        p_target = np.asarray(p_target, float)
        W = np.diag([1.0, 1.0, 1.0, 0.3, 0.3, 0.3])      # metres vs radians scaling
        use_ns = k_ns > 0 and attract is not None and self.n > 6
        ns_done = False
        for _ in range(iters):
            R, p = self.fk_tcp(q, R_t, t_t)
            e = np.concatenate([p_target - p, _log_rot(R_target @ R.T)])
            pos_err, ang_err = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            converged = pos_err < pos_tol and ang_err < ang_tol
            if converged and (not use_ns or ns_done):
                break
            J = self.jac_tcp(q, R_t, t_t)
            Jw = W @ J
            ew = W @ e
            JJt = Jw @ Jw.T + damping * np.eye(6)
            dq = Jw.T @ np.linalg.solve(JJt, ew)
            if use_ns and not ns_done:
                # one null-space step per solve, ALSO when the TCP target is already met
                # (holding still) — otherwise the redundancy never moves while the arm rests
                N = np.eye(self.n) - Jw.T @ np.linalg.solve(JJt, Jw)
                dq = dq + k_ns * (N @ (np.asarray(attract, float) - q))
                ns_done = True
            m = float(np.abs(dq).max())
            if m > step_max:
                dq *= step_max / m
            q = np.clip(q + dq, self.lo, self.hi)
        R, p = self.fk_tcp(q, R_t, t_t)
        return q, float(np.linalg.norm(p_target - p)), float(np.linalg.norm(_log_rot(R_target @ R.T)))

    def ik_global(self, p_target, R_target, R_t=None, t_t=None, n_restarts=64, seed=0, **kw):
        """Random-restart IK for a cold start (tests, first pose). Returns (q, ok)."""
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(n_restarts):
            q0 = rng.uniform(self.lo, self.hi)
            q, pe, ae = self.ik(q0, p_target, R_target, R_t, t_t, iters=80, **kw)
            if best is None or pe + 0.1 * ae < best[1] + 0.1 * best[2]:
                best = (q, pe, ae)
            if pe < 1e-4 and ae < 1e-3:
                return q, True
        return best[0], False


class NeroUrdfModel:
    """The repo's URDF kinematics (nero_kinematics + level_path), as before."""

    name = "nero"

    def __init__(self):
        for d in (os.path.join(_SRC, "orientation_constrained_nero_ctrl"),):
            if d not in sys.path:
                sys.path.insert(0, d)
        import nero_kinematics as nk  # noqa: WPS433
        import level_path as lp  # noqa: WPS433
        self.nk, self.lp = nk, lp
        self.n = 7
        self.lo, self.hi = nk.JOINT_LIMITS[:, 0].copy(), nk.JOINT_LIMITS[:, 1].copy()

    def fk_tcp(self, q, R_t=None, t_t=None):
        if R_t is None:
            R_t, t_t = np.eye(3), np.zeros(3)
        R, p, _, _ = self.lp.fk_tcp(np.asarray(q, float)[None], R_t, t_t)
        return R[0], p[0]

    def ik(self, q0, p_target, R_target, R_t=None, t_t=None, iters=15, pos_tol=5e-4, ang_tol=1.5e-3,
           k_ns=0.0, attract=None, up=None, **_):
        lp = self.lp
        if R_t is None:
            R_t, t_t = np.eye(3), np.zeros(3)
        lp.CANCEL.clear()
        q, pos_err, _, _ = lp.solve_pose(
            np.asarray(q0, float)[None], np.asarray(p_target, float)[None], np.asarray(R_target, float),
            w_yaw=1.0, u=lp.UP if up is None else up, iters=iters, pos_tol=pos_tol, ang_tol=ang_tol,
            k_ns=k_ns, R_t=R_t, t_t=t_t, attract=attract)
        q = q[0]
        R, _ = self.fk_tcp(q, R_t, t_t)
        _, ang = lp._log_rot(np.asarray(R_target) @ R.T)
        return q, float(pos_err[0]), float(ang)


def nero_control_available():
    """True when the nero-control repo (level_path / nero_kinematics) is importable."""
    for d in (os.path.join(_SRC, "orientation_constrained_nero_ctrl"),):
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        import level_path  # noqa: F401, WPS433
        import nero_kinematics  # noqa: F401, WPS433
    except ImportError:
        return False
    return True


def get_model(arm):
    """Nero: the repo's URDF model when nero-control is dropped in next to src/,
    otherwise the MDH model built from pyAgxArm's own table (same flange frame as
    the controller's fk / get_flange_pose). Piper family: always MDH."""
    arm = (arm or "nero").lower()
    if arm == "nero":
        return NeroUrdfModel() if nero_control_available() else MdhModel("nero")
    return MdhModel(arm)


# ----------------------------------------------------------------------------
PIPER_FW = {"default": "DEFAULT", "v183": "V183", "v188": "V188", "v189": "V189"}
NERO_FW = {"default": "DEFAULT", "v111": "V111", "v112": "V112", "v120": "V120", "v121": "V121"}

# pyAgxArm Nero ctrl_mode codes (get_arm_status().msg.ctrl_mode)
NERO_CTRL_MODE = {0: "STANDBY", 1: "CAN", 2: "TEACHING", 3: "ETHERNET", 4: "WIFI", 5: "REMOTE",
                  6: "LINKAGE_TEACHING_INPUT", 7: "OFFLINE_TRAJ", 8: "TCP"}


def _enum_code(v):
    """pyAgxArm wraps status fields in enums (`LINKAGE_TEACHING_INPUT_MODE(0x6)`); get the int."""
    for attr in ("value", "code"):
        if hasattr(v, attr):
            try:
                return int(getattr(v, attr))
            except (TypeError, ValueError):
                pass
    try:
        return int(v)
    except (TypeError, ValueError):
        m = __import__("re").search(r"0x([0-9a-fA-F]+)", str(v))
        return int(m.group(1), 16) if m else -1


def nero_status(robot):
    """dict(ctrl_mode=str, arm_status=str, enabled=[bool]*7, fw=str) — read-only."""
    st = robot.get_arm_status()
    en = robot.get_joints_enable_status_list()
    out = dict(ctrl_mode="?", arm_status="?", enabled=list(en) if en is not None else None)
    if st is not None:
        m = st.msg
        code = _enum_code(m.ctrl_mode)
        out["ctrl_mode"] = NERO_CTRL_MODE.get(code, str(m.ctrl_mode))
        out["ctrl_mode_code"] = code
        out["arm_status"] = str(m.arm_status)
        out["motion_status"] = str(m.motion_status)
    return out


def nero_drag_enter(robot, log=print):
    """Zero-force drag (gravity-compensated 'leader arm' mode): the only hand-guiding
    mode pyAgxArm exposes on Nero fw >= 1.12. Stop streaming move_j before calling."""
    robot.set_leader_mode()
    time.sleep(0.3)
    st = nero_status(robot)
    log(f"[nero] drag mode requested: ctrl_mode {st['ctrl_mode']}, enabled {st['enabled']}, fps {robot.get_fps():.0f}")
    return st


def nero_drag_exit(robot, speed_percent=100, stream="move_j", log=print):
    """Back to CAN position control: follower mode, enable (holds the current pose), speed, motion mode."""
    robot.set_follower_mode()
    time.sleep(0.3)
    t_end = time.monotonic() + 6.0
    ok = False
    while time.monotonic() < t_end:
        try:
            ok = bool(robot.enable())
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            break
        time.sleep(0.1)
    robot.set_speed_percent(speed_percent)
    try:
        robot.set_motion_mode("js" if stream == "move_js" else "j")
        robot.set_auto_set_motion_mode_enabled(False)
    except Exception:  # noqa: BLE001
        pass
    st = nero_status(robot)
    log(f"[nero] back to CAN control: enabled {ok}, ctrl_mode {st['ctrl_mode']}, fps {robot.get_fps():.0f}")
    return ok


def connect_nero(can="can0", fw="auto", speed_percent=100, stream="move_j", log=print):
    """pyAgxArm Nero driver: firmware auto-detect, leave linkage/teaching mode,
    enable (brakes release), speed, motion mode fixed. Returns the robot.

    fw: "auto" reads the controller's version and picks the matching pyAgxArm
    profile (1.12 -> v112); or one of NERO_FW explicitly.
    """
    import time  # noqa: WPS433
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, NeroFW, ArmModel, resolve_firmware_profile  # noqa: WPS433

    def make(profile):
        cfg = create_agx_arm_config(robot="nero", firmeware_version=profile, interface="socketcan", channel=can)
        r = AgxArmFactory.create_arm(cfg)
        r.connect()
        time.sleep(0.5)
        if not r.is_ok():
            raise SystemExit(f"nero on {can}: no CAN traffic (ip link set {can} up type can bitrate 1000000? "
                             "power? cable?)")
        return r

    profile = getattr(NeroFW, NERO_FW.get(fw, "DEFAULT"))
    robot = make(profile)
    fw_str = None
    try:
        info = robot.get_firmware()
        fw_str = (info or {}).get("software_version")
    except Exception:  # noqa: BLE001
        pass
    if fw == "auto" and fw_str:
        try:
            detected = resolve_firmware_profile(ArmModel.NERO, fw_str)
        except Exception:  # noqa: BLE001
            detected = profile
        if detected != profile:
            try:
                robot.disconnect()
            except Exception:  # noqa: BLE001
                pass
            robot = make(detected)
            profile = detected

    st = nero_status(robot)
    if st["ctrl_mode"] in ("TEACHING", "LINKAGE_TEACHING_INPUT", "STANDBY", "REMOTE", "OFFLINE_TRAJ"):
        log(f"[nero] ctrl_mode {st['ctrl_mode']} -> switching to normal CAN control mode")
        robot.set_normal_mode()
        time.sleep(0.3)
        robot.reset()
        time.sleep(0.3)
    robot._nero_info = dict(can=can, fw=fw_str or "?", profile=profile)   # for nero_enable's log line
    return nero_enable(robot, speed_percent, stream, log)


def nero_enable(robot, speed_percent=100, stream="move_j", log=print):
    """Enable the motors (brakes release), set speed + motion mode."""
    info = getattr(robot, "_nero_info", dict(can="?", fw="?", profile="?"))
    can, fw_str, profile = info["can"], info["fw"], info["profile"]
    t_end = time.monotonic() + 6.0
    ok = False
    while time.monotonic() < t_end:
        try:
            ok = bool(robot.enable())
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            break
        time.sleep(0.1)
    if not ok:
        st = nero_status(robot)
        raise SystemExit(f"nero: could not enable the motors ({st['ctrl_mode']}, {st['arm_status']}, "
                         f"enabled {st['enabled']}) — e-stop released? power?")
    robot.set_speed_percent(speed_percent)
    try:
        robot.set_motion_mode("js" if stream == "move_js" else "j")
        robot.set_auto_set_motion_mode_enabled(False)
    except Exception:  # noqa: BLE001
        pass
    ja = robot.get_joint_angles()
    st = nero_status(robot)
    log(f"[nero] enabled on {can}, fw {fw_str or '?'} ({profile}), fps {robot.get_fps():.0f}, "
        f"{st['ctrl_mode']} / {st['arm_status']}, joints "
        f"{np.round(np.degrees(ja.msg), 1) if ja is not None else '?'} deg, stream={stream}")
    return robot


def connect_piper(can="can0", fw="default", arm="piper", speed_percent=100, stream="move_j", log=print):
    """pyAgxArm Piper driver, enabled, speed set, motion mode fixed."""
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, PiperFW  # noqa: WPS433
    cfg = create_agx_arm_config(robot=arm, firmeware_version=getattr(PiperFW, PIPER_FW.get(fw, "DEFAULT")),
                                interface="socketcan", channel=can)
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    import time  # noqa: WPS433
    time.sleep(0.5)
    if not robot.is_ok():
        raise SystemExit(f"{arm} on {can}: no CAN traffic (can_activate.sh? power? cable?)")
    robot.enable()
    t_end = time.monotonic() + 5.0
    while time.monotonic() < t_end:
        st = robot.get_joints_enable_status_list()
        if st is not None and all(st.msg if hasattr(st, "msg") else st):
            break
        time.sleep(0.1)
    robot.set_speed_percent(speed_percent)
    try:
        robot.set_motion_mode("js" if stream == "move_js" else "j")
        robot.set_auto_set_motion_mode_enabled(False)
    except Exception:  # noqa: BLE001
        pass
    ja = robot.get_joint_angles()
    log(f"[{arm}] connected on {can}, fps {robot.get_fps()}, joints "
        f"{np.round(np.degrees(ja.msg), 1) if ja is not None else '?'} deg, stream={stream}")
    return robot
