#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NeroStreamer — one place that turns a TCP target into a streamed `move_j`.

Works with any arm_models model (Nero 7-DoF: URDF model when nero-control is
present, otherwise the MDH model) over the pyAgxArm API.

Everything that moves the Nero from the PC goes through this class:
  * `track(p, R)`      one control cycle: warm-started DLS IK from the last
                       command, feasibility guards, stream the joints.
  * `move_line(...)`   straight-line TCP move (minimum-jerk timing), streamed.
  * `goto_joints(...)` joint-space move (minimum-jerk), streamed.
  * `move_tool(...)`   relative move expressed in the TOOL frame.
  * `hold(...)`        keep streaming the last target (settle / wait).
The teleop, the IMU leveling loop and the pick-and-place demo all build on it,
so they share the same guards and the same action definition (absolute TCP
pose + the joints that were streamed).

Nero has no ServoJ: the SDK's `move_j` (position-velocity mode) smooths
consecutive targets and each call overwrites the previous one, so streaming it
at a steady 100 Hz with speed 100 % is the servo path. `stream="move_js"`
switches to the MIT pass-through (no smoothing, lower stiffness).

Guards (all on the PC, before anything reaches the arm):
  * IK must converge to pos_tol / ang_tol and stay inside joint limits,
  * the joint step per cycle must stay below dq_step_max (branch-flip guard),
  * an optional workspace box clamps the TCP position,
  * a persistent |q_meas − q_cmd| above track_err_max re-syncs the target to
    the measured pose (collision / stall).
When a target is rejected the previous feasible target is kept, so the target
can never run away from the arm.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _d in (os.path.join(_SRC, "orientation_constrained_nero_ctrl"),
           os.path.join(_SRC, "nero_ctrl")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import arm_models  # noqa: E402

UP_NERO = np.array([1.0, 0.0, 0.0])      # world up for the sideways-mounted Nero (base +X)


# ----------------------------------------------------------------------------
# rotation helpers
# ----------------------------------------------------------------------------
def orthonormalize(R):
    u, _, vt = np.linalg.svd(R)
    R2 = u @ vt
    if np.linalg.det(R2) < 0:
        u[:, -1] *= -1
        R2 = u @ vt
    return R2


def rpy_of(R):
    """URDF convention R = Rz(yaw) Ry(pitch) Rx(roll) -> (roll, pitch, yaw)."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) < 1e-9:
        return 0.0, pitch, math.atan2(-R[0, 1], R[1, 1])
    return (math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0]))


def log_rot(R):
    """Rotation matrix -> rotation vector (axis * angle)."""
    return arm_models._log_rot(np.asarray(R, float))


def exp_rot(w):
    """Rotation vector -> rotation matrix (Rodrigues)."""
    w = np.asarray(w, float)
    n = float(np.linalg.norm(w))
    if n < 1e-12:
        return np.eye(3)
    k = w / n
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(n) * K + (1.0 - math.cos(n)) * (K @ K)


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T):
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def min_jerk(s):
    """Minimum-jerk profile 0->1 for s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# ----------------------------------------------------------------------------
@dataclass
class StreamConfig:
    rate_hz: float = 100.0
    stream: str = "move_j"            # or "move_js"
    speed_percent: int = 100
    pos_tol: float = 1.0e-3
    ang_tol: float = 3.0e-3
    ik_iters: int = 15
    ns_rate: float = 0.05             # rad/s null-space drift toward mid-range (0 = off)
    dq_step_max: float = 0.03         # rad per cycle
    track_err_max: float = 0.30       # rad
    track_err_time: float = 0.3       # s
    up: np.ndarray = field(default_factory=lambda: UP_NERO.copy())
    tcp_xyz: tuple = (0.0, 0.0, 0.0)
    tcp_rpy: tuple = (0.0, 0.0, 0.0)
    box_min: np.ndarray | None = None
    box_max: np.ndarray | None = None


class NeroStreamer:
    def __init__(self, robot, cfg: StreamConfig, log=print, model=None):
        self.robot, self.cfg, self.log = robot, cfg, log
        self.model = model if model is not None else arm_models.NeroUrdfModel()
        self.n = self.model.n
        self.dt = 1.0 / cfg.rate_hz
        self.R_t, self.t_t = arm_models.tcp_transform(cfg.tcp_xyz, cfg.tcp_rpy)
        self.up = np.asarray(cfg.up, float) / np.linalg.norm(cfg.up)
        self.lo, self.hi = self.model.lo, self.model.hi
        self.q_mid = 0.5 * (self.lo + self.hi)
        # 7-DoF redundancy: the null-space drifts toward q_pref (default: mid-range). The
        # teleop can replace it with a taught posture (key n) and nudge the elbow (keys , .).
        self.q_pref = self.q_mid.copy()
        self._nudge_v = np.zeros(self.n)        # rad/s added to the attractor while the nudge is active
        self._nudge_until = 0.0
        self._send = robot.move_js if cfg.stream == "move_js" else robot.move_j
        self.n_ik_fail = 0
        self.n_soft = 0
        self.n_sent = 0
        self.q_enc = None              # raw encoder angles
        self.last_reject = ""
        self._err_since = None
        self.on_resync = None          # callback() after a tracking-fault resync
        # software E-stop (2026-12-18, the arm has no hardware button): set from ANY thread (panel link);
        # the streaming thread notices it within one cycle, holds the arm where it IS (measured joints)
        # and refuses every move until estop_release() — see estop_active()
        self.estop = threading.Event()
        self._estop_frozen = False
        # optional orientation filter applied to every target before IK:
        #   R_cmd = R_filter(R_target, v_lin, v_ang, dt)   (IMU leveling plugs in here)
        self.R_filter = None
        self.resync()

    # ---- state -------------------------------------------------------------
    def read_q(self):
        """Encoder joint angles (also kept in q_enc)."""
        ja = self.robot.get_joint_angles()
        if ja is None:
            return None
        q = np.asarray(ja.msg, float)
        self.q_enc = q.copy()
        return q

    def fk(self, q):
        return self.model.fk_tcp(np.asarray(q, float), self.R_t, self.t_t)

    def resync(self):
        """Target := measured pose (start-up, and after a tracking fault)."""
        q = None
        t_end = time.monotonic() + 3.0
        while q is None and time.monotonic() < t_end:
            q = self.read_q()
            if q is None:
                time.sleep(0.02)
        if q is None:
            raise SystemExit("no joint feedback from the arm")
        self.q_cmd = q.copy()
        self.q_meas = q.copy()
        self.R, self.p = self.fk(q)
        self.R_sent = self.R.copy()
        self._err_since = None
        if self.on_resync:                 # e.g. the teleop folds/resets its IMU correction (else it is applied twice)
            self.on_resync()

    def update_measurement(self, t_now=None):
        q = self.read_q()
        if q is not None:
            self.q_meas = q
        t_now = time.monotonic() if t_now is None else t_now
        err = float(np.abs(self.q_meas - self.q_cmd).max())
        if err > self.cfg.track_err_max:
            if self._err_since is None:
                self._err_since = t_now
            elif t_now - self._err_since > self.cfg.track_err_time:
                self.log(f"[stream] tracking error {err:.2f} rad for "
                         f"{self.cfg.track_err_time:.1f} s (collision / stall?) — re-syncing")
                self.resync()
                return False
        else:
            self._err_since = None
        return True

    def solve(self, p_new, R_new):
        """IK for (p_new, R_new) from the last command. Returns (q, ok, reason)."""
        cfg = self.cfg
        if cfg.box_min is not None:
            p_new = np.clip(p_new, cfg.box_min, cfg.box_max)
        R_new = orthonormalize(R_new)
        # bounded null-space drift (7-DoF): the attractor sits ns_rate*dt from q_cmd toward
        # q_pref, plus an explicit nudge (elbow keys) while one is active
        nudging = time.monotonic() < self._nudge_until
        if nudging:
            # project the nudge direction onto the null space here and normalise it, so the
            # elbow really swings at the requested rate (the IK's own projection would shrink
            # it by |N d|^2); the preference drift is paused while nudging
            J = self.model.jac_tcp(self.q_cmd, self.R_t, self.t_t)
            W = np.diag([1.0, 1.0, 1.0, 0.3, 0.3, 0.3])
            Jw = W @ J
            N = np.eye(self.n) - Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-3 * np.eye(6), Jw)
            nd = N @ self._nudge_v
            nn = float(np.linalg.norm(nd))
            rate = float(np.linalg.norm(self._nudge_v))
            attract = self.q_cmd + (nd / nn * rate * self.dt if nn > 0.05 else 0.0)
        else:
            attract = self.q_cmd + np.clip(self.q_pref - self.q_cmd,
                                           -cfg.ns_rate * self.dt, cfg.ns_rate * self.dt)
        use_ns = (cfg.ns_rate > 0 or nudging) and self.n > 6
        q_sol, pos_err, ang_err = self.model.ik(
            self.q_cmd, p_new, R_new, self.R_t, self.t_t, iters=cfg.ik_iters,
            pos_tol=cfg.pos_tol * 0.5, ang_tol=cfg.ang_tol * 0.5,
            k_ns=1.0 if use_ns else 0.0, attract=attract, up=self.up)
        if use_ns and (pos_err > cfg.pos_tol or ang_err > cfg.ang_tol):
            # the null-space step ate the iterations: solve again without it (never reject because of the elbow drift)
            q_sol, pos_err, ang_err = self.model.ik(
                self.q_cmd, p_new, R_new, self.R_t, self.t_t, iters=cfg.ik_iters,
                pos_tol=cfg.pos_tol * 0.5, ang_tol=cfg.ang_tol * 0.5, k_ns=0.0, up=self.up)
        step = float(np.abs(q_sol - self.q_cmd).max())
        if step > cfg.dq_step_max:
            return q_sol, False, f"joint step {step:.3f} rad"
        if pos_err > cfg.pos_tol:
            return q_sol, False, f"pos {pos_err*1e3:.1f} mm"
        if ang_err > cfg.ang_tol:
            return q_sol, False, f"ang {math.degrees(ang_err):.2f} deg"
        return q_sol, True, ""

    def nudge_null(self, dq_dir, rate=0.4, seconds=0.25):
        """Move along the null space (TCP stays put): add `rate` rad/s in the
        direction dq_dir (joint-space, e.g. +joint 3 for the elbow swivel) for
        `seconds`. Only the component that does not move the TCP is realised."""
        d = np.asarray(dq_dir, float)
        n = np.linalg.norm(d)
        if n < 1e-9:
            return
        self._nudge_v = d / n * rate
        self._nudge_until = time.monotonic() + seconds

    def set_pref(self, q=None):
        """Null-space preference posture (None → mid-range)."""
        self.q_pref = self.q_mid.copy() if q is None else np.clip(np.asarray(q, float), self.lo, self.hi)

    def track(self, p_new, R_new):
        """Solve, accept or reject, stream. Returns True if the target was taken.
        (p, R) is the target; R_sent is what went to the arm after R_filter."""
        if self.estop_active():
            self.send()
            return False
        p_new = np.asarray(p_new, float)
        R_new = orthonormalize(np.asarray(R_new, float))
        if self.cfg.box_min is not None:
            p_new = np.clip(p_new, self.cfg.box_min, self.cfg.box_max)
        R_cmd = R_new
        if self.R_filter is not None:
            v_lin = float(np.linalg.norm(p_new - self.p)) / self.dt
            v_ang = float(np.linalg.norm(log_rot(R_new @ self.R.T))) / self.dt
            R_cmd = orthonormalize(self.R_filter(R_new, v_lin, v_ang, self.dt))
        q_sol, ok, why = self.solve(p_new, R_cmd)
        if ok:
            self.p, self.R, self.R_sent, self.q_cmd = p_new, R_new, R_cmd, q_sol
        else:
            self.n_ik_fail += 1
            self.last_reject = why
        self.send()
        return ok

    def send(self):
        self._send(self.q_cmd.tolist())
        self.n_sent += 1

    def send_joints(self, q):
        """Stream a joint target directly (joint-space moves). Updates p, R."""
        if self.estop_active():
            self.send()
            return
        q = np.clip(np.asarray(q, float), self.lo, self.hi)
        self.q_cmd = q
        self.R, self.p = self.fk(q)
        self.R_sent = self.R.copy()
        self.send()

    # ---- blocking motion primitives (each streams at the loop rate) --------
    def _loop(self, duration, fn, abort=None, max_fail=25):
        """Call fn(s) with s in [0,1] at the loop rate for `duration` seconds.
        A waypoint the IK rejects (near a joint limit the solver misses the
        tolerance now and then — the puck survives that because the next cycle
        simply tries again) is retried on the following cycles; the move only
        fails after `max_fail` consecutive rejections (0.25 s), or when the
        final waypoint cannot be reached within that many retries."""
        n = max(int(math.ceil(duration / self.dt)), 1)
        t0 = time.perf_counter()
        fails = 0
        i = 1
        while i <= n:
            if self.estop_active():
                self.send()
                return False
            if abort is not None and abort():
                return False
            if fn(i / n):
                fails = 0
                i += 1
            else:
                fails += 1
                self.send()                              # keep streaming the last accepted target
                if fails > max_fail:
                    return False
                if i < n:
                    i += 1                               # skip this waypoint, the next one is a hair further
            self.update_measurement()
            t_next = t0 + i * self.dt
            dt_sleep = t_next - time.perf_counter()
            if dt_sleep > 0:
                time.sleep(dt_sleep)
        return True

    def move_line(self, p1, R1, v=0.05, w=0.3, abort=None, a=None, alpha=None):
        """Straight TCP line from the current target to (p1, R1).
        v [m/s], w [rad/s] are peak speeds (min-jerk profile). a [m/s^2] / alpha [rad/s^2]
        (optional) cap the peak acceleration too: without them the duration shrinks with the
        distance, so a 1 mm move takes ~0.05 s (2.6 m/s^2) — a jolt. Returns True if
        every waypoint was accepted."""
        p0, R0 = self.p.copy(), self.R.copy()
        p1 = np.asarray(p1, float)
        R1 = orthonormalize(np.asarray(R1, float))
        rv = log_rot(R1 @ R0.T)
        dist, ang = float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(rv))
        if dist < 1e-6 and ang < 1e-6:
            return True
        # min-jerk peak velocity = 1.875 * mean
        T = max(1.875 * dist / max(v, 1e-6), 1.875 * ang / max(w, 1e-6), 2 * self.dt)
        # min-jerk peak acceleration = 5.7735 * distance / T^2
        if a:
            T = max(T, math.sqrt(5.7735 * dist / a))
        if alpha:
            T = max(T, math.sqrt(5.7735 * ang / alpha))

        def fn(s):
            k = min_jerk(s)
            return self.track(p0 + k * (p1 - p0), exp_rot(k * rv) @ R0)

        ok = self._loop(T, fn, abort)
        if not ok:
            self.log(f"[stream] move_line stopped: {self.last_reject}")
        return ok

    def move_tool(self, dp_tool=(0, 0, 0), drot_tool=(0, 0, 0), v=0.05, w=0.3, abort=None, a=None, alpha=None):
        """Relative move expressed in the TOOL frame: translate by dp_tool and
        rotate by rotation vector drot_tool (both in the current tool axes)."""
        dp_tool = np.asarray(dp_tool, float)
        drot_tool = np.asarray(drot_tool, float)
        p1 = self.p + self.R @ dp_tool
        R1 = self.R @ exp_rot(drot_tool)
        return self.move_line(p1, R1, v, w, abort, a=a, alpha=alpha)

    def goto_joints(self, q1, qdot=0.5, abort=None):
        """Joint-space move (min-jerk) from the current command to q1."""
        q0 = self.q_cmd.copy()
        q1 = np.clip(np.asarray(q1, float), self.lo, self.hi)
        dq = q1 - q0
        T = max(1.875 * float(np.abs(dq).max()) / max(qdot, 1e-6), 2 * self.dt)

        def fn(s):
            self.send_joints(q0 + min_jerk(s) * dq)
            return True

        return self._loop(T, fn, abort)

    def follow_joint_path(self, q_path, t_path, speedup=3.0, qdot_max=1.2, abort=None, log=None, rot_corr=None):
        """Replay a recorded joint trajectory (N x n joints, N times [s]) `speedup`
        times faster, capped so no joint exceeds qdot_max [rad/s]. First a short
        min-jerk move to the path start, then linear interpolation in time.
        rot_corr(R, p, dt) → R_cmd (e.g. IMU leveling): the path is tilted onto R_cmd with one
        damped differential-IK step from the recorded joints (TCP position kept, elbow stays on the path).
        Returns (ok, effective_speedup)."""
        q_path = np.asarray(q_path, float)
        t_path = np.asarray(t_path, float) - float(t_path[0])
        if len(q_path) < 2 or t_path[-1] <= 0:
            return self.goto_joints(q_path[-1] if len(q_path) else self.q_cmd), speedup
        # joint speed of the recording → cap the speed-up
        dq = np.abs(np.diff(q_path, axis=0)).max(axis=1)
        dt_rec = np.maximum(np.diff(t_path), 1e-3)
        v_rec = float(np.max(dq / dt_rec))
        eff = min(speedup, qdot_max / v_rec) if v_rec > 1e-6 else speedup
        if eff < speedup and log:
            log(f"[path] speed-up limited to x{eff:.1f} (joint speed cap {qdot_max:.1f} rad/s)")
        if float(np.abs(q_path[0] - self.q_cmd).max()) > math.radians(1.0):
            if not self.goto_joints(q_path[0], qdot=0.5, abort=abort):
                return False, eff
        T = float(t_path[-1]) / eff

        def fn(s):
            t = s * t_path[-1]
            q = np.array([np.interp(t, t_path, q_path[:, j]) for j in range(q_path.shape[1])])
            if rot_corr is not None:
                q = self._tilt_joints(q, rot_corr)
            self.send_joints(q)
            return True

        ok = self._loop(T, fn, abort)
        self.R, self.p = self.fk(self.q_cmd)
        self.R_sent = self.R.copy()
        return ok, eff

    def _tilt_joints(self, q, rot_corr):
        """q of a recorded path → q whose TCP has the orientation rot_corr asks for, same position."""
        R, p = self.fk(q)
        R_cmd = rot_corr(R, p, self.dt)
        w = log_rot(R_cmd @ R.T)
        if float(np.linalg.norm(w)) < 1e-5:
            return q
        J = self.model.jac_tcp(q, self.R_t, self.t_t)
        err = np.concatenate([np.zeros(3), w])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        return q + dq

    def hold(self, seconds=0.3, tol=0.01):
        """Keep streaming the current target until the arm settles (or timeout).
        Returns the final |q_meas - q_cmd|."""
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.estop_active()                      # freezes the command if the E-stop came in meanwhile
            self.send()
            self.update_measurement()
            if np.abs(self.q_meas - self.q_cmd).max() < tol and seconds > 0.1:
                pass
            time.sleep(self.dt)
        return float(np.abs(self.q_meas - self.q_cmd).max())

    def ik_near(self, q_seed, p, R):
        """IK for the TCP pose (p, R) started from q_seed (keeps q_seed's elbow / redundancy).
        → q, or None if it does not converge."""
        cfg = self.cfg
        q, pe, ae = self.model.ik(np.asarray(q_seed, float), np.asarray(p, float), orthonormalize(np.asarray(R, float)),
                                  self.R_t, self.t_t, iters=max(cfg.ik_iters, 60), pos_tol=cfg.pos_tol * 0.5,
                                  ang_tol=cfg.ang_tol * 0.5, k_ns=0.0, up=self.up)
        if pe > cfg.pos_tol or ae > cfg.ang_tol or np.any(q < self.lo) or np.any(q > self.hi):
            return None
        return q

    def follow_pose_path(self, q_path, t_path, warp=None, rot_corr=None, abort=None, log=None, ns_rate=0.3):
        """Follow the TOOL path of a recorded joint trajectory with the arm's CURRENT elbow (7-DoF): at
        every cycle the recorded joints (interpolated in time) give a TCP pose through the FK, warp(p, R)
        may shift it (end fitting), rot_corr(R, p, dt) may tilt it (IMU), and track() solves it from
        where the arm is — like driving that route with the puck. Used when the arm holds the tool with
        another elbow than the recording (a joint replay would first swing the arm across). The
        streamer's own R_filter is off meanwhile (rot_corr is the one orientation filter here).
        ns_rate: meanwhile the null space pulls the elbow toward the RECORDED joints at this rate [rad/s];
        None = leave the redundancy alone (the usual slow drift only) — used inside the rack zone
        (the redundancy can change branch while the tool moves, not while it stands), so the arm's body
        comes back to the taught posture along the way. → ok."""
        q_path = np.asarray(q_path, float)
        t_path = np.asarray(t_path, float) - float(t_path[0])
        T = max(float(t_path[-1]), self.dt)
        saved, self.R_filter = self.R_filter, None
        saved_pref, saved_ns = self.q_pref.copy(), self.cfg.ns_rate
        if ns_rate is not None:
            self.cfg.ns_rate = max(saved_ns, ns_rate)

        def fn(s):
            t = s * t_path[-1]
            q = np.array([np.interp(t, t_path, q_path[:, j]) for j in range(q_path.shape[1])])
            if ns_rate is not None:
                self.q_pref = np.clip(q, self.lo, self.hi)
            R, p = self.fk(q)
            if warp is not None:
                p, R = warp(p, R)
            if rot_corr is not None:
                R = rot_corr(R, p, self.dt)
            return self.track(p, R)

        try:
            ok = self._loop(T, fn, abort)
        finally:
            self.R_filter = saved
            self.q_pref, self.cfg.ns_rate = saved_pref, saved_ns
        if not ok and log:
            log(f"[path] tool-path replay stopped: {self.last_reject}")
        return ok

    def estop_active(self):
        """Streaming thread: True while the E-stop is latched. The first call after it was set
        freezes the command at the MEASURED joints (where the arm is now, not where the move was
        heading) so the arm brakes and stays; every move primitive and track() then refuse."""
        if not self.estop.is_set():
            return False
        if not self._estop_frozen:
            self._estop_frozen = True
            self.q_cmd = np.clip(np.asarray(self.q_meas, float).copy(), self.lo, self.hi)
            self.R, self.p = self.fk(self.q_cmd)
            self.R_sent = self.R.copy()
            self.log("[stream] E-STOP: move aborted, arm held where it is")
        self.last_reject = "E-STOP"
        return True

    def estop_release(self):
        """Streaming thread: unlatch; the target restarts from the measured pose (no jump)."""
        self.estop.clear()
        self._estop_frozen = False
        self.last_reject = ""
        self.resync()

    def settle(self, min_s=0.2, max_s=1.5, still_rad=4e-4, still_s=0.15):
        """Keep streaming the current target until the MEASURED joints stop moving: no joint
        changed more than still_rad over the last still_s (at least min_s, at most max_s).
        Judged on the motion, not on |q_meas - q_cmd| (a steady gravity offset never vanishes).
        Returns (seconds waited, settled?)."""
        t0 = time.perf_counter()
        hist = []                                    # (t, q_meas)
        while True:
            if self.estop_active():
                self.send()
                return time.perf_counter() - t0, False
            self.send()
            self.update_measurement()
            now = time.perf_counter()
            hist.append((now, np.asarray(self.q_meas, float).copy()))
            while hist and now - hist[0][0] > still_s:
                hist.pop(0)
            el = now - t0
            if el >= min_s and el >= still_s and len(hist) > 1:
                qs = np.array([q for _, q in hist])
                if float((qs.max(axis=0) - qs.min(axis=0)).max()) < still_rad:
                    return el, True
            if el >= max_s:
                return el, False
            time.sleep(self.dt)

    def ramp_down(self, n=20):
        for _ in range(n):
            self.send()
            time.sleep(self.dt)


# ----------------------------------------------------------------------------
# simulated arm for tests: follows commands with a lag AND a joint offset
# (backlash / sag), so the *actual* pose differs from FK of the command
# ----------------------------------------------------------------------------
class FakeRobot:
    joint_nums = 7          # overwritten from len(q0)

    class _Msg:
        def __init__(self, v):
            self.msg = v

    def __init__(self, q0, lag=0.08, fixed_dt=None, joint_offset=None):
        self.q = np.asarray(q0, float).copy()      # what the encoders report
        self.joint_nums = len(self.q)
        self.q_cmd = self.q.copy()
        self.lag = lag
        self.fixed_dt = fixed_dt
        self.t_last = time.monotonic()
        self.offset = np.zeros(len(self.q)) if joint_offset is None else np.asarray(joint_offset, float)[:len(self.q)]
        self.n_cmds = 0

    def get_joint_angles(self):
        now = time.monotonic()
        dt = self.fixed_dt if self.fixed_dt is not None else now - self.t_last
        self.t_last = now
        a = 1.0 - math.exp(-dt / self.lag)
        self.q = self.q + a * (self.q_cmd - self.q)
        return self._Msg(self.q.tolist())

    def q_actual(self):
        """Where the links really are: encoder reading + hidden offset."""
        return self.q + self.offset

    def move_j(self, joints):
        self.q_cmd = np.asarray(joints, float)
        self.n_cmds += 1

    move_js = move_j

    def set_speed_percent(self, p):
        pass

    def enable(self):
        return True
