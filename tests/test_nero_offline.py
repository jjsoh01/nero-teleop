"""Offline checks for the Nero (7-DoF) path WITHOUT the nero-control repo:
arm_models.MdhModel("nero") (pyAgxArm MDH table), nero defaults (up = base +X).

    python3 tests/test_nero_offline.py
"""
import math
import os
import types
import copy
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for d in ("teleop", "demo"):
    sys.path.insert(0, os.path.join(SRC, d))

import arm_models as am  # noqa: E402
import wt901c  # noqa: E402
import stations as stn  # noqa: E402
import visual_align as va  # noqa: E402
import vision_d405 as vd  # noqa: E402
import run_demo  # noqa: E402
import spacemouse_teleop as smt  # noqa: E402
from setup_store import Setup  # noqa: E402
from nero_stream import NeroStreamer, StreamConfig, FakeRobot, make_T, inv_T, log_rot, exp_rot  # noqa: E402

MODEL = am.MdhModel("nero")
SETUP = Setup(path="/tmp/nero_setup_test.json", arm="nero")
M = SETUP.M
T_TOOL_CAM = SETUP.T_tool_cam
UP = SETUP.up
A_UP_TOOL = M @ np.array([0.0, 0.0, 1.0])
R_DOWN = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])      # level: tool -x (container up) = base +X = UP
OFFSET = np.array([0.0, 0.010, -0.012, 0.0, 0.015, 0.008, 0.006])   # hidden sag/backlash [rad]
P0 = [-0.30, 0.0, 0.40]                                              # reachable level pose, joints mid-range


def scfg():
    return StreamConfig(up=UP.copy())


def q_at(p):
    q, ok = MODEL.ik_global(np.asarray(p, float), R_DOWN, n_restarts=32)
    assert ok, f"unreachable {p}"
    return q


def true_T(s, robot):
    R, p = s.fk(robot.q_actual())
    return make_T(R, p)


def true_tilt_deg(s, robot):
    R = true_T(s, robot)[:3, :3]
    return math.degrees(math.acos(min(1.0, float((R @ A_UP_TOOL) @ UP))))


class ScriptedMouse:
    def __init__(self):
        self.axes = np.zeros(6)
        self.buttons = [0, 0]
        self.last_t = time.monotonic()

    def read(self):
        self.last_t = time.monotonic()
        return self.axes.copy(), list(self.buttons)

    def close(self):
        pass


def test_fk_ik():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(50):
        q = rng.uniform(MODEL.lo, MODEL.hi)
        R, p = MODEL.fk_flange(q)
        q2, pe, ae = MODEL.ik(q + rng.normal(0, 0.05, 7), p, R, iters=60)
        worst = max(worst, pe * 1e3)
    print(f"FK/IK  round trip from a 3° perturbed start: worst {worst:.3f} mm")
    assert worst < 1.0          # 7-DoF DLS from a 3° kick


def test_teleop():
    cfg = smt.TeleopConfig(M=M)
    c = scfg()
    robot = FakeRobot(q_at(P0), lag=0.05, fixed_dt=1.0 / c.rate_hz)
    s = NeroStreamer(robot, c, model=MODEL)
    mouse = ScriptedMouse()
    tele = smt.SpaceMouseTeleop(s, mouse, cfg, keys=None, hud=False)
    assert tele.locked
    dt = s.dt
    mouse.axes[:] = [0.6, 0.0, 0.0, 0.0, 0.0, 0.6]          # forward + twist
    p0, t_ik = tele.p.copy(), []
    for i in range(200):
        t0 = time.perf_counter()
        tele.step(dt, i * dt)
        t_ik.append(time.perf_counter() - t0)
    tilt, moved = tele._tilt(tele.R), np.linalg.norm(tele.p - p0)
    yaw = tele._yaw_deg()
    print(f"LOCK   moved {moved*1e3:.1f} mm, yaw {yaw:+.1f} deg, tilt {math.degrees(tilt):.4f} deg, "
          f"IK rejections {s.n_ik_fail}, step {np.mean(t_ik)*1e3:.2f} ms mean / {np.max(t_ik)*1e3:.2f} max")
    assert tilt < 1e-4 and moved > 0.05 and abs(yaw) > 5 and s.n_ik_fail == 0, (tilt, moved, yaw, s.n_ik_fail)
    fwd = tele.R @ (M @ np.array([1.0, 0, 0]))
    assert fwd @ (tele.v[:3] / np.linalg.norm(tele.v[:3])) > 0.99
    tele.toggle_lock()
    mouse.axes[:] = [0, 0, 0, 0, 0.7, 0]
    for i in range(100):
        tele.step(dt, 2 + i * dt)
    tilt_free = tele._tilt(tele.R)
    tele.toggle_lock()
    mouse.axes[:] = 0
    for i in range(150):
        tele.step(dt, 3 + i * dt)
    print(f"FREE   tilt {math.degrees(tilt_free):.1f} deg → LOCK re-level {math.degrees(tele._tilt(tele.R)):.4f} deg")
    assert tilt_free > math.radians(5) and tele._tilt(tele.R) < 1e-4


def test_leveling():
    c = scfg()
    robot = FakeRobot(q_at(P0), lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, c, model=MODEL)
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], np.eye(3), UP, noise_deg=0.05)
    ctrl = wt901c.LevelController(wt901c.ImuLevel(a_up_tool=A_UP_TOOL), gain=1.5)
    s.hold(0.5)
    tilt_open = true_tilt_deg(s, robot)
    s.R_filter = lambda R, v, w, dt: ctrl.update(imu.latest(), R, v, w, dt)
    R_t = s.R.copy()
    for _ in range(300):
        s.track(s.p, R_t)
        s.update_measurement()
        time.sleep(0.01)
    tilt_closed = true_tilt_deg(s, robot)
    print(f"LEVEL  true tilt {tilt_open:.2f} deg open-loop → {tilt_closed:.3f} deg with the IMU loop")
    assert tilt_open > 0.5 and tilt_closed < 0.1


def test_mount_fit_auto_up():
    """Setup says up = +X but the arm is really table-mounted (+Z): the k wizard
    must detect +Z from the tilt data, fit R_tool_imu, and the IMU loop must then
    level the tool against the TRUE gravity."""
    import calib_wizards as cw
    true_up = np.array([0.0, 0.0, 1.0])
    R_level_true = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])     # tool -x (A_UP_TOOL) → base +Z
    assert np.allclose(R_level_true @ A_UP_TOOL, true_up)
    c = StreamConfig(up=UP.copy())                                           # wrong belief: +X
    for p_try in ([-0.30, 0.0, 0.40], [0.30, 0.0, 0.35], [0.0, 0.30, 0.35], [-0.25, 0.15, 0.30],
                  [0.25, -0.15, 0.30], [0.0, -0.30, 0.40]):
        q0, ok = MODEL.ik_global(np.array(p_try), R_level_true, n_restarts=48)
        if ok:
            break
    assert ok, "no reachable level pose for the table-mount test"
    robot = FakeRobot(q0, lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, c, model=MODEL)
    R_ti = exp_rot(np.array([0.3, -0.5, 0.8]))                               # arbitrary IMU mounting
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], R_ti, true_up, noise_deg=0.1)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    msgs = []
    rms, info = cw.imu_mount_fit(s, imu, level, log=msgs.append, angle_deg=8.0, estimate_world_up=True)
    print(f"AUTOUP best {info['best']} (clear={info['clear']}) table " +
          " ".join(f"{k}:{v:.2f}" for k, v in sorted(info["table"].items(), key=lambda kv: kv[1])) +
          f"  refined {info['refined_off_deg']:.1f}° off")
    assert info["best"] == "+z" and info["clear"] and info["up_changed"]
    s.up = info["up"]
    rms = level.fit_mount([(R, u, s.up) for R, u in cw._last_pairs])
    mount_err = math.degrees(np.linalg.norm(log_rot(level.R_tool_imu @ R_ti.T)))
    print(f"AUTOUP mount fit rms {rms:.2f}°, R_tool_imu error {mount_err:.2f}° (FK sag leaks in, harmless)")
    assert mount_err < 5.0
    # level reference: pretend the tool rests flat (true orientation exactly level)
    ref_R = R_level_true
    ctrl = wt901c.LevelController(level, gain=1.5)
    level.u_ref_imu = (R_ti.T @ (ref_R.T @ true_up))                            # what the IMU sees when truly level
    s.R_filter = lambda R, v, w, dt: ctrl.update(imu.latest(), R, v, w, dt)
    R_t = s.R.copy()
    for _ in range(300):
        s.track(s.p, R_t)
        s.update_measurement()
        time.sleep(0.01)
    R_true = true_T(s, robot)[:3, :3]
    tilt_true = math.degrees(math.acos(min(1.0, float((R_true @ A_UP_TOOL) @ true_up))))
    print(f"AUTOUP closed-loop true tilt vs real gravity {tilt_true:.3f}°")
    assert tilt_true < 0.1


def test_i_then_k_then_lock(tmpdir):
    """Operator flow with a wrong setup up (+X) on a table-mounted arm (+Z) and the
    tool resting flat: i measures world up from FK and fixes the setup, k fits the
    mount, i again adopts the IMU level axis, l (LOCK) lands level for real."""
    import calib_wizards as cw
    true_up = np.array([0.0, 0.0, 1.0])
    R_flat = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])                  # A_UP_TOOL (tool -x) → +Z
    for p_try in ([0.30, 0.0, 0.35], [-0.30, 0.0, 0.40], [0.0, 0.30, 0.35], [0.25, -0.15, 0.30]):
        q0, ok = MODEL.ik_global(np.array(p_try), R_flat, n_restarts=48)
        if ok:
            break
    assert ok
    q0 = q0 - OFFSET          # the operator rests the tool TRULY flat: actual joints (q0 + sag) give R_flat
    setup = Setup(path=os.path.join(tmpdir, "nero_setup.json"), arm="nero")      # up = +X (wrong)
    c = StreamConfig(up=setup.up.copy())
    robot = FakeRobot(q0, lag=0.05, joint_offset=OFFSET, fixed_dt=1.0 / c.rate_hz)
    s = NeroStreamer(robot, c, model=MODEL)
    R_ti = exp_rot(np.array([-0.4, 0.7, 0.2]))
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], R_ti, true_up, noise_deg=0.1)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    mouse = ScriptedMouse()
    tele = smt.SpaceMouseTeleop(s, mouse, smt.TeleopConfig(M=M, imu_loop=True), keys=None, hud=False, setup=setup,
                                imu=imu, level=level, auto_up=True)                  # this test exercises the IMU loop
    tele.locked = False
    tele.imu_set_level()                                                          # i (tool is flat NOW)
    assert np.allclose(s.up, true_up), s.up
    assert np.allclose(setup.up, true_up) and setup.was_set("up")
    tele.imu_fit_mount()                                                          # k (uses the corrected up)
    mount_err = math.degrees(np.linalg.norm(log_rot(level.R_tool_imu @ R_ti.T)))
    d_axis = math.degrees(math.acos(min(1.0, float(tele.a_up_tool @ A_UP_TOOL))))
    print(f"I-K-L  up fixed to {s.up.astype(int).tolist()}, mount err {mount_err:.2f}°, "
          f"LOCK axis {d_axis:.2f}° from nominal")
    assert mount_err < 5 and d_axis < 3
    # drive away in FREE (tilt the tool 12°), then LOCK → must come back level vs TRUE gravity
    mouse.axes[:] = [0, 0, 0, 0, 0.8, 0]
    for i in range(120):
        tele.step(s.dt, i * s.dt)
    mouse.axes[:] = 0
    tilt_free = math.degrees(math.acos(min(1.0, float((true_T(s, robot)[:3, :3] @ A_UP_TOOL) @ true_up))))
    tele.toggle_lock()
    for i in range(400):
        tele.step(s.dt, 2 + i * s.dt)
        time.sleep(0.002)
    tilt_lock = math.degrees(math.acos(min(1.0, float((true_T(s, robot)[:3, :3] @ A_UP_TOOL) @ true_up))))
    print(f"I-K-L  FREE tilt {tilt_free:.1f}° → LOCK true tilt {tilt_lock:.3f}° (vs real gravity, sag included)")
    assert tilt_free > 8 and tilt_lock < 0.15
    # restart: the saved setup must reproduce the same level axis and up
    setup2 = Setup(path=setup.path, arm="nero")
    tele2 = smt.SpaceMouseTeleop(NeroStreamer(robot, StreamConfig(up=setup2.up), model=MODEL), mouse,
                                 smt.TeleopConfig(M=M), keys=None, hud=False, setup=setup2, imu=imu,
                                 level=setup2.imu_level())
    assert np.allclose(tele2.a_up_tool, tele.a_up_tool, atol=1e-6) and np.allclose(tele2.s.up, true_up)


def test_level_checkpoint(tmpdir):
    """--imu-checkpoint: no continuous IMU loop in LOCK (the hidden joint offsets leave a real tilt
    after the FK-only LOCK), one level_checkpoint() brings the TRUE tilt under 0.15° and the
    correction stays folded into the target afterwards."""
    true_up = np.array([0.0, 0.0, 1.0])
    R_flat = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
    for p_try in ([0.30, 0.0, 0.35], [-0.30, 0.0, 0.40], [0.0, 0.30, 0.35], [0.25, -0.15, 0.30]):
        q0, ok = MODEL.ik_global(np.array(p_try), R_flat, n_restarts=48)
        if ok:
            break
    assert ok
    off = 3.0 * OFFSET                                  # bigger hidden sag: a clear tilt is left after the FK-only LOCK
    q0 = q0 - off
    setup = Setup(path=os.path.join(tmpdir, "nero_setup.json"), arm="nero")
    c = StreamConfig(up=setup.up.copy())
    robot = FakeRobot(q0, lag=0.05, joint_offset=off, fixed_dt=1.0 / c.rate_hz)
    s = NeroStreamer(robot, c, model=MODEL)
    R_ti = exp_rot(np.array([-0.4, 0.7, 0.2]))
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], R_ti, true_up, noise_deg=0.1)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    mouse = ScriptedMouse()
    tele = smt.SpaceMouseTeleop(s, mouse, smt.TeleopConfig(M=M, imu_loop=True, imu_mode="checkpoint"), keys=None, hud=False,
                                setup=setup, imu=imu, level=level, auto_up=True)
    tele.locked = False
    tele.imu_set_level()
    tele.imu_fit_mount()
    tilt_of = lambda: math.degrees(math.acos(min(1.0, float((true_T(s, robot)[:3, :3] @ A_UP_TOOL) @ true_up))))  # noqa: E731
    mouse.axes[:] = [0, 0, 0, 0, 0.8, 0]
    for i in range(120):
        tele.step(s.dt, i * s.dt)
    mouse.axes[:] = 0
    tele.toggle_lock()
    for i in range(300):                               # LOCK on FK only: the continuous loop must stay quiet
        tele.step(s.dt, 2 + i * s.dt)
        time.sleep(0.002)
    assert tele.level_ctrl is not None and not tele.level_ctrl.active
    corr_before = math.degrees(float(np.linalg.norm(log_rot(tele.level_ctrl.R_corr))))
    tilt_lock = tilt_of()
    t_cp = tele.level_checkpoint("test")
    tilt_cp = tilt_of()
    for i in range(200):                               # afterwards: the folded correction holds, nothing integrates
        tele.step(s.dt, 6 + i * s.dt)
    tilt_after = tilt_of()
    print(f"CHECKPT LOCK (FK only) true tilt {tilt_lock:.2f}° (loop corr {corr_before:.2f}°) → checkpoint {tilt_cp:.3f}° "
          f"(IMU said {t_cp:.2f}°) → 2 s later {tilt_after:.3f}°, {tele.n_checkpoints} checkpoint")
    assert corr_before < 1e-6, "continuous loop integrated in checkpoint mode"
    assert tilt_lock > 0.3, tilt_lock
    assert tilt_cp < 0.15 and tilt_after < 0.2, (tilt_cp, tilt_after)


def test_align_6dof_tilt():
    """A LOCK station reached with a 2 deg tilt (joints drifted over days): the 6-axis alignment
    (default since 2026-12-18) removes it, the --align-yaw-only rollback leaves it (old behaviour)."""
    T_tag = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    out = {}
    for full in (True, False):
        va.FULL_6DOF = full
        robot = FakeRobot(q_at(P0), lag=0.05, joint_offset=OFFSET)
        s = NeroStreamer(robot, scfg(), model=MODEL)
        s.hold(0.3)
        cam = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, {7: true_T(s, robot) @ T_TOOL_CAM @ T_tag},
                            noise_mm=0.3, noise_deg=0.1)
        d = cam.detect()[7]
        st = stn.make_station("st_tilt", s.q_cmd, s.p, s.R, True, (7, 0.02, d.T_cam_tag, d.reproj_err_px))
        T_true = true_T(s, robot)
        axis = np.cross(UP, s.R[:, 1])
        axis /= np.linalg.norm(axis)
        assert s.move_line(s.p + np.array([0.0, 0.006, -0.004]), exp_rot(axis * math.radians(2.0)) @ s.R, v=0.1), s.last_reject
        s.hold(0.4)
        res = va.align(s, cam.detect, st, T_TOOL_CAM, settle_s=0.3, max_iters=12, log=lambda *a: None)
        dT = inv_T(T_true) @ true_T(s, robot)
        out[full] = (res.ok, np.linalg.norm(dT[:3, 3]) * 1e3, math.degrees(np.linalg.norm(log_rot(dT[:3, :3]))))
    va.FULL_6DOF = True
    print(f"ALIGN6 2 deg tilt → 6-axis ok={out[True][0]} {out[True][1]:.2f} mm / {out[True][2]:.2f} deg;  "
          f"yaw-only {out[False][1]:.2f} mm / {out[False][2]:.2f} deg")
    assert out[True][0] and out[True][1] < 1.5 and out[True][2] < 0.6, out
    assert out[False][2] > 1.5, out                # the rollback really is the old yaw-only alignment


def test_align_smooth_steps():
    """Alignment steps are acceleration-capped (a 1 mm step is not a 0.05 s jolt) and the next look
    waits until the measured joints stop (settle), 2026-12-18; --align-jerky = the old timing."""
    robot = FakeRobot(q_at(P0), lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, scfg(), model=MODEL)
    s.hold(0.3)
    dt = {}
    for capped in (False, True):
        kw = dict(a=va.ALIGN_A_LIN, alpha=va.ALIGN_A_ANG) if capped else {}
        p_before = s.p.copy()
        t0 = time.perf_counter()
        assert s.move_tool([0.001, 0, 0], [0, 0, 0], v=0.04, w=0.3, **kw), s.last_reject
        dt[capped] = time.perf_counter() - t0
        assert abs(np.linalg.norm(s.p - p_before) - 0.001) < 1e-6
    t_s, still = s.settle(min_s=0.2, max_s=1.5)
    print(f"SMOOTH 1 mm step {dt[False]*1e3:.0f} ms → {dt[True]*1e3:.0f} ms capped; settled in {t_s:.2f} s ({still})")
    assert dt[False] < 0.1 and dt[True] > 0.3, dt     # sqrt(5.77 * 1 mm / 0.05 m/s^2) = 0.34 s
    assert still and t_s < 1.0, (t_s, still)


def test_estop():
    """Panel E-stop (2026-12-18): set from another thread in the middle of a slow line, the move stops
    within a cycle or two, the command is frozen at the measured joints, everything refuses until
    estop_release(), then moves work again from there."""
    import threading
    robot = FakeRobot(q_at(P0), lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, scfg(), model=MODEL)
    s.hold(0.3)
    p0 = s.p.copy()
    threading.Timer(0.4, s.estop.set).start()
    t0 = time.perf_counter()
    ok = s.move_line(p0 + np.array([0.0, 0.10, 0.0]), s.R, v=0.05)     # ~3.8 s if not stopped
    dt = time.perf_counter() - t0
    assert not ok and s.last_reject == "E-STOP" and dt < 0.6, (ok, s.last_reject, dt)
    assert np.abs(s.q_cmd - s.q_meas).max() < 0.02           # held where it IS (measured), not at the goal
    q_hold = s.q_cmd.copy()
    assert not s.track(s.p + np.array([0.01, 0, 0]), s.R)       # puck refused
    assert not s.move_tool([0.0, 0.0, 0.01])                     # automatic moves refused
    s.hold(0.2)
    assert np.allclose(s.q_cmd, q_hold)
    s.estop_release()
    assert s.move_tool([0.0, 0.0, 0.005], v=0.05), s.last_reject
    print(f"ESTOP stopped after {dt:.2f} s ({np.linalg.norm(s.p - p0)*1e3:.0f} mm of 100), released and moving again")


def test_replay_slow_ends():
    """A drive that starts in a rack (2026-12-18): 40 mm straight out, then 80 mm sideways. The first
    50 mm are replayed as driven (no smoothing, so no early sideways turn) at <= 15 mm/s; the rest smoothed."""
    import path_smooth as psm
    robot = FakeRobot(q_at(P0), lag=0.03)
    s = NeroStreamer(robot, scfg(), model=MODEL)
    p0, R0 = s.p.copy(), s.R.copy()
    pts = [p0 + np.array([0.04 * k / 40, 0.0, 0.0]) for k in range(41)]
    pts += [p0 + np.array([0.04, 0.08 * k / 40, 0.0]) for k in range(1, 41)]
    q = []
    for p in pts:                                   # "your drive": 1 mm per 50 ms sample
        assert s.track(p, R0), s.last_reject
        q.append(s.q_cmd.copy())
    q = np.array(q)
    t = np.arange(len(q)) * 0.05
    a, b = psm.split_slow_ends(q, s.fk, 0.05, slow_start=True, slow_end=False)
    assert b == len(q) - 1 and 54 <= a <= 57, (a, b)          # 50 mm from the start = 40 out + 30 sideways (2 mm samples)
    t_s, q_s = psm.retime_cartesian(q[:a + 1], s.fk, v_max=0.015, a_max=0.05, dt=0.01)
    P = np.array([s.fk(x)[1] for x in q_s])
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / 0.01
    out = P[np.linalg.norm(P - p0, axis=1) < 0.039]           # still inside the 40 mm pull-out
    side = float(np.abs(out[:, 1] - p0[1]).max())
    t_r, q_r, _ = psm.smooth_path(t, q, s.fk, tol_m=0.015, qdot_max=0.25, qddot_max=0.5)
    Pr = np.array([s.fk(x)[1] for x in q_r])
    side_old = float(np.abs(Pr[np.abs(Pr[:, 0] - p0[0]) < 0.039][:, 1] - p0[1]).max())
    print(f"SLOWEND first {a} samples as driven: max {v.max()*1e3:.1f} mm/s, sideways while pulling out "
          f"{side*1e3:.2f} mm (smoothed throughout: {side_old*1e3:.1f} mm)")
    assert v.max() < 0.0155 and side < 2e-3, (v.max(), side)    # light low-pass rounds the 90 deg corner by ~1 mm
    # S-curve easing (2026-12-22): ends exact and at rest, never faster or harder than the trapezoid, jerk far lower;
    # min_duration stretches the time law (the arm's part of a rail move paced to the rail)
    t_a, q_a, i_a = psm.smooth_path(t, q, s.fk, tol_m=0.015, qdot_max=2.0, qddot_max=4.0)
    t_e, q_e, i_e = psm.smooth_path(t, q, s.fk, tol_m=0.015, qdot_max=2.0, qddot_max=4.0, ease_s=0.3)
    der = lambda x: np.diff(x, axis=0) / 0.01  # noqa: E731
    va, ve = der(q_a), der(q_e)
    aa, ae = der(va), der(ve)
    ja, je = np.abs(der(aa)).max(), np.abs(der(ae)).max()
    assert i_e["eased_s"] > 0 and np.allclose(q_e[0], q[0]) and np.allclose(q_e[-1], q[-1])
    assert np.abs(ve[0]).max() < 1e-9 and np.abs(ve[-1]).max() < 1e-9
    assert np.abs(ve).max() <= np.abs(va).max() + 1e-9 and np.abs(ae).max() <= np.abs(aa).max() + 1e-9
    assert je < 0.2 * ja, (je, ja)
    _, _, i_f = psm.smooth_path(t, q, s.fk, qdot_max=2.0, qddot_max=4.0, ease_s=0.3, min_duration=3 * i_a["duration_s"])
    assert i_f["stretch"] > 1 and i_f["duration_s"] >= 3 * i_a["duration_s"] - 0.02, i_f
    print(f"EASE   {i_a['duration_s']:.2f} s → {i_e['duration_s']:.2f} s, peak accel {np.abs(aa).max():.1f} → "
          f"{np.abs(ae).max():.1f} rad/s^2, jerk {ja:.0f} → {je:.0f} rad/s^3; paced x{i_f['stretch']:.1f}")
    assert psm.follow_with_slow_ends(s, t, q, dict(tol_m=0.015, qdot_max=0.25, qddot_max=0.5, ease_s=0.3), log=lambda *m: None)
    assert np.linalg.norm(s.p - pts[-1]) < 1e-3
    # encoder drift: the station was re-taught 2 deg away (H) → the drive's end lands on it, its far part is untouched
    goal = q[-1] + np.radians([2.0, -1.5, 1.0, 0, 1.0, 0, 0])
    qf = psm.fit_ends(q, s.fk, 0.05, None, goal, log=lambda *m: None)
    assert np.allclose(qf[-1], goal) and np.allclose(qf[:20], q[:20])
    far = psm.fit_ends(q, s.fk, 0.05, None, q[-1] + np.radians([8.0, 0, 0, 0, 0, 0, 0]), log=lambda *m: None)
    assert np.allclose(far, q)                                  # > 5 deg: not drift, not applied
    # the arm holds the start pose with ANOTHER elbow (7-DoF): no joint swing — the tool path is followed
    s2 = NeroStreamer(FakeRobot(q[0], lag=0.03), scfg(), model=MODEL)
    R0, p_0 = s2.fk(q[0])
    q_alt = None
    for d1 in (25.0, -25.0, 40.0, -40.0):
        cand = s2.ik_near(q[0] + np.radians([d1, 0, 0, 0, 0, 0, 0]), p_0, R0)
        if cand is not None and np.degrees(np.abs(cand - q[0]).max()) > 8:
            q_alt = cand
            break
    assert q_alt is not None
    s2.goto_joints(q_alt, qdot=2.0)
    s2.hold(0.2)
    msgs = []
    P = []
    orig = s2._send
    s2._send = lambda qq: (P.append(s2.fk(np.asarray(qq))[1]), orig(qq))
    assert psm.follow_with_slow_ends(s2, t, q, dict(tol_m=0.015, qdot_max=0.25, qddot_max=0.5), log=msgs.append,
                                     q_start=s2.q_cmd.copy(), q_goal=q[-1])
    assert any("TOOL path" in m for m in msgs), msgs
    assert np.linalg.norm(s2.p - pts[-1]) < 1e-3
    P = np.array(P)
    assert max(float(np.min(np.linalg.norm(np.array(pts) - p, axis=1))) for p in P) < 0.004   # the tool stays on the route


def test_align_and_grid(tmpdir):
    c = scfg()
    T_tag = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    p1 = np.array(P0) + np.array([0.0, 0.08, 0.0])
    ax, ay = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])           # bed plane ⟂ UP (+X): columns along +Y, rows along -Z
    robot = FakeRobot(q_at(p1), lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, c, model=MODEL)
    cam0 = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, {})
    for name, slot, p in (("st_01", 1, p1), ("st_02", 2, p1 + 0.08 * ax), ("st_04", 4, p1 + 0.08 * ay)):
        assert s.move_line(p, R_DOWN, v=0.3), s.last_reject
        s.hold(0.3)
        cam0.tags[slot] = true_T(s, robot) @ T_TOOL_CAM @ T_tag
        d = cam0.detect()[slot]
        st = stn.make_station(name, s.q_cmd, s.p, s.R, True, (slot, 0.02, d.T_cam_tag, d.reproj_err_px))
        if slot == 1:
            s.move_tool(dp_tool=-A_UP_TOOL * 0.04, v=0.15)
            s.hold(0.3)
            stn.set_approach(st, s.p, s.R)
            s.move_tool(dp_tool=A_UP_TOOL * 0.04, v=0.15)
        st.save(tmpdir)
    steps = [{"grid": "rack", "origin": "st_01", "col_ref": "st_02", "row_ref": "st_04", "cols": 3, "rows": 2},
             {"goto": "st_01"}, {"align": "rack", "slot": 1}, {"approach": "rack", "slot": 1, "speed": 0.1},
             {"gripper": "close", "wait": 0.1}, {"retreat": "rack", "slot": 1, "speed": 0.15},
             {"goto": "rack", "slot": 5, "speed": 0.25}, {"align": "rack", "slot": 5},
             {"approach": "rack", "slot": 5, "speed": 0.1}, {"gripper": "open", "wait": 0.1},
             {"retreat": "rack", "slot": 5, "speed": 0.15}]
    robot, cam, imu = run_demo.build_fake_world(c, ["st_01", "st_02", "st_04"], OFFSET, T_TOOL_CAM, UP, tmpdir,
                                                grid_steps=[steps[0]], model=MODEL)
    s = NeroStreamer(robot, c, model=MODEL)
    # perturb the start so the first align has work to do
    s.move_line(s.p + np.array([0.01, -0.012, 0.008]), exp_rot(UP * math.radians(3)) @ s.R, v=0.2)
    msgs = []
    demo = run_demo.Demo(s, cam.detect, T_TOOL_CAM, None, None, None, log=msgs.append, stations_dir=tmpdir)
    ok = demo.run(steps)
    aligns = [r for r in demo.report if r["step"] == "align" and "station" in r]
    print(f"DEMO   ok={ok}; aligns: " + ", ".join(f"{r['station']} {r['iters']} it {r['final_mm']:.2f} mm" for r in aligns))
    assert ok and all(r["ok"] for r in aligns)


def test_cycle(tmpdir):
    """Drives joined via the mid points (no drive place → other pick) and the pick & place cycle runner."""
    d = os.path.join(tmpdir, "cycle")
    os.makedirs(d, exist_ok=True)
    q_mid = q_at(P0 + np.array([0.0, 0.0, 0.10]))
    def drive(a, b):                                   # station → 12 cm up → mid
        qa = q_at(a)
        q = np.vstack([qa + (q_mid - qa) * x for x in np.linspace(0, 1, 40)])
        return q
    qa = drive(P0 + np.array([0.08, 0.05, 0.0]), None)
    qb = drive(P0 + np.array([-0.06, 0.05, 0.0]), None)
    qb[-1] = qb[-1] + np.radians([0, 0, 0, 0, 0, 6, 0])          # the second mid pose a bit off
    stn.save_path("place_2", "mid", np.arange(40) * 0.1, qa, directory=d, rail0="SW3", rail_events=[])
    stn.save_path("pick_25", "mid", np.arange(40) * 0.1, qb, directory=d, rail0="SW3",
                  rail_events=[dict(i_s=38, i_d=39, t_s=None, t_d=None, ok=True, cmd="u,sw4", **{"from": "SW3", "to": "SW4"})])
    fk = lambda q: MODEL.fk_tcp(np.asarray(q, float))
    rec, why = stn.compose_via_mid("place_2", "pick_25", directory=d, fk=fk)
    assert rec is not None, why
    assert np.allclose(rec["q"][0], qa[0], atol=1e-4) and np.allclose(rec["q"][-1], qb[0], atol=1e-4), "starts at the place, ends at the pick"
    assert np.all(np.diff(rec["t"]) > 0)
    ev = rec.get("rail_events") or []
    print(f"CYCLE  joined place_2 → pick_25: {len(rec['q'])} samples, {rec['t'][-1]:.1f} s, rail moves {len(ev)} | {why}")
    assert not ev, "joined on SW3 before pick_25's drive moved the rail: no rail trip"
    rec, why = stn.compose_via_mid("place_2", "pick_25", directory=d)        # joined at the two mid poses
    assert rec is not None and not rec.get("rail_events") and rec.get("rail0") == "SW3", (why, rec.get("rail_events"))
    assert "stays at SW3" in why, why
    qc = qb.copy()
    qc[:, 0] += math.radians(50)                       # another spot / elbow: refused
    stn.save_path("pick_9", "mid", np.arange(40) * 0.1, qc, directory=d)
    rec, why = stn.compose_via_mid("place_2", "pick_9", directory=d, fk=fk)
    assert rec is None and "deg" in why, why

    # runner: the order of the steps and stop on the first failure
    tele = smt.SpaceMouseTeleop(NeroStreamer(FakeRobot(q_at(P0), lag=0.05, fixed_dt=0.01), scfg(), model=MODEL),
                                ScriptedMouse(), smt.TeleopConfig(M=M), keys=None, hud=False)
    calls = []

    class G:
        is_open, grasped, busy, n_fail = True, False, False, 0
        def set(self, o):
            calls.append("open" if o else "grip")
            self.is_open, self.grasped = bool(o), not o
        def jog(self, mm):
            calls.append(f"jog {mm:+.0f}")
            self.gap_mm += mm
        gap_mm = 44.0
        def grip_by(self, mm, pct=None):
            calls.append(f"grip {mm:.0f}")
            self.gap_mm -= mm
        def open_by(self, mm, pct=None):
            calls.append(f"open_by {mm:.0f}")
            self.gap_mm += mm
        def close_full(self, delay_s=0.0):
            calls.append("close_full")
            self.gap_mm = 0.0
        def set_gap(self, mm):
            calls.append(f"gap {mm:.0f}")
            self.gap_mm = mm
    tele.gripper = G()
    tele.s.hold = lambda *a, **k: None
    def go(name):
        calls.append("go " + name)
        tele.last_station = types.SimpleNamespace(name=name)
    tele.go_back_to_station = go
    tele._cycle_aligned = lambda name: (True, "ok")
    tele.descend = lambda: calls.append("d") or True
    tele.lift = lambda align=True: calls.append("u" if not align else "u+align") or True
    real = stn.list_stations
    stn.list_stations = lambda directory=None: ["pick_30", "place_2", "pick_25", "place_1"]
    try:
        pairs = tele.parse_cycle("30>2, pick_25>place_1")
        assert pairs == [("pick_30", "place_2"), ("pick_25", "place_1")], pairs
        assert tele.run_cycle(pairs, 1)
        want = ["go pick_30", "d", "grip 10", "u", "go place_2", "d", "jog +10", "u",
                "go pick_25", "d", "grip 10", "u", "go place_1", "d", "jog +10", "u"]
        assert calls == want, calls
        # disk lid (inner grip): jaws closed on the way to pick_29, spread inside it, its place closes again,
        # the next pick (tipbox) gets the earlier gap back on its way
        calls.clear()
        tele.gripper.gap_mm = 34.0
        pairs2 = [("pick_31", "place_27"), ("pick_29", "place_26")]
        assert tele.run_cycle(pairs2, 2)
        want2 = ["go pick_31", "d", "grip 10", "u", "go place_27", "d", "jog +10", "u",
                 "close_full", "go pick_29", "d", "open_by 10", "u", "go place_26", "d", "grip 10", "u"]
        want2 = want2 + ["gap 34"] + want2[:8] + want2[8:]
        assert calls == want2, calls
        print("CYCLE  disk lid: closed on the way, open 10 mm to grip, close 10 mm to place, tipbox gap restored")
        calls.clear()
        tele.descend = lambda: calls.append("d") or tele.last_station.name != "place_2"
        assert not tele.run_cycle(pairs, 1)
        assert calls == ["go pick_30", "d", "grip 10", "u", "go place_2", "d"], calls
        try:
            tele.parse_cycle("30>99")
            raise AssertionError("unknown station accepted")
        except ValueError:
            pass
    finally:
        stn.list_stations = real
    print("CYCLE  runner: 2 pick & place in order (release = +10 mm); stops where descend fails")
    # driven away from the last station (puck / rail): its drives are not joined, the go is straight as before
    from types import SimpleNamespace  # noqa: WPS433
    R_h, p_h = tele.s.fk(tele.s.q_meas)
    here = SimpleNamespace(p_np=np.asarray(p_h), R_np=np.asarray(R_h), T_pre_grasp=None, rail="SW3")
    away = SimpleNamespace(p_np=np.asarray(p_h) + [0.0, 0.10, 0.0], R_np=np.asarray(R_h), T_pre_grasp=None, rail="SW3")
    tele.rail = SimpleNamespace(pos="SW3")
    assert tele._near_station(here) and not tele._near_station(away)
    tele.rail = SimpleNamespace(pos="SW1")
    assert not tele._near_station(here), "same arm pose, other rail sensor: not there"
    tele.rail = None
    print("CYCLE  away from the last station (10 cm, or another rail sensor): no join, straight go")
    # vertical entry: across at 40 mm, then straight down 40 mm (+ 1 mm wobble) → cut at the corner, h = 40 mm
    import path_smooth as psm  # noqa: WPS433
    pts = [P0 + np.array([0.0, -0.06 + 0.006 * i, 0.04]) for i in range(11)]
    pts += [P0 + np.array([0.0005 * (i % 2), 0.0, 0.04 - 0.004 * i]) for i in range(1, 11)]
    qv = np.array([q_at(x) for x in pts])
    vt = psm.vertical_tail(qv, fk, np.array([0.0, 0.0, 1.0]))
    print(f"VERT   straight-down tail from sample {vt[0]} of {len(qv)}, {vt[1]*1e3:.1f} mm")
    # entry with a minimum height (disk pick): the drive comes in low from the side → cut where it is last
    # >= 30 mm above the grasp pose, across at that height, then straight down
    import rail_path  # noqa: WPS433
    upv = np.asarray(tele.s.up, float) / np.linalg.norm(tele.s.up)
    side = np.cross(upv, [1.0, 0.0, 0.0] if abs(upv[0]) < 0.9 else [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    pg = P0
    pts = [pg + 0.06 * side + upv * (0.05 - 0.002 * i) for i in range(20)]          # 50 → 12 mm high, 60 mm aside
    pts += [pg + upv * 0.010]                                                       # then the hover (10 mm)
    qe = np.array([q_at(x) for x in pts])
    R_e, p_e = tele.s.fk(qe[-1])
    T_app = np.eye(4)
    T_app[:3, 3] = R_e.T @ (-0.010 * upv)
    st_e = types.SimpleNamespace(name="pick_29", q_np=qe[-1], T_pre_grasp=T_app.tolist(), T_pre_grasp_np=T_app)
    got = tele._entry_from_clear(dict(t=np.arange(len(qe)) * 0.1, q=qe), st_e, 0.03, rail_path)
    assert got is not None
    rc, (q_g, p_h, R_h, h, p_over) = got
    pg = p_e - 0.010 * upv                                                          # the grasp pose (TCP frame)
    hk = float((tele.s.fk(rc["q"][-1])[1] - pg) @ upv)
    print(f"ENTRY  cut at sample {len(rc['q'])-1} of {len(qe)} ({hk*1e3:.0f} mm high), across to {h*1e3:.0f} mm above the hover, down")
    assert hk >= 0.03 - 1e-3 and abs(h - 0.02) < 1e-3 and len(rc["q"]) == 11, (hk, h, len(rc["q"]))
    assert abs(float((p_over - pg) @ upv) - 0.03) < 1e-3
    assert vt[0] == 10 and abs(vt[1] - 0.04) < 1e-3, vt
    assert psm.vertical_tail(qv[:12], fk, np.array([0.0, 0.0, 1.0])) is None
    # u at a --lift-up station: straight world up, nothing else
    s2 = NeroStreamer(FakeRobot(q_at(P0), lag=0.05, fixed_dt=0.01), scfg(), model=MODEL)
    t2 = smt.SpaceMouseTeleop(s2, ScriptedMouse(), smt.TeleopConfig(M=M), keys=None, hud=False)
    t2.lift_up = {"place_27": 0.03}
    t2.last_station = types.SimpleNamespace(name="place_27", T_pre_grasp=np.eye(4).tolist(), anchor=None)
    p0, R0 = s2.p.copy(), s2.R.copy()
    assert t2.lift()
    s2.hold(0.5)
    dp = s2.p - p0
    # R: record a drive only — start at a station, save at the nearest other hover, no station saved
    hov = types.SimpleNamespace(name="place_27", p_np=t2.p.copy(), q_np=s2.q_cmd.copy(), rail=None)
    t2.last_station, t2.path_rec = hov, None
    t2.record_drive()
    assert t2.path_rec is not None and t2.path_rec["from"] == "place_27"
    far = types.SimpleNamespace(name="pick_29", p_np=t2.p + np.array([0.0, 0.2, 0.0]), R_np=t2.R.copy(), q_np=s2.q_cmd.copy(),
                                rail=None, T_pre_grasp=np.eye(4).tolist(), T_pre_grasp_np=np.eye(4))
    saved = []
    real_ls, real_load, real_fin = stn.list_stations, stn.Station.load, t2._finish_path_recording
    stn.list_stations = lambda directory=None: ["place_27", "pick_29"]
    stn.Station.load = staticmethod(lambda n, *a, **k: far)
    t2._finish_path_recording = lambda st, pg: saved.append(st.name)
    try:
        t2.record_drive()                                     # 200 mm away: keeps recording
        assert not saved and t2.path_rec is not None
        far.p_np = t2.p + np.array([0.0, 0.01, 0.0])
        t2.record_drive()
        assert saved == ["pick_29"] and t2.path_rec is None and t2.last_station is far
    finally:
        stn.list_stations, stn.Station.load = real_ls, real_load
    print("RECORD R starts at a station, saves only at a hover within 40 mm, no station re-taught")
    print(f"LIFTUP place_27 straight up {dp @ s2.up * 1e3:.1f} mm, sideways {np.linalg.norm(dp - (dp @ s2.up) * s2.up) * 1e3:.2f} mm")
    assert abs(dp @ s2.up - 0.03) < 1e-3 and np.linalg.norm(dp - (dp @ s2.up) * s2.up) < 1e-3
    assert np.linalg.norm(log_rot(s2.R @ R0.T)) < 1e-3


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_fk_ik()
        test_teleop()
        test_leveling()
        test_mount_fit_auto_up()
        test_i_then_k_then_lock(tmp)
        test_level_checkpoint(tmp)
        test_align_6dof_tilt()
        test_align_smooth_steps()
        test_estop()
        test_replay_slow_ends()
        test_cycle(tmp)
        test_align_and_grid(tmp)
    print("all nero checks passed")
