"""Offline checks for the Piper (6-DoF) path: same stack, --arm piper.

    python3 tests/test_piper_offline.py
"""
import math
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for d in ("teleop", "demo", "orientation_constrained_nero_ctrl"):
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

MODEL = am.MdhModel("piper")
SETUP = Setup(path="/tmp/piper_setup_test.json", arm="piper")
M = SETUP.M
T_TOOL_CAM = SETUP.T_tool_cam
UP = SETUP.up
A_UP_TOOL = M @ np.array([0.0, 0.0, 1.0])
R_DOWN = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])      # tool down, joint 6 at 0
OFFSET = np.array([0.0, 0.010, -0.012, 0.0, 0.015, 0.008])          # hidden sag/backlash [rad]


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
        q2, pe, ae = MODEL.ik(q + rng.normal(0, 0.05, 6), p, R, iters=60)
        worst = max(worst, pe * 1e3)
    print(f"FK/IK  round trip from a 3° perturbed start: worst {worst:.3f} mm")
    assert worst < 0.5


def test_teleop():
    cfg = smt.TeleopConfig(M=M)
    c = scfg()
    robot = FakeRobot(q_at([0.25, 0.0, 0.15]), lag=0.05, fixed_dt=1.0 / c.rate_hz)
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
    assert tilt < 1e-4 and moved > 0.05 and abs(yaw) > 5 and s.n_ik_fail == 0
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
    robot = FakeRobot(q_at([0.25, 0.0, 0.15]), lag=0.05, joint_offset=OFFSET)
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


def test_align_and_grid(tmpdir):
    c = scfg()
    T_tag = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    p1 = np.array([0.25, 0.08, 0.15])
    ax, ay = np.array([1.0, 0, 0]), np.array([0, -1.0, 0])           # bed columns along base +X, rows along -Y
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_fk_ik()
        test_teleop()
        test_leveling()
        test_align_and_grid(tmp)
    print("all piper checks passed")
