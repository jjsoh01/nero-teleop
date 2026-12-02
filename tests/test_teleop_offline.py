"""Offline checks for spacemouse_teleop (no hardware).

    python3 tests/test_teleop_offline.py
"""
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for d in ("teleop", "demo", "orientation_constrained_nero_ctrl"):
    sys.path.insert(0, os.path.join(SRC, d))

try:
    import level_path as lp  # noqa: E402
except ImportError:
    sys.exit("this test needs the nero-control repo (src/orientation_constrained_nero_ctrl); "
             "without it run tests/test_nero_offline.py (pyAgxArm MDH model) instead")
import spacemouse_teleop as st  # noqa: E402
from nero_stream import NeroStreamer, StreamConfig, FakeRobot  # noqa: E402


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


def level_start_config():
    q, ok = lp.ik_tcp(lp.YAW_REF, np.array([-0.25, -0.10, 0.35]), n_restarts=128)
    assert ok, "could not find a level start pose"
    return q


def main():
    cfg = st.TeleopConfig()
    scfg = StreamConfig()
    q0 = level_start_config()
    robot = FakeRobot(q0, lag=0.05, fixed_dt=1.0 / scfg.rate_hz)
    s = NeroStreamer(robot, scfg)
    mouse = ScriptedMouse()
    tele = st.SpaceMouseTeleop(s, mouse, cfg, keys=None, hud=False)
    assert tele.locked
    dt = s.dt

    # 1) LOCK: push forward + twist → tilt stays 0, yaw changes, tool-frame forward
    mouse.axes[:] = [0.6, 0.0, 0.0, 0.0, 0.0, 0.6]
    p_start, yaw_start = tele.p.copy(), lp.abs_yaw(tele.R)
    t_ik = []
    for i in range(200):
        t0 = time.perf_counter()
        tele.step(dt, i * dt)
        t_ik.append(time.perf_counter() - t0)
    tilt = tele._tilt(tele.R)
    moved = np.linalg.norm(tele.p - p_start)
    dyaw = lp.abs_yaw(tele.R) - yaw_start
    print(f"LOCK  moved {moved*1e3:.1f} mm, yaw {math.degrees(dyaw):+.1f} deg, tilt {math.degrees(tilt):.4f} deg, "
          f"IK rejections {s.n_ik_fail}, step time mean {np.mean(t_ik)*1e3:.2f} ms max {np.max(t_ik)*1e3:.2f} ms")
    assert tilt < 1e-4 and moved > 0.05 and abs(dyaw) > 0.1 and s.n_ik_fail == 0
    v_dir = tele.v[:3] / np.linalg.norm(tele.v[:3])
    fwd_tool = tele.R @ (cfg.M @ np.array([1.0, 0, 0]))
    assert fwd_tool @ v_dir > 0.99

    # 2) FREE: pitch input tilts the tool
    tele.toggle_lock()
    mouse.axes[:] = [0.0, 0.0, 0.0, 0.0, 0.7, 0.0]
    for i in range(100):
        tele.step(dt, 2 + i * dt)
    tilt_free = tele._tilt(tele.R)
    print(f"FREE  tilt after 1 s pitch input: {math.degrees(tilt_free):.1f} deg")
    assert tilt_free > math.radians(5)

    # 3) back to LOCK: glides level monotonically
    tele.toggle_lock()
    mouse.axes[:] = 0.0
    tilts = []
    for i in range(150):
        tele.step(dt, 3 + i * dt)
        tilts.append(tele._tilt(tele.R))
    print(f"LOCK  re-level: {math.degrees(tilts[0]):.1f} → {math.degrees(tilts[-1]):.4f} deg")
    assert tilts[-1] < 1e-4 and all(b <= a + 1e-9 for a, b in zip(tilts, tilts[1:]))

    # 4) streaming continuity + episode file
    rec = st.Recorder("/tmp/teleop_test", "ep", {})
    tele.episode = rec
    mouse.axes[:] = [0.0, 0.9, 0.0, 0.0, 0.0, 0.0]
    for i in range(200):
        tele.step(dt, 5 + i * dt)
    q = np.array([r["q_cmd"] for r in rec.rows])
    dq = np.abs(np.diff(q, axis=0)).max()
    print(f"STREAM max joint step {dq:.4f} rad/cycle ({math.degrees(dq)*scfg.rate_hz:.1f} deg/s)")
    assert dq < scfg.dq_step_max
    out = rec.save()
    tele.episode = None
    d = np.load(out)
    print(f"      episode {out}: {sorted(d.files)}, n={len(d['t'])}")

    # 5) workspace box clamps the target, no IK storm
    scfg.box_min, scfg.box_max = tele.p - 0.02, tele.p + 0.02
    mouse.axes[:] = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0]
    fails = s.n_ik_fail
    for i in range(100):
        tele.step(dt, 7 + i * dt)
    print(f"BOX   IK rejections {s.n_ik_fail - fails}")
    assert np.all(tele.p <= scfg.box_max + 1e-9) and s.n_ik_fail - fails < 5
    print("all teleop checks passed")


if __name__ == "__main__":
    main()
