"""Offline checks for the IMU leveling and the camera alignment (no hardware).

    python3 tests/test_demo_offline.py

A FakeRobot with hidden joint offsets (backlash / sag) plays the Nero; a
FakeIMU and a FakeCamera observe its TRUE pose. The checks show that
  1. IMU closed-loop leveling makes the TRUE tool level despite the offsets,
  2. teach-by-showing alignment brings the TRUE TCP back to the taught pose
     from a perturbed start, and the taught approach lands at the taught grasp,
  3. the demo runner executes a pick-and-place recipe end to end.
"""
import json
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

try:
    import level_path as lp  # noqa: E402
except ImportError:
    sys.exit("this test needs the nero-control repo (src/orientation_constrained_nero_ctrl); "
             "without it run tests/test_nero_offline.py (pyAgxArm MDH model) instead")
import wt901c  # noqa: E402
import stations as stn  # noqa: E402
import visual_align as va  # noqa: E402
import vision_d405 as vd  # noqa: E402
import run_demo  # noqa: E402
import spacemouse_teleop as smt  # noqa: E402
from nero_stream import NeroStreamer, StreamConfig, FakeRobot, make_T, inv_T, log_rot, exp_rot  # noqa: E402

OFFSET = np.array([0.0, 0.012, 0.0, 0.018, 0.0, 0.020, 0.010])     # rad, hidden "sag/backlash"
A_UP_TOOL = smt.M_TOOL_FROM_MOUSE @ np.array([0.0, 0.0, 1.0])
T_TOOL_CAM = smt.T_TOOL_CAM_DEFAULT


def level_q(p):
    q, ok = lp.ik_tcp(lp.YAW_REF, np.asarray(p, float), n_restarts=128)
    assert ok
    return q


def true_T(streamer, robot):
    R, p = streamer.fk(robot.q_actual())
    return make_T(R, p)


def true_tilt_deg(streamer, robot):
    R = true_T(streamer, robot)[:3, :3]
    return math.degrees(math.acos(min(1.0, float((R @ A_UP_TOOL) @ streamer.up))))


def test_leveling():
    q0 = level_q([-0.25, -0.10, 0.35])
    robot = FakeRobot(q0, lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, StreamConfig())
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], np.eye(3), s.up, noise_deg=0.05)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    ctrl = wt901c.LevelController(level, gain=1.5)

    # open loop: hold the FK-level target → the real tool sits at the sag angle
    s.hold(0.5)
    tilt_open = true_tilt_deg(s, robot)

    # closed loop: same target, IMU filter on
    s.R_filter = lambda R, v, w, dt: ctrl.update(imu.latest(), R, v, w, dt)
    R_target = s.R.copy()
    for i in range(300):                        # 3 s at 100 Hz
        s.track(s.p, R_target)
        s.update_measurement()
        time.sleep(0.01)
    tilt_closed = true_tilt_deg(s, robot)
    corr = math.degrees(float(np.linalg.norm(log_rot(ctrl.R_corr))))
    print(f"LEVEL  true tilt open-loop {tilt_open:.2f} deg → closed-loop {tilt_closed:.3f} deg "
          f"(correction {corr:.2f} deg, imu tilt {ctrl.last_tilt_deg:.3f} deg)")
    assert tilt_open > 0.5, "the fake sag should tilt the tool noticeably"
    assert tilt_closed < 0.1
    assert abs(corr - tilt_open) < 0.3           # the correction equals the sag

    # move while level: carry 10 cm sideways in LOCK, tilt must stay small
    p1 = s.p + np.array([0.0, 0.10, 0.0])
    s.move_line(p1, R_target, v=0.08)
    s.hold(0.6)
    print(f"LEVEL  after a 10 cm carry: true tilt {true_tilt_deg(s, robot):.3f} deg")
    assert true_tilt_deg(s, robot) < 0.15


def test_align_and_approach(tmpdir):
    # --- teach ---------------------------------------------------------------
    q_pre = level_q([-0.22, -0.05, 0.40])
    robot = FakeRobot(q_pre, lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, StreamConfig())
    # the tag lies 12 cm below the taught pre-grasp camera, flat on the bench
    T_cam_tag_true = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    T_base_tag = true_T(s, robot) @ T_TOOL_CAM @ T_cam_tag_true
    cam = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, {7: T_base_tag}, noise_mm=0.3, noise_deg=0.1)
    s.hold(0.3)
    det = cam.detect()
    assert 7 in det
    st = stn.make_station("st_test", s.q_cmd, s.p, s.R, True, (7, 0.03, det[7].T_cam_tag, det[7].reproj_err_px))
    T_true_pre = true_T(s, robot)
    # drive 8 cm down (tool frame: -up) to the grasp pose and store the approach
    s.move_tool(dp_tool=-A_UP_TOOL * 0.08, v=0.08)
    s.hold(0.4)
    stn.set_approach(st, s.p, s.R)
    T_true_grasp = true_T(s, robot)
    st.save(tmpdir)

    # --- run from a perturbed start -----------------------------------------
    st = stn.Station.load("st_test", tmpdir)
    s.goto_joints(st.q_np, qdot=0.8)
    s.hold(0.3)
    s.move_line(s.p + np.array([0.012, 0.015, -0.010]), exp_rot(s.up * math.radians(4.0)) @ s.R, v=0.1)
    s.hold(0.4)
    T_start = true_T(s, robot)
    e0 = np.linalg.norm((inv_T(T_true_pre) @ T_start)[:3, 3]) * 1e3
    res = va.align(s, cam.detect, st, T_TOOL_CAM, gain=0.7, tol_mm=0.8, tol_deg=0.25, settle_s=0.3,
                   log=lambda *a: None)
    T_end = true_T(s, robot)
    dT = inv_T(T_true_pre) @ T_end
    e_mm = np.linalg.norm(dT[:3, 3]) * 1e3
    e_deg = math.degrees(np.linalg.norm(log_rot(dT[:3, :3])))
    print(f"ALIGN  start error {e0:.1f} mm → after {res.iters} iters: TRUE pose error "
          f"{e_mm:.2f} mm / {e_deg:.2f} deg (camera residual {res.final_mm:.2f} mm) ok={res.ok}")
    assert res.ok and e_mm < 1.0 and e_deg < 0.3

    assert va.apply_relative(s, st.T_pre_grasp_np, v=0.08)
    s.hold(0.4)
    dT = inv_T(T_true_grasp) @ true_T(s, robot)
    e_mm = np.linalg.norm(dT[:3, 3]) * 1e3
    print(f"APPROACH TRUE grasp error {e_mm:.2f} mm / {math.degrees(np.linalg.norm(log_rot(dT[:3, :3]))):.2f} deg")
    assert e_mm < 1.5


def test_demo_runner(tmpdir):
    """Teach two stations on the fake world, then run the recipe end to end."""
    scfg = StreamConfig()
    q_a = level_q([-0.22, -0.05, 0.40])
    q_b = level_q([-0.22, -0.25, 0.40])
    robot = FakeRobot(q_a, lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, scfg)
    T_tag = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    tags = {}
    for name, q, tid in (("st_pick", q_a, 1), ("st_place", q_b, 2)):
        s.goto_joints(q, qdot=1.0)
        s.hold(0.3)
        tags[tid] = true_T(s, robot) @ T_TOOL_CAM @ T_tag
        cam = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, tags)
        d = cam.detect()[tid]
        st = stn.make_station(name, s.q_cmd, s.p, s.R, True, (tid, 0.03, d.T_cam_tag, d.reproj_err_px))
        s.move_tool(dp_tool=-A_UP_TOOL * 0.06, v=0.1)
        s.hold(0.3)
        stn.set_approach(st, s.p, s.R)
        st.save(tmpdir)
        s.move_tool(dp_tool=A_UP_TOOL * 0.06, v=0.1)

    robot, cam, imu = run_demo.build_fake_world(scfg, ["st_pick", "st_place"], OFFSET, T_TOOL_CAM, scfg.up, tmpdir)
    s = NeroStreamer(robot, scfg)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    ctrl = wt901c.LevelController(level, gain=1.5)
    msgs = []
    demo = run_demo.Demo(s, cam.detect, T_TOOL_CAM, None, ctrl, imu, log=msgs.append, stations_dir=tmpdir)
    steps = [{"goto": "st_pick"}, {"align": "st_pick", "settle_s": 0.3}, {"approach": "st_pick", "speed": 0.08},
             {"gripper": "close", "wait": 0.2}, {"retreat": "st_pick", "speed": 0.1},
             {"goto": "st_place", "mode": "cartesian", "speed": 0.12}, {"align": "st_place"},
             {"approach": "st_place", "speed": 0.08}, {"gripper": "open", "wait": 0.2},
             {"retreat": "st_place", "speed": 0.1}]
    for st_ in steps:
        st_.pop("settle_s", None)
    t0 = time.perf_counter()
    ok = demo.run(steps)
    aligns = [r for r in demo.report if r["step"] == "align" and "station" in r]
    print(f"DEMO   ok={ok} in {time.perf_counter() - t0:.1f} s; aligns: " +
          ", ".join(f"{r['station']} {r['iters']} it {r['final_mm']:.2f} mm" for r in aligns))
    assert ok and all(r["ok"] for r in aligns)




# ----------------------------------------------------------------------------
# calibration wizards + real tag detector on a rendered image
# ----------------------------------------------------------------------------
def test_wizards():
    import calib_wizards as cw
    q0 = level_q([-0.22, -0.05, 0.40])
    robot = FakeRobot(q0, lag=0.04, joint_offset=OFFSET)
    s = NeroStreamer(robot, StreamConfig())

    # camera extrinsic from scripted moves (true extrinsic = T_TOOL_CAM)
    T_cam_tag_true = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.14])
    T_base_tag = true_T(s, robot) @ T_TOOL_CAM @ T_cam_tag_true
    cam = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, {3: T_base_tag}, noise_mm=0.2, noise_deg=0.05)
    T, ok, info = cw.camera_fit_wizard(s, cam.detect, log=lambda *a: None)
    dT = inv_T(T_TOOL_CAM) @ T
    e_mm = np.linalg.norm(dT[:3, 3]) * 1e3
    e_deg = math.degrees(np.linalg.norm(log_rot(dT[:3, :3])))
    print(f"CAMFIT recovered T_tool_cam: {e_mm:.1f} mm / {e_deg:.2f} deg off the truth, ok={ok}, "
          f"residuals {info['rot_residual_deg']:.2f} deg {info['pos_residual_mm']:.2f} mm")
    assert ok and e_mm < 5.0 and e_deg < 3.0     # sag bends the scripted moves a little; align only needs the direction

    # mouse map from a scripted "user" who always pushes the right way
    M_true = smt.M_TOOL_FROM_MOUSE
    state = {"axes": np.zeros(6)}

    def notify(i):
        e = np.zeros(3)
        e[i] = 1.0
        state["axes"] = np.concatenate([M_true.T @ e * 0.9, np.zeros(3)])   # puck axes = M^T tool axes

    M, ok, msg = cw.mouse_map_wizard(s, None, log=lambda *a: None, read_fn=lambda: state["axes"],
                                     notify=notify, timeout=2.0)
    print(f"MOUSEMAP ok={ok} ({msg}), matches truth: {np.allclose(M, M_true)}")
    assert ok and np.allclose(M, M_true)

    # IMU mount fit recovers a deliberately rotated IMU
    R_true = exp_rot(np.array([0.3, -1.2, 0.7]))       # arbitrary mounting rotation
    imu = wt901c.FakeIMU(lambda: true_T(s, robot)[:3, :3], R_true, s.up, noise_deg=0.05)
    level = wt901c.ImuLevel(a_up_tool=A_UP_TOOL)
    rms = cw.imu_mount_fit(s, imu, level, log=lambda *a: None)
    e_deg = math.degrees(np.linalg.norm(log_rot(level.R_tool_imu @ R_true.T)))
    print(f"IMUFIT R_tool_imu {e_deg:.2f} deg off the truth (rms {rms:.2f} deg)")
    assert e_deg < 3.0                                   # sag leaks in a little; direction is what matters


def test_tag_detector_render():
    """Render tag 5 at a known pose with OpenCV and check TagDetector's pose."""
    import cv2
    intr = vd.Intrinsics(fx=600.0, fy=600.0, cx=424.0, cy=240.0, width=848, height=480, dist=np.zeros(5))
    det = vd.TagDetector(intr, tag_size_m=0.03)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(dic, 5, 200)
    tag = cv2.copyMakeBorder(tag, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)   # white quiet zone
    # true pose: 15 cm away, offset, tilted 12 deg
    R_true = exp_rot(np.array([math.radians(12.0), math.radians(-7.0), math.radians(20.0)])) @ np.diag([1.0, -1.0, -1.0])
    t_true = np.array([0.02, -0.015, 0.15])
    s_ = 0.015
    obj = np.array([[-s_, s_, 0], [s_, s_, 0], [s_, -s_, 0], [-s_, -s_, 0]], np.float32)
    rvec, _ = cv2.Rodrigues(R_true)
    img_pts, _ = cv2.projectPoints(obj, rvec, t_true, intr.K, np.zeros(5))
    src = np.array([[60, 60], [260, 60], [260, 260], [60, 260]], np.float32)   # tag corners in the tag image (TL,TR,BR,BL)
    Hm = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
    frame = cv2.warpPerspective(tag, Hm, (848, 480), borderValue=255)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    out = det.detect(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    assert 5 in out, f"tag not detected: {list(out)}"
    T = out[5].T_cam_tag
    e_mm = np.linalg.norm(T[:3, 3] - t_true) * 1e3
    e_deg = math.degrees(np.linalg.norm(log_rot(T[:3, :3] @ R_true.T)))
    print(f"TAG    rendered tag 5 recovered: {e_mm:.2f} mm / {e_deg:.2f} deg off, reproj {out[5].reproj_err_px:.2f} px")
    assert e_mm < 2.0 and e_deg < 2.0




def test_grid(tmpdir):
    """Teach slots 1, 2, 7 of a 6x4 bed (139 x 96 mm), pick at slot 1, place at slot 8."""
    import grid as gridmod
    scfg = StreamConfig()
    T_tag = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])
    # bed axes in the base frame: columns along base +Z, rows along base -Y (world up = +X)
    p1 = np.array([-0.25, -0.10, 0.30])
    ax, ay = np.array([0, 0, 1.0]), np.array([0, -1.0, 0])
    robot = FakeRobot(level_q(p1), lag=0.05, joint_offset=OFFSET)
    s = NeroStreamer(robot, scfg)
    cam0 = vd.FakeCamera(lambda: true_T(s, robot), T_TOOL_CAM, {})
    for name, slot, p in (("st_01", 1, p1), ("st_02", 2, p1 + 0.139 * ax), ("st_07", 7, p1 + 0.096 * ay)):
        s.move_line(p, lp.YAW_REF, v=0.3)
        s.hold(0.3)
        cam0.tags[slot] = true_T(s, robot) @ T_TOOL_CAM @ T_tag          # a tag next to each nest
        d = cam0.detect()[slot]
        st = stn.make_station(name, s.q_cmd, s.p, s.R, True, (slot, 0.02, d.T_cam_tag, d.reproj_err_px))
        if slot == 1:
            s.move_tool(dp_tool=-A_UP_TOOL * 0.05, v=0.15)
            s.hold(0.3)
            stn.set_approach(st, s.p, s.R)
            s.move_tool(dp_tool=A_UP_TOOL * 0.05, v=0.15)
        st.save(tmpdir)
    steps = [{"grid": "rack", "origin": "st_01", "col_ref": "st_02", "row_ref": "st_07", "cols": 6, "rows": 4},
             {"goto": "st_01"}, {"align": "rack", "slot": 1}, {"approach": "rack", "slot": 1, "speed": 0.1},
             {"gripper": "close", "wait": 0.1}, {"retreat": "rack", "slot": 1, "speed": 0.15},
             {"goto": "rack", "slot": 8, "speed": 0.25}, {"align": "rack", "slot": 8},
             {"approach": "rack", "slot": 8, "speed": 0.1}, {"gripper": "open", "wait": 0.1},
             {"retreat": "rack", "slot": 8, "speed": 0.15}]
    robot, cam, imu = run_demo.build_fake_world(scfg, ["st_01", "st_02", "st_07"], OFFSET, T_TOOL_CAM, scfg.up,
                                                tmpdir, grid_steps=[steps[0]])
    s = NeroStreamer(robot, scfg)
    msgs = []
    demo = run_demo.Demo(s, cam.detect, T_TOOL_CAM, None, None, None, log=msgs.append, stations_dir=tmpdir)
    ok = demo.run(steps)
    g = demo.grids["rack"]
    # where should slot 10's grasp be? origin grasp shifted by exactly one column + one row
    d8 = g.station(8)
    T_expect = make_T(lp.YAW_REF, p1 + 0.139 * ax * 1 + 0.096 * ay * 1)   # slot 8 = row 1, col 1
    aligns = [r for r in demo.report if r["step"] == "align" and "station" in r]
    print(f"GRID   ok={ok}; pitch measured {g.pitch_meas[0]*1e3:.1f} x {g.pitch_meas[1]*1e3:.1f} mm; "
          f"slot 8 → tag {d8.anchor.tag_id}, p {np.round(d8.p_np, 3)}; aligns: " +
          ", ".join(f"{r['station']} {r['iters']} it {r['final_mm']:.2f} mm" for r in aligns))
    assert ok and all(r["ok"] for r in aligns) and d8.anchor.tag_id == 8
    assert np.allclose(d8.p_np, T_expect[:3, 3], atol=0.004)

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_tag_detector_render()
        test_leveling()
        test_align_and_approach(tmp)
        test_wizards()
        test_demo_runner(tmp)
        test_grid(tmp)
    print("all demo checks passed")
