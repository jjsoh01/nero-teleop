"""Distributed vision (Jetson grabs, PC detects) without hardware.

    ~/venv/bin/python -m unittest tests.test_vision_distributed -v

The "Jetson" side runs in this process (RemoteCameraWorker + SyntheticSource, a
rendered AprilTag scene with a depth plane); the "PC" side is tools/vision_pc.py
started as a SEPARATE process (exactly what runs on the desktop), or an in-process
VisionNode where a stub plate detector is needed. Covers: frame → result round trip
and pose accuracy, no stale frames after a scene change, slow PC (timeouts, never an
old frame), PC killed / frozen (control loop keeps its rate, vision moves refuse),
reconnect, plate answers bound to one post-stop frame, depth guard on local raw depth.
"""
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path[:0] = [str(SRC / "demo"), str(SRC / "teleop")]
import vision_link as vl  # noqa: E402
import vision_remote as vr  # noqa: E402
from vision_node import VisionNode  # noqa: E402
from vision_d405 import Intrinsics, NoView, TagDetector, TagSizes  # noqa: E402
from nero_stream import make_T, exp_rot, log_rot  # noqa: E402

PY = sys.executable
SIZES = {"default": 0.024, "candidates": [0.015, 0.024, 0.032]}
T_TRUE = make_T(np.diag([1.0, -1.0, -1.0]), [0.01, -0.005, 0.15])


def quiet(*_):
    pass


def wait_until(pred, timeout):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


def start_pc(port, *extra):
    return subprocess.Popen([PY, "-u", str(ROOT / "tools" / "vision_pc.py"), "--jetson", f"127.0.0.1:{port}", *extra],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_pc(p):
    if p.poll() is None:
        p.send_signal(signal.SIGCONT)
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()


def pose_err(T, T_ref):
    return np.linalg.norm(T[:3, 3] - T_ref[:3, 3]) * 1e3, math.degrees(np.linalg.norm(log_rot(T[:3, :3] @ T_ref[:3, :3].T)))


# ============================================================================ no sockets
class LinkPieces(unittest.TestCase):
    def test_align_identity_is_exact(self):
        intr = Intrinsics(640, 640, 640, 360, 1280, 720, np.zeros(5))
        raw = np.random.default_rng(0).integers(0, 5000, (720, 1280)).astype(np.uint16)
        out = vl.align_depth_to_color(raw, 1e-4, intr, intr, np.eye(4))
        np.testing.assert_array_equal(out, raw.astype(np.float32) * np.float32(1e-4))

    def test_align_reprojects_with_extrinsics(self):
        # depth camera 848x480 with its own K, 15 mm to the side of the colour camera; a plane at 0.2 m
        d_intr = Intrinsics(420, 420, 424, 240, 848, 480, np.zeros(5))
        c_intr = Intrinsics(640, 640, 640, 360, 1280, 720, np.zeros(5))
        T_cd = make_T(np.eye(3), [0.015, 0.0, 0.0])                       # depth point → colour frame
        raw = np.full((480, 848), 2000, np.uint16)                         # 0.2 m everywhere (depth frame)
        out = vl.align_depth_to_color(raw, 1e-4, d_intr, c_intr, T_cd)
        self.assertAlmostEqual(float(np.median(out[200:520, 400:880])), 0.2, places=5)
        # the visible region shifts by fx * 15 mm / 0.2 m = 48 px in the colour image
        cols = np.where(out[360] > 0)[0]
        x_left = 640 + 640 * ((0 - 424) / 420 * 0.2 + 0.015) / 0.2
        self.assertLess(abs(cols.min() - x_left), 2.0)

    def test_color_codecs_and_detections_round_trip(self):
        src = vr.SyntheticSource(fps=1000)
        color, depth = src.frames()
        h, b = vl.encode_color(color, "raw")
        np.testing.assert_array_equal(vl.decode_color(h, memoryview(b).cast("B").tobytes()), color)
        h, b = vl.encode_color(color, "jpeg", 95)
        jpg = vl.decode_color(h, b.tobytes())
        self.assertEqual(jpg.shape, color.shape)
        det = TagDetector(src.color_intr, SIZES)
        for img in (color, jpg):                                           # the tag survives q95 JPEG
            tags = det.detect(img, depth.astype(np.float32) * 1e-4)
            mm, deg = pose_err(tags[7].T_cam_tag, T_TRUE)
            self.assertLess(mm, 0.5)
            self.assertLess(deg, 0.5)
        back = vl.detections_from_wire(vl.detections_to_wire(tags, det.size_for))
        np.testing.assert_allclose(back[7].T_cam_tag, tags[7].T_cam_tag)
        self.assertEqual(det.resolved[7], 0.024)

    def test_local_worker_returns_noview_when_the_camera_stalls(self):
        import vision_d405 as vd

        class Stalled:
            def frames(self):
                time.sleep(5)

            def close(self):
                pass
        w = vd.CameraWorker(Stalled(), Mock())
        t0 = time.monotonic()
        tags = w.detect(timeout=0.3)
        self.assertTrue(getattr(tags, "unavailable", False))
        self.assertFalse(tags)
        self.assertLess(time.monotonic() - t0, 0.6)
        self.assertFalse(w.health()[0])
        w._stop.set()


class GuardsAndDescent(unittest.TestCase):
    def test_servo_descend_stops_on_noview(self):
        import visual_align as va
        st = SimpleNamespace(grasp_view=SimpleNamespace(anchor=None, all_anchors=[]),
                             T_pre_grasp=np.eye(4), T_pre_grasp_np=make_T(np.eye(3), [0, 0, 0.03]))
        streamer = Mock()
        r = va.servo_descend(streamer, lambda: NoView("PC link down"), st, np.eye(4), log=quiet)
        self.assertFalse(r["ok"])
        self.assertIn("vision unavailable", r["reason"])
        streamer.move_tool.assert_not_called()

    def test_align_reports_vision_unavailable(self):
        import visual_align as va
        st = SimpleNamespace(anchor=SimpleNamespace(tag_id=7), anchors=[], locked=True, name="pick_7")
        res = va.align(Mock(R=np.eye(3), p=np.zeros(3)), lambda: NoView("stale"), st, np.eye(4), log=quiet)
        self.assertFalse(res.ok)
        self.assertIn("vision unavailable", res.reason)

    def test_depth_guard_refuses_without_fresh_depth(self):
        import depth_guard as dg
        import visual_align as va
        stale = Mock(spec=["latest_cloud_cam"])
        stale.latest_cloud_cam.return_value = (np.zeros((10, 3)), time.monotonic() - 2.0)
        s = Mock(q_meas=np.zeros(7), up=np.array([1.0, 0, 0]), p=np.zeros(3), R=np.eye(3))
        s.fk.return_value = (np.eye(3), np.zeros(3))
        g = dg.DepthGuard(stale, np.eye(4), s, log=quiet)
        top, n = g.clearance(np.zeros(3), np.array([0, 0.2, 0]))
        self.assertEqual(n, -1)
        self.assertTrue(g.abort_fn(np.array([0, 1.0, 0]))())               # the move stops
        s.p = np.zeros(3)
        ok, why = va.transit_to(s, np.array([0.0, 0.2, 0.0]), np.eye(3), 0.1, g, log=quiet)
        self.assertFalse(ok)
        self.assertIn("blocked by the depth guard", why)
        s.move_line.assert_not_called()

    def test_plate_approach_stops_when_the_pc_is_gone(self):
        import plate_vision as plate
        cam = Mock(mode="remote")
        cam.plate_snapshot.side_effect = vr.VisionUnavailable("vision PC not connected")
        st = SimpleNamespace(name="pick_2", plate_reference=dict(center=[0., 0., 0.], axis=[1., 0., 0.], roi=[0, 0, 9, 9],
                                                                 rim_mm=1, size_mm=[128, 86]),
                             T_pre_grasp_np=np.eye(4), anchor=SimpleNamespace(tag_id=2))
        streamer = Mock(R=np.eye(3), up=np.array([0., 0., 1.]))
        streamer.hold.return_value = 0.0
        msgs = []
        with patch.object(plate, "apply_relative", return_value=True) as descend:
            self.assertFalse(plate.approach(vr.RemotePlate(), cam, streamer, np.eye(4), st, .01, msgs.append))
            descend.assert_not_called()
        streamer.move_tool.assert_not_called()
        self.assertIn("not connected", msgs[-1])


# ============================================================================ two processes
class TwoProcesses(unittest.TestCase):
    def setUp(self):
        self.src = vr.SyntheticSource(fps=30)
        self.cam = vr.RemoteCameraWorker(self.src, TagSizes(SIZES), ("127.0.0.1", 0), fps=15, timeout=1.5, log=quiet)
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            stop_pc(p)
        self.cam.close()

    def pc(self, *extra):
        p = start_pc(self.cam.port, *extra)
        self.procs.append(p)
        return p

    def test_round_trip_pose_and_ids(self):
        self.pc()
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20), self.cam.health())
        t_call = time.monotonic()
        tags = self.cam.detect()
        self.assertIn(7, tags)
        mm, deg = pose_err(tags[7].T_cam_tag, T_TRUE)
        self.assertLess(mm, 0.5)
        self.assertLess(deg, 0.5)
        frame, depth, tags2, t_grab = self.cam.latest_frame()
        self.assertGreaterEqual(t_grab, t_call)                     # result belongs to a frame grabbed after the call
        self.assertEqual(frame.shape, (720, 1280, 3))
        self.assertEqual(self.cam.sizes.size_known(7), 0.024)       # identified on the PC, known on the Jetson
        time.sleep(1.0)
        s = self.cam.stats.summary()
        self.assertGreater(s["result_fps"], 3)
        self.assertLessEqual(s["result_fps"], 16.5)                 # --vision-fps cap
        self.assertGreater(s["lat_ms_mean"], 0)

    def test_jpeg_colour_round_trip(self):
        self.cam.close()
        self.cam = vr.RemoteCameraWorker(self.src, TagSizes(SIZES), ("127.0.0.1", 0), fps=15, color_enc="jpeg",
                                         jpeg_quality=95, log=quiet)
        self.pc()
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20))
        mm, deg = pose_err(self.cam.detect()[7].T_cam_tag, T_TRUE)
        self.assertLess(mm, 0.5)
        self.assertLess(deg, 0.5)

    def test_scene_change_never_returns_the_old_view(self):
        self.pc()
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20))
        T_new = make_T(exp_rot(np.array([0, 0, math.radians(10)])) @ np.diag([1.0, -1.0, -1.0]), [-0.02, 0.01, 0.18])
        # the same detector run locally on the same rendered image = what local mode would report
        # (a small fronto-parallel tag has a few degrees of PnP tilt ambiguity — that is the detector,
        # the align code averages it; here the PC must simply agree with the local run)
        local = TagDetector(self.src.color_intr, SIZES)
        new_c, new_d = vr.render_tag_scene(self.src.color_intr, {7: (0.024, T_new)})
        T_local = local.detect(new_c, new_d.astype(np.float32) * 1e-4)[7].T_cam_tag
        for _ in range(3):
            self.src.set_tags({7: (0.024, T_new)})
            tags = self.cam.detect()                                # first call after the change
            self.assertLess(pose_err(tags[7].T_cam_tag, T_new)[0], 1.0)        # the NEW view ...
            self.assertGreater(pose_err(tags[7].T_cam_tag, T_TRUE)[0], 20.0)   # ... not the old one
            mm, deg = pose_err(tags[7].T_cam_tag, T_local)
            self.assertLess(mm, 0.01)
            self.assertLess(deg, 0.01)
            self.src.set_tags({7: (0.024, T_TRUE)})
            tags = self.cam.detect()
            self.assertLess(pose_err(tags[7].T_cam_tag, T_TRUE)[0], 0.5)

    def test_slow_pc_times_out_and_never_serves_old_frames(self):
        self.pc("--debug-delay", "0.8")
        self.assertTrue(wait_until(lambda: self.cam._conn is not None and self.cam._res is not None, 20))
        t0 = time.monotonic()
        tags = self.cam.detect(timeout=0.4)
        self.assertTrue(getattr(tags, "unavailable", False))
        self.assertIn("no PC result", tags.reason)
        self.assertLess(time.monotonic() - t0, 0.7)
        t_call = time.monotonic()
        tags = self.cam.detect(timeout=4.0)                         # waits ~2 PC cycles for a frame grabbed after t_call
        self.assertIn(7, tags)
        self.assertGreaterEqual(self.cam.latest_frame()[3], t_call)
        time.sleep(1.0)
        self.assertLessEqual(self.cam.n_sent - self.cam.stats.n_done, 1)  # at most one frame in flight, nothing queued

    def test_pc_killed_then_restarted(self):
        p = self.pc()
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20))
        p.kill()
        p.wait()
        self.assertTrue(wait_until(lambda: not self.cam.health()[0], 3.0))
        t0 = time.monotonic()
        tags = self.cam.detect(timeout=0.5)
        self.assertTrue(getattr(tags, "unavailable", False))
        self.assertLess(time.monotonic() - t0, 0.8)
        with self.assertRaises(vr.VisionUnavailable):
            self.cam.plate_snapshot((0, 0, 50, 50), after=time.monotonic(), timeout=0.5)
        self.pc()                                                    # PC back: the Jetson accepts it again
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20), self.cam.health())
        self.assertIn(7, self.cam.detect())
        self.assertEqual(self.cam.n_conn, 2)

    def test_control_loop_keeps_its_rate_while_the_pc_is_frozen(self):
        """SIGSTOP = PC hung / cable pulled without a FIN: the 100 Hz teleop loop must not wait on it."""
        import spacemouse_teleop as smt
        import arm_models as am
        from nero_stream import NeroStreamer, StreamConfig, FakeRobot
        from setup_store import Setup
        p = self.pc()
        self.assertTrue(wait_until(lambda: self.cam.health()[0], 20))
        p.send_signal(signal.SIGSTOP)
        setup = Setup(path="/tmp/nero_setup_vision_test.json", arm="nero")
        model = am.MdhModel("nero")
        R_down = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
        q0, ok = model.ik_global(np.array([-0.30, 0.0, 0.40]), R_down, n_restarts=32)
        self.assertTrue(ok)
        robot = FakeRobot(q0, lag=0.05)
        s = NeroStreamer(robot, StreamConfig(up=setup.up.copy()), model=model)
        mouse = Mock(last_t=time.monotonic())
        mouse.read.side_effect = lambda: (setattr(mouse, "last_t", time.monotonic()) or
                                          (np.array([0.3, 0, 0, 0, 0, 0.2]), [0, 0]))
        tele = smt.SpaceMouseTeleop(s, mouse, smt.TeleopConfig(M=setup.M), keys=None, hud=True,
                                    camera=self.cam, detector=self.cam.sizes, T_tool_cam=setup.T_tool_cam)
        out = []
        with patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):
            tele.run(seconds=3.0)                                   # HUD (health + stats) and overlay every cycle
        n_cycles = int(next(l for l in out if "stopped after" in l).split("stopped after ")[1].split()[0])
        self.assertGreater(n_cycles, 270)
        self.assertLess(tele.late_max, 0.05, f"worst cycle start {tele.late_max*1e3:.1f} ms late")
        self.assertTrue(any("VISION DOWN" in l for l in out))
        self.assertFalse(tele._vision_ok("test"))                   # vision moves refuse with a reason


class PlateOverTheLink(unittest.TestCase):
    """In-process PC node with a stub plate detector (FastSAM itself is not needed here)."""

    def run_node(self, plate):
        src = vr.SyntheticSource(fps=30)
        cam = vr.RemoteCameraWorker(src, TagSizes(SIZES), ("127.0.0.1", 0), fps=15, log=quiet)
        node = VisionNode(f"127.0.0.1:{cam.port}", plate, "stub.pt", "cpu", log=quiet)
        th = threading.Thread(target=node.run, daemon=True)
        th.start()
        self.addCleanup(lambda: (setattr(node, "stop", True), cam.close()))
        self.assertTrue(wait_until(lambda: cam.health()[0], 10))
        self.assertTrue(wait_until(lambda: "plate" in cam.pc_caps, 5))
        return cam

    def test_tags_and_rim_from_one_frame_after_the_stop(self):
        seen = []

        class Stub:
            def outline(self, frame, roi):
                seen.append(frame.shape)
                return np.array([[100, 100], [300, 100], [300, 250], [100, 250]], float)
        cam = self.run_node(Stub())
        stopped_at = time.monotonic()
        tags, quad, t_grab, fid = cam.plate_snapshot((90, 90, 220, 170), after=stopped_at, timeout=5)
        self.assertGreater(t_grab, stopped_at)
        self.assertIn(7, tags)
        self.assertEqual(quad.shape, (4, 2))
        self.assertEqual(len(seen), 1)                              # FastSAM ran once, on the requested frame only
        self.assertEqual(cam._sent[fid][0], t_grab)                 # tags + rim belong to the frame with that id

    def test_pc_rejection_is_a_plate_error(self):
        import plate_vision as plate

        class Stub:
            def outline(self, frame, roi):
                raise plate.PlateError("full rectangular rim not visible")
        cam = self.run_node(Stub())
        with self.assertRaisesRegex(plate.PlateError, "rim not visible"):
            cam.plate_snapshot((90, 90, 220, 170), after=time.monotonic(), timeout=5)

    def test_no_model_on_the_pc(self):
        cam = self.run_node(None)
        with self.assertRaisesRegex(vr.VisionUnavailable, "without --plate-model"):
            cam.plate_snapshot((0, 0, 50, 50), after=time.monotonic(), timeout=2)


class DepthOnTheJetson(unittest.TestCase):
    def test_guard_cloud_is_local_and_survives_a_dead_link(self):
        import depth_guard as dg
        src = vr.SyntheticSource(fps=30)
        cam = vr.RemoteCameraWorker(src, TagSizes(SIZES), ("127.0.0.1", 0), log=quiet)   # no PC at all
        self.addCleanup(cam.close)
        self.assertTrue(wait_until(lambda: cam.latest_cloud_cam()[0] is not None, 5))
        pts, t = cam.latest_cloud_cam(stride=6)
        self.assertGreater(len(pts), 1000)
        self.assertAlmostEqual(float(np.median(pts[:, 2])), 0.15, places=3)
        s = Mock(q_meas=np.zeros(7), up=np.array([0, 0, -1.0]), p=np.zeros(3))
        s.fk.return_value = (np.eye(3), np.zeros(3))
        g = dg.DepthGuard(cam, np.eye(4), s, log=quiet)
        self.assertIsNotNone(g.points_base())
        self.assertFalse(cam.health()[0])                          # tags would refuse, the guard still sees


if __name__ == "__main__":
    unittest.main()
