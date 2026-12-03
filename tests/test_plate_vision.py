"""Offline regressions for the markerless pick branch (no model, D405, or arm)."""
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "demo"), str(SRC / "teleop")]
import plate_vision as plate
from nero_stream import exp_rot, make_T
from vision_d405 import Intrinsics


class PlateChecks(unittest.TestCase):
    def test_oblique_camera_and_tag_at_different_height(self):
        intr = Intrinsics(630, 628, 640, 360, 1280, 720, np.array([.02, -.01, 0., 0., 0.]))
        R = exp_rot(np.array([math.radians(150), 0., 0.]))
        origin = np.array([.015, .06, .21])
        T = make_T(R, origin)
        corners = np.array([[-.064, -.043, 0], [.064, -.043, 0], [.064, .043, 0], [-.064, .043, 0]])
        xyz = (corners - origin) @ R
        image, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), intr.K, intr.dist)
        tag = (np.array([.08, 0, -.017]) - origin) @ R
        # Either winding or starting corner must yield the same physical pose.
        for shape in (image, image[::-1], np.roll(image, 1, axis=0)):
            center, axis = plate.metric_pose(shape, intr, T, tag, np.array([0, 0, 1]), 17, [128, 86])
            np.testing.assert_allclose(center, 0, atol=1e-7)
            self.assertAlmostEqual(abs(axis[0]), 1)
        with self.assertRaises(plate.PlateError):
            plate.metric_pose(image, intr, T, tag, np.array([0, 0, 1]), 17, [90, 86])

    def test_rotation_about_off_center_plate(self):
        up = np.array([0., 0., 1.])
        yaw = math.radians(3)
        R = exp_rot(up*yaw)
        ref = dict(center=[.07, -.02, .02], axis=[1., 0., 0.])
        displacement = np.array([.002, -.004, 0])
        center = R @ ref["center"] + displacement
        delta, rot = plate.correction(center, -R[:, 0], ref, up)
        np.testing.assert_allclose(delta, displacement, atol=1e-7)
        np.testing.assert_allclose(rot, up*yaw)
        with self.assertRaises(plate.PlateError):
            plate.correction(center + .05, R[:, 0], ref, up)

    def test_approach_verifies_before_descent(self):
        st = SimpleNamespace(name="pick_2", plate_reference=dict(center=[0., 0., 0.], axis=[1., 0., 0.]),
                             T_pre_grasp_np=np.eye(4))
        streamer = Mock(R=np.eye(3), up=np.array([0., 0., 1.]))
        streamer.hold.return_value = 0.0
        streamer.move_tool.return_value = True
        bad = (np.array([.003, 0., 0.]), np.array([1., 0., 0.]))
        good = (np.zeros(3), bad[1])
        for observations, success in (([bad, good], True), ([bad, bad], False),
                                      ([plate.PlateError("no tag")], False)):
            with patch.object(plate, "observe", side_effect=observations), \
                 patch.object(plate, "apply_relative", return_value=True) as descend:
                self.assertEqual(plate.approach(None, None, streamer, np.eye(4), st, .01, lambda x: None), success)
                self.assertEqual(descend.called, success)

    def test_recipe_does_not_grip_after_failed_plate_approach(self):
        from run_demo import Demo
        streamer = Mock()
        streamer.hold.return_value = 0.0
        demo = Demo(streamer, None, np.eye(4), gripper=Mock(), log=lambda _: None)
        st = SimpleNamespace(name="pick_2", T_pre_grasp=np.eye(4), plate_reference={"roi": [0, 0, 1, 1]})
        demo.stations[st.name] = st
        self.assertFalse(demo.run([{"approach": st.name}, {"gripper": "close"}]))
        demo.gripper.set.assert_not_called()
        streamer.move_tool.assert_not_called()

    def test_no_reused_exposure_after_correction(self):
        cam = Mock()
        cam.latest_frame.return_value = (np.zeros((2, 2, 3)), None, {}, 10.)
        with self.assertRaisesRegex(plate.PlateError, "fresh"):
            plate.observe(Mock(), cam, Mock(), np.eye(4), Mock(), {}, after=10.)


if __name__ == "__main__":
    unittest.main()
