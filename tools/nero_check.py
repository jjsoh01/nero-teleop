#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nero first-connection check over CAN (pyAgxArm, no nero-control needed).

    python tools/nero_check.py                      # read-only: firmware, mode, joints, flange pose, enable flags
    python tools/nero_check.py --watch              # same, refreshed at 5 Hz (move the arm by hand, read joints)
    python tools/nero_check.py --normal-mode        # leave linkage/teaching mode -> normal CAN control (no enable)
    python tools/nero_check.py --enable             # normal mode + enable the motors (brakes release, arm HOLDS pose)
    python tools/nero_check.py --disable            # disable the motors (brakes engage)

Nothing here moves the arm. `--enable` only makes the joints hold their current
position, which is what the teleop does on start-up as well.
"""
import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src", "teleop"))
import arm_models as am  # noqa: E402


def show(robot, model):
    st = am.nero_status(robot)
    ja = robot.get_joint_angles()
    q = None if ja is None else np.asarray(ja.msg, float)
    print(f"ctrl_mode  {st['ctrl_mode']}   arm_status {st['arm_status']}   motion {st.get('motion_status', '?')}")
    print(f"enabled    {st['enabled']}   fps {robot.get_fps():.0f}")
    if q is not None:
        print(f"joints deg {np.round(np.degrees(q), 1)}")
        lo, hi = np.degrees(model.lo), np.degrees(model.hi)
        margin = np.minimum(np.degrees(q) - lo, hi - np.degrees(q))
        if margin.min() < 5:
            print(f"           ! joint {int(np.argmin(margin)) + 1} within {margin.min():.1f} deg of its limit")
        R, p = model.fk_flange(q)
        fp = robot.get_flange_pose()
        print(f"flange xyz (our MDH)  {np.round(p, 4)}")
        if fp is not None:
            print(f"flange xyz (controller) {np.round(fp.msg[:3], 4)}   rpy {np.round(fp.msg[3:], 3)}")
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--can", default="can0")
    ap.add_argument("--fw", default="auto")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--normal-mode", action="store_true")
    ap.add_argument("--enable", action="store_true")
    ap.add_argument("--disable", action="store_true")
    a = ap.parse_args()

    model = am.MdhModel("nero")
    if a.enable:
        robot = am.connect_nero(a.can, a.fw, speed_percent=20, enable=True)
        show(robot, model)
        return
    robot = am.connect_nero(a.can, a.fw, enable=False) if a.normal_mode else _connect_readonly(a.can, a.fw)
    try:
        fw = robot.get_firmware()
        print(f"firmware   {fw.get('software_version') if fw else '?'}")
    except Exception:  # noqa: BLE001
        pass
    if a.disable:
        robot.disable()
        time.sleep(0.5)
    show(robot, model)
    if a.watch:
        try:
            while True:
                time.sleep(0.2)
                print("\033[6A", end="")
                show(robot, model)
        except KeyboardInterrupt:
            print()


def _connect_readonly(can, fw):
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, NeroFW  # noqa: WPS433
    cfg = create_agx_arm_config(robot="nero", firmeware_version=getattr(NeroFW, am.NERO_FW.get(fw, "DEFAULT")),
                                interface="socketcan", channel=can)
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    time.sleep(0.6)
    if not robot.is_ok():
        raise SystemExit(f"no CAN traffic on {can}")
    return robot


if __name__ == "__main__":
    main()
