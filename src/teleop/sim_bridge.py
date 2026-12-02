#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UDP bridge so the whole stack (teleop, wizards, demo) can drive a simulated
Nero in Isaac Sim instead of the real arm — same code, `--sim` flag.

Our side (this module)                 Isaac Sim side (tools/isaac_nero_bridge.py)
    UdpRobot.move_j(q)   --JSON-->       applies joint position targets
    UdpRobot.get_joint_angles() <--JSON-- replies with the measured joints
                                         (+ optional hidden offsets = backlash)

Protocol: one UDP datagram per message, JSON.
    {"cmd": [q1..q7]}                    PC → sim, every control cycle
    {"get": 1}                           PC → sim
    {"q": [q1..q7], "t": sim_time}       sim → PC

The same interface works for any simulator (PyBullet, MuJoCo, Gazebo): keep
the JSON, replace the Isaac script.
"""
from __future__ import annotations

import json
import socket
import time

import numpy as np


class UdpRobot:
    """Duck-typed like pyAgxArm's robot for what NeroStreamer needs."""

    joint_nums = 7

    class _Msg:
        def __init__(self, v):
            self.msg = v

    def __init__(self, host="127.0.0.1", port=5800, timeout=0.05):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self._q = None
        self.n_timeouts = 0
        # handshake
        for _ in range(40):
            if self.get_joint_angles() is not None:
                break
            time.sleep(0.1)
        else:
            raise SystemExit(f"no simulator answering on udp://{host}:{port} — start tools/isaac_nero_bridge.py")

    def _rx(self):
        try:
            data, _ = self.sock.recvfrom(4096)
        except socket.timeout:
            self.n_timeouts += 1
            return None
        return json.loads(data.decode())

    def get_joint_angles(self):
        self.sock.sendto(b'{"get": 1}', self.addr)
        msg = self._rx()
        if msg is None or "q" not in msg:
            return None if self._q is None else self._Msg(list(self._q))
        self._q = np.asarray(msg["q"], float)
        return self._Msg(list(self._q))

    def move_j(self, joints):
        self.sock.sendto(json.dumps({"cmd": [float(x) for x in joints]}).encode(), self.addr)

    move_js = move_j

    def set_speed_percent(self, p):
        pass

    def enable(self):
        return True

    def set_motion_mode(self, *_):
        pass

    def set_auto_set_motion_mode_enabled(self, *_):
        pass
