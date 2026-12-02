#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isaac Sim side of the UDP bridge: drives the Nero articulation from the
PC stack (spacemouse_teleop.py --sim, run_demo.py --sim).

Prepare once (Isaac Sim GUI):
    File ▸ Import ▸ URDF  →  src/orientation_constrained_nero_ctrl/assets/nero/urdf/nero_description.urdf
      (fix base, position drive, stiffness ~1e4, damping ~1e3, merge fixed joints OFF)
    rotate the robot so base +X points up if you want the sideways mount reproduced
    File ▸ Save As  →  ~/nero_sim/nero.usd
    (optional) add a cube with an AprilTag texture on the bench, and a camera prim
    under /World/nero/link7 for the D405 — tools/make_tags.py prints the tags.

Run (Isaac Sim python, 4.5 / 5.x):
    ~/isaacsim/python.sh tools/isaac_nero_bridge.py --usd ~/nero_sim/nero.usd --prim /World/nero
    ~/isaacsim/python.sh tools/isaac_nero_bridge.py --usd ... --offset 0 0.012 0 0.018 0 0.02 0.01
then on the PC:
    python src/teleop/spacemouse_teleop.py --sim --free
    python src/demo/run_demo.py --recipe src/data/recipes/demo1.json --sim --yes

--offset adds hidden joint offsets to what is REPORTED (encoder) vs what is
simulated, i.e. backlash/sag: the FK of the reported joints is off by that much,
exactly like the real arm, so IMU leveling and camera alignment can be tested.
"""
import argparse
import json
import socket

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--prim", default="/World/nero", help="articulation root prim path")
ap.add_argument("--port", type=int, default=5800)
ap.add_argument("--hz", type=float, default=200.0, help="physics rate")
ap.add_argument("--offset", type=float, nargs=7, default=None, help="hidden joint offsets [rad]")
ap.add_argument("--headless", action="store_true")
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": a.headless})

import numpy as np  # noqa: E402

try:                                                   # Isaac Sim 4.5 / 5.x
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation as Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
except ImportError:                                    # Isaac Sim 4.0-4.2
    from omni.isaac.core import World
    from omni.isaac.core.articulations import Articulation
    from omni.isaac.core.utils.stage import add_reference_to_stage

world = World(physics_dt=1.0 / a.hz, rendering_dt=1.0 / 60.0, stage_units_in_meters=1.0)
add_reference_to_stage(usd_path=a.usd, prim_path="/World")
robot = Articulation(prim_path=a.prim, name="nero")
world.scene.add(robot)
world.reset()
robot.initialize()
n = robot.num_dof
names = list(robot.dof_names)
print(f"[isaac-bridge] articulation {a.prim}: {n} dof {names}")
# use the first 7 revolute joints in URDF order (joint1..joint7); the gripper, if any, is left alone
arm_idx = [i for i, nm in enumerate(names) if nm.startswith("joint")][:7]
assert len(arm_idx) == 7, f"expected joint1..joint7 in {names}"
offset = np.zeros(7) if a.offset is None else np.asarray(a.offset, float)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", a.port))
sock.setblocking(False)
print(f"[isaac-bridge] listening on udp://0.0.0.0:{a.port}")

target = robot.get_joint_positions()[arm_idx].copy()
while app.is_running():
    # drain the socket: apply the newest command, answer every get
    while True:
        try:
            data, addr = sock.recvfrom(4096)
        except BlockingIOError:
            break
        msg = json.loads(data.decode())
        if "cmd" in msg:
            target = np.asarray(msg["cmd"], float) - offset       # the sim moves to cmd - offset …
        if "get" in msg:
            q = robot.get_joint_positions()[arm_idx] + offset       # … and reports q + offset
            sock.sendto(json.dumps({"q": q.tolist(), "t": world.current_time}).encode(), addr)
    full = robot.get_joint_positions()
    full[arm_idx] = target
    robot.set_joint_position_targets(full)
    world.step(render=not a.headless)
app.close()
