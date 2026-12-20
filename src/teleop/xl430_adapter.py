#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XL430 rack-and-pinion gripper (src/xl430_gripper.py) behind the small
gripper interface the teleop / demo use (set / toggle / is_open / mode / open_m),
with the blocking Dynamixel calls moved to a worker thread so the 100 Hz arm
stream never stalls while the jaws move.

    g = XL430TeleopGripper(port="auto", dxl_id=12, baud=1000000, force_pct=None, object_mm=0.0)
    g.set(False)          # grip (object_mm > 0: close onto the object with the force limit) / close
    g.set(True)           # open fully
    g.jog(+5.0)           # gap +5 mm (needs the mm calibration: setcal --open-mm)
    g.status_line         # "gap 31.2 mm  load 3 %  OPEN" (refreshed by the worker)
    g.close_driver()
"""
from __future__ import annotations

import glob
import os
import queue
import sys
import threading
import time

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def find_openrb_port():
    """/dev/serial/by-id/*ROBOTIS* (OpenRB-150) if present, else the module's auto_port()."""
    cands = sorted(glob.glob("/dev/serial/by-id/*ROBOTIS*")) + sorted(glob.glob("/dev/serial/by-id/*OpenRB*"))
    if cands:
        return os.path.realpath(cands[0])
    import xl430_gripper as xg  # noqa: WPS433
    port = xg.auto_port()
    # an Arduino board is never the gripper: refuse instead of timing out on ID 1 there
    by_id = {os.path.realpath(p): os.path.basename(p) for p in glob.glob("/dev/serial/by-id/*")}
    if "arduino" in by_id.get(os.path.realpath(port), "").lower():
        others = ", ".join(f"{k} ({v})" for k, v in sorted(by_id.items()))
        raise RuntimeError(f"gripper board (OpenRB-150, shows up as /dev/serial/by-id/*ROBOTIS*) not found; "
                           f"only {others or 'no serial devices'} present — check its USB cable, "
                           f"or pass the port explicitly: --xl430 /dev/ttyACMx")
    return port


CLOSE_PWM_PCT = 7.0           # g (no object width): squeeze output %. 2.6 % too weak, 10 % too strong (2026-12-05)


class XL430TeleopGripper:
    mode = "xl430"

    def __init__(self, port="auto", dxl_id=1, baud=57600, force_pct=None, object_mm=0.0,
                 home=True, log=print, stop_load_pct=None, grasp_load_pct=None):
        import xl430_gripper as xg  # noqa: WPS433
        self.xg, self.log = xg, log
        self.port = find_openrb_port() if port in (None, "auto") else port
        kw = xg.cal_config()                     # file defaults < gripper_cal.json < CLI
        if stop_load_pct is not None:
            kw["stop_load_pct"] = float(stop_load_pct)
        if grasp_load_pct is not None:
            kw["grasp_load_pct"] = float(grasp_load_pct)
        if force_pct is not None:
            kw["grip_pwm_pct"] = float(force_pct)
        cfg = xg.GripperConfig(**kw)
        cfg._explicit = set(kw)                  # CLI / cal values are not re-scaled for the motor model
        log(f"[gripper] thresholds: hard-stop load {cfg.stop_load_pct:.0f}% for {cfg.stop_load_hold_s:.2f}s, "
            f"grasp load {min(cfg.grasp_load_pct, cfg.grip_pwm_pct*0.6):.0f}% (grip output {cfg.grip_pwm_pct:.0f}%)")
        self.g = xg.XL430Gripper(self.port, baud, dxl_id, cfg)
        self.g.verbose = False
        self.g.connect()
        self.g.setup()
        self.force_pct = force_pct
        # g without an object width closes fully and keeps pushing at this output limit. It used to be the
        # free-move output (move_pwm_pct) — far too hard (2026-12-05): now CLOSE_PWM_PCT unless --xl430-force.
        self.close_pwm_pct = min(float(force_pct) if force_pct is not None else CLOSE_PWM_PCT, self.g.cfg.move_pwm_pct)
        log(f"[gripper] g closes with output {self.close_pwm_pct:.1f}% (free move {self.g.cfg.move_pwm_pct:.1f}%)")
        self.object_mm = float(object_mm)
        self.is_open = True
        self.grasped = False
        self.busy = False
        self.gap_mm = None                       # last read gap (status, every 0.5 s / after each command)
        self.n_fail = 0                          # commands that failed (also after the retry) — the cycle checks it
        self.status_line = "gripper: connecting"
        self.open_m = (cfg.gap_open_mm or 0.0) * 1e-3
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        if home:
            log(f"[gripper] {self.g.model_name} id {dxl_id} on {self.port} — homing (jaws move to the stops)")
            self._q.put(("home", ()))
        else:
            log(f"[gripper] {self.g.model_name} id {dxl_id} on {self.port} — NOT homed (--xl430-no-home); open/close need a home first")
        self._th.start()

    # ---- teleop interface --------------------------------------------------------
    def set(self, open_):
        self.is_open = bool(open_)
        self._replace_pending(("open" if open_ else "grip", ()))

    def _replace_pending(self, item):
        """Only the newest open/grip waits: a burst of g (2026-12-08: 480 queued, the jaws kept opening and
        closing for minutes) collapses to its last command instead of being played out one by one."""
        with self._q.mutex:
            kept = [x for x in self._q.queue if x[0] not in ("open", "grip", "move_by", "close_full", "gap")]
            self._q.queue.clear()
            self._q.queue.extend(kept)
        self._q.put(item)

    def toggle(self):
        self.set(not self.is_open)

    def jog(self, delta_mm):
        self._q.put(("jog", (float(delta_mm),)))

    def grip(self, object_mm=None, force_pct=None):
        self.is_open = False
        self._replace_pending(("grip", (object_mm, force_pct)))

    def grip_by(self, max_mm, pct=None):
        """Close at most max_mm from the present gap with a capped output (stops on an object; an empty
        gripper just ends max_mm narrower). Cycle pick, 2026-12-18: runs without parts too.
        pct None = the g output (CLOSE_PWM_PCT); the cycle passes its own (faster, 2026-12-20)."""
        self.is_open = False
        self._replace_pending(("move_by", (-float(max_mm), pct)))

    def open_by(self, mm, pct=None):
        """Open at most mm from the present gap with a capped output (inner grip: closed jaws inside a disk lid
        spread against its wall, 2026-12-20). pct None = the g output."""
        self.is_open = True
        self._replace_pending(("move_by", (float(mm), pct)))

    def close_full(self, delay_s=0.0):
        """Jaws together (free move; the output drops to the g output once there so they do not squeeze).
        delay_s: wait this long first (the cycle: the arm is still leaving the last jig, 2026-12-20)."""
        self.is_open = False
        self._replace_pending(("close_full", (float(delay_s),)))

    def set_gap(self, gap_mm):
        """Move to this gap (free move output)."""
        self._replace_pending(("gap", (float(gap_mm),)))

    def close_driver(self):
        self._stop.set()
        self._q.put(("quit", ()))
        self._th.join(timeout=3.0)
        try:
            self.g.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # ---- worker ------------------------------------------------------------------
    def _run(self):
        t_status = 0.0
        while not self._stop.is_set():
            try:
                cmd, args = self._q.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() - t_status > 0.5:
                    self._refresh_status()
                    t_status = time.monotonic()
                continue
            if cmd == "quit":
                break
            self.busy = True
            for attempt in (1, 2):               # a lost status packet now and then (logs 2026-12-18): one retry
                try:
                    self._exec(cmd, args)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 1 and cmd in ("open", "jog", "gap", "close_full"):
                        self.log(f"[gripper] {cmd} failed ({e.__class__.__name__}: {e}) — retrying once")
                        time.sleep(0.3)
                        continue
                    self.n_fail += 1
                    self.log(f"[gripper] {cmd} failed: {e.__class__.__name__}: {e}")
            self.busy = False
            self._refresh_status()

    def _exec(self, cmd, args):
        g = self.g
        if cmd == "home":
            g.ensure_homed(force=False, allow_skip=True, timeout_s=30.0, verify_open=True)
            self.open_m = (g.cfg.gap_open_mm or 0.0) * 1e-3
            self.log(f"[gripper] homed — {'gap ' + format(g.get_gap_mm(), '.1f') + ' mm' if g.cfg.is_calibrated() else 'no mm calibration (setcal --open-mm)'}")
        elif cmd == "open":
            g.open()
            self.grasped = False
        elif cmd == "grip":
            object_mm, force = (args + (None, None))[:2]
            object_mm = self.object_mm if object_mm is None else object_mm
            force = self.force_pct if force is None else force
            if object_mm > 0 and g.cfg.is_calibrated() and g.cfg.gap_open_mm is not None:
                self.grasped = g.grip(object_mm=object_mm, force_pct=force)
            else:
                f = self.close_pwm_pct if force is None else float(force)
                g._grip_load_threshold = min(g.cfg.grasp_load_pct, round(f * 0.6, 1))   # load never exceeds the output
                g.close(touch=False, wait=False)          # sets move_pwm_pct and the goal …
                g.set_output_limit(f)                     # … then the squeeze force is capped right away
                g.wait_until_settled(timeout_s=8.0)       # a low output closes slower
                self.grasped = g.is_grasped()
            self.log(f"[gripper] {'GRASPED' if self.grasped else 'closed (nothing held)'}")
        elif cmd == "move_by":                            # grip_by (delta < 0) / open_by (delta > 0)
            if not (g.cfg.is_calibrated() and g.cfg.gap_open_mm is not None):
                raise RuntimeError("grip_by / open_by need the mm calibration (setcal --open-mm)")
            delta, pct = (args + (None,))[:2]
            f = min(self.close_pwm_pct if pct is None else float(pct), g.cfg.move_pwm_pct)
            gap0 = g.get_gap_mm()
            g._grip_load_threshold = min(g.cfg.grasp_load_pct, round(f * 0.6, 1))
            g._holding = False
            g.set_output_limit(g.cfg.move_pwm_pct)
            g.set_gap_mm(max(g.cfg.gap_closed_mm, gap0 + delta))
            g.set_output_limit(f)                         # the squeeze is capped
            g.wait_until_settled(timeout_s=6.0)
            self.grasped = g.is_grasped()
            self.log(f"[gripper] {'closed' if delta < 0 else 'opened'} by up to {abs(delta):.0f} mm from {gap0:.1f} "
                     f"(output {f:.0f}%): gap {g.get_gap_mm():.1f} mm, " + ("GRASPED" if self.grasped else "nothing held"))
        elif cmd == "close_full":
            if not (g.cfg.is_calibrated() and g.cfg.gap_open_mm is not None):
                raise RuntimeError("close_full needs the mm calibration (setcal --open-mm)")
            if args and args[0] > 0:
                self._stop.wait(args[0])
            g._holding = False
            g.set_output_limit(g.cfg.move_pwm_pct)
            g.set_gap_mm(g.cfg.gap_closed_mm)
            g.wait_until_settled(timeout_s=6.0)
            g.set_output_limit(self.close_pwm_pct)       # together, not squeezing
            self.grasped = False
            self.log(f"[gripper] closed fully: gap {g.get_gap_mm():.1f} mm")
        elif cmd == "gap":
            g.open(gap_mm=args[0], touch=False)
            self.is_open = True
            self.grasped = False
            self.log(f"[gripper] gap set to {g.get_gap_mm():.1f} mm (asked {args[0]:.1f})")
        elif cmd == "jog":
            if not (g.cfg.is_calibrated() and g.cfg.gap_open_mm is not None):
                self.log("[gripper] jog needs the mm calibration: python src/xl430_gripper.py setcal --open-mm <measured>")
                return
            r = g.move_mm(args[0])
            self.is_open = True

    def _refresh_status(self):
        try:
            st = self.g.status()
        except Exception as e:  # noqa: BLE001
            self.status_line = f"gripper: read error {e.__class__.__name__}"
            return
        gap = st.get("gap_mm")
        self.gap_mm = gap
        parts = [f"gap {gap:.1f} mm" if gap is not None else f"pos {st['position_tick']} tick",
                 f"load {st['load_pct']:+.0f}%"]
        if self.busy:
            parts.append("MOVING")
        else:
            parts.append("GRASPED" if self.grasped else ("OPEN" if self.is_open else "CLOSED"))
        if st.get("hw_error"):
            parts.append("HW ERROR " + ",".join(st["hw_error"]))
        if st["temp_c"] >= 55:
            parts.append(f"{st['temp_c']}°C")
        self.status_line = "gripper " + "  ".join(parts)
