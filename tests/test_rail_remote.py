#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rail: firmware parsing, move planning, the Uno driver against a simulated "레일 지휘 v4",
and the Jetson ⇄ PC relay over localhost. No hardware.

    ~/venv/bin/python -m unittest tests.test_rail_remote
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import unittest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(_SRC, "demo"))

import numpy as np  # noqa: E402
import rail_path  # noqa: E402
import rail_remote as rr  # noqa: E402


class FakeUno:
    """Serial stand-in that behaves like the measured firmware (2026-12-05):
    banner + status on open, the first relayed command after a reset answered 'Unknown' (no motion),
    `?` status lines, 'SWn 도착. 정지.' on arrival. Position x: SW1 = 0, SW2 = 1, SW3 = 2, SW4 = 3."""

    port = "fake-uno"

    def __init__(self, x=0.0, speed=2.0, stuck=False):
        self.x, self.speed, self.stuck = x, speed, stuck
        self.dir, self.target, self.t_end = 0, None, None
        self.t = time.monotonic()
        self.fresh = True                     # Mega has not understood anything yet
        self.out = bytearray()
        self.lock = threading.Lock()
        self.written = []
        self.closed = False
        self._emit("레일 지휘 v4 (포토센서).  ? / m / sw1~4 / u,sw2 / d,sw2 / u,10 / d,10 / s")
        self._emit(self._status())

    # -- simulation ---------------------------------------------------------------
    def _emit(self, line):
        self.out += (line + "\r\n").encode("utf-8")

    def _sensor(self):
        for i in range(4):
            if abs(self.x - i) < 0.03:
                return f"SW{i + 1}"
        return None

    def _status(self):
        s = self._sensor()
        flags = "  ".join(f"SW{i + 1}(D{i + 2}):{'가려짐' if s == f'SW{i + 1}' else '안가려짐'}" for i in range(4))
        state = "정지 상태" if self.dir == 0 else f"이동 중 {'d(CW)' if self.dir > 0 else 'u(CCW)'} -> {self.target or 'time'}"
        return f"{flags}  | u끝=SW1 d끝=SW4 | 위치: {s or '모름'} | {state}"

    def _advance(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if self.dir == 0 or self.stuck:
            return
        x0 = self.x
        self.x = min(3.0, max(0.0, self.x + self.dir * self.speed * dt))
        if self.target is not None:
            k = int(self.target[2]) - 1
            if (x0 - k) * (self.x - k) <= 0 or abs(self.x - k) < 0.03:
                self.x, self.dir = float(k), 0
                self._emit("-> 메가: s")
                self._emit(f"{self.target} 도착. 정지.")
        elif self.t_end is not None and now >= self.t_end:
            self.dir = 0
            self._emit("시간 지정 이동 끝.")

    def _command(self, cmd):
        if cmd == "?":
            self._emit(self._status())
            return
        if cmd == "s":
            self._emit("-> 메가: s")
            self._emit("정지.")
            self.dir, self.target = 0, None
            if self.fresh:
                self.fresh = False
                self._emit("Unknown. u,<sec> / d,<sec> / s")
            return
        d, _, arg = cmd.partition(",")
        if d not in ("u", "d"):
            self._emit("Unknown command")
            return
        sgn = 1 if d == "d" else -1
        if arg.startswith("sw"):
            if (sgn < 0 and self._sensor() == "SW1") or (sgn > 0 and self._sensor() == "SW4"):
                self._emit(f"이미 {d}쪽 끝({self._sensor()})에 있음. {d} 방향으로 더 못 감.")
                return
            self._emit(f"-> 메가: {d},60")
            self._emit(f"{d} 방향으로 {arg.upper()}까지 이동")
            if self.fresh:
                self.fresh = False
                self._emit("Unknown. u,<sec> / d,<sec> / s")
                return
            self._emit(f"{'CW' if sgn > 0 else 'CCW'} 60 sec")
            self.dir, self.target, self.t_end = sgn, arg.upper(), None
        else:
            self._emit(f"-> 메가: {cmd}")
            if self.fresh:
                self.fresh = False
                self._emit("Unknown. u,<sec> / d,<sec> / s")
                return
            self._emit(f"{'CW' if sgn > 0 else 'CCW'} {arg} sec")
            self.dir, self.target, self.t_end = sgn, None, time.monotonic() + float(arg)

    # -- pyserial surface -----------------------------------------------------------
    def write(self, data):
        with self.lock:
            self._advance()
            for line in data.decode("utf-8").splitlines():
                if line.strip():
                    self.written.append(line.strip())
                    self._command(line.strip())

    def read(self, n):
        t_end = time.monotonic() + 0.05
        while True:
            with self.lock:
                self._advance()
                if self.out:
                    chunk = bytes(self.out[:n])
                    del self.out[:n]
                    return chunk
            if self.closed or time.monotonic() > t_end:
                return b""
            time.sleep(0.01)

    def close(self):
        self.closed = True


def quiet(*_a, **_k):
    pass


class ParseTest(unittest.TestCase):
    def test_status(self):
        self.assertEqual(rr.parse_status("SW1(D2):가려짐 … | u끝=SW1 d끝=SW3 | 위치: SW1 | 정지 상태"), ("SW1", False))
        self.assertEqual(rr.parse_status("… | 위치: 모름 | 이동 중 d(CW) -> SW2"), (None, True))
        self.assertIsNone(rr.parse_status("CW 60 sec"))

    def test_plan(self):
        self.assertEqual(rr.plan_move("sw2", "SW1"), ("d,sw2", "SW2", None))
        self.assertEqual(rr.plan_move("1", "SW3"), ("u,sw1", "SW1", None))
        self.assertEqual(rr.plan_move("sw2", "SW2"), (None, "SW2", None))
        self.assertEqual(rr.plan_move("sw4", None), ("d,sw4", "SW4", None))
        self.assertEqual(rr.plan_move("sw4", "SW2"), ("d,sw4", "SW4", None))
        self.assertEqual(rr.plan_move("sw3", "SW4"), ("u,sw3", "SW3", None))
        self.assertIsNotNone(rr.plan_move("sw3", None)[2])                  # middle sensor, position unknown
        self.assertEqual(rr.parse_status("… | u끝=SW1 d끝=SW4 | 위치: SW4 | 정지 상태"), ("SW4", False))
        self.assertEqual(rr.plan_move("sw1", None), ("u,sw1", "SW1", None))
        cmd, tgt, err = rr.plan_move("sw2", None)
        self.assertIsNone(cmd)
        self.assertIn("unknown", err)
        self.assertEqual(rr.plan_move("D,3", "SW1"), ("d,3", None, None))
        with self.assertRaises(ValueError):
            rr.plan_move("sw5", "SW1")


class UnoDriverTest(unittest.TestCase):
    def make(self, **kw):
        fake = FakeUno(**kw)
        return fake, rr.UnoRail(ser=fake, log=quiet, banner_s=1.0, prime_s=0.3)

    def test_primer_then_move(self):
        fake, uno = self.make()
        try:
            self.assertEqual(fake.written[0], "s")            # primer swallowed the 'Unknown'
            self.assertFalse(fake.fresh)
            self.assertEqual(uno.pos, "SW1")
            ok, msg = uno.move("d,sw2", "SW2", timeout=5, poll_s=0.2)
            self.assertTrue(ok, msg)
            self.assertEqual(uno.pos, "SW2")
            ok, msg = uno.move("u,sw1", "SW1", timeout=5, poll_s=0.2)
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(fake.x, 0.0)
        finally:
            uno.close()

    def test_unknown_is_resent_once(self):
        fake, uno = self.make()
        try:
            fake.fresh = True                                  # as after an unseen reset
            ok, msg = uno.move("d,sw2", "SW2", timeout=6, poll_s=0.2)
            self.assertTrue(ok, msg)
            self.assertEqual(fake.written.count("d,sw2"), 2)
        finally:
            uno.close()

    def test_stuck_rail_times_out_and_stops(self):
        fake, uno = self.make(stuck=True)
        try:
            ok, msg = uno.move("d,sw2", "SW2", timeout=1.0, poll_s=0.2)
            self.assertFalse(ok)
            self.assertIn("s", fake.written[-3:])
        finally:
            uno.close()

    def test_timed_move(self):
        fake, uno = self.make()
        try:
            ok, msg = uno.move("d,0.2", None, timeout=4, poll_s=0.2)
            self.assertTrue(ok, msg)
            self.assertIsNone(uno.pos)                        # between sensors now
            self.assertGreater(fake.x, 0.1)
        finally:
            uno.close()

    def test_local_client(self):
        fake = FakeUno()
        rail = rr.RailLocal(ser=fake, log=quiet, banner_s=1.0, prime_s=0.3)
        try:
            ok, msg = rail.goto("sw3", timeout=6)
            self.assertTrue(ok, msg)
            self.assertEqual(rail.pos, "SW3")
            ok, msg = rail.goto("sw3")
            self.assertTrue(ok)                               # already there: nothing sent
            self.assertIn("already", msg)
            ok, msg = rail.goto("sw4", timeout=6)            # the new d end (2026-12-08)
            self.assertTrue(ok, msg)
            self.assertEqual(rail.pos, "SW4")
            self.assertIn("d,sw4", fake.written)
        finally:
            rail.close()


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeUno()
        self.uno = rr.UnoRail(ser=self.fake, log=quiet, banner_s=1.0, prime_s=0.3)
        self.jetson = rr.RailRemote(("127.0.0.1", 0), log=quiet, link_timeout=1.5)
        host, port = self.jetson.listen
        self.relay = rr.RailRelay(f"{host}:{port}", self.uno, log=quiet, state_s=0.2, link_timeout=1.5)
        self.th = threading.Thread(target=self.relay.run, daemon=True)
        self.th.start()
        t_end = time.monotonic() + 3
        while not self.jetson.health()[0] and time.monotonic() < t_end:
            time.sleep(0.05)

    def tearDown(self):
        self.relay.stop_ev.set()
        self.jetson.close()
        self.uno.close()

    def test_move_over_the_link(self):
        self.assertTrue(self.jetson.health()[0], self.jetson.health()[1])
        self.assertEqual(self.jetson.pos, "SW1")
        done = []
        job, msg = self.jetson.start("sw2", on_done=done.append)
        self.assertIsNotNone(job, msg)
        self.assertTrue(self.jetson.busy())
        self.assertIn("→", self.jetson.status_line())
        ok, msg = self.jetson.wait(job)
        self.assertTrue(ok, msg)
        self.assertEqual(self.jetson.pos, "SW2")
        self.assertEqual(len(done), 1)
        self.assertIn("d,sw2", self.fake.written)

    def test_busy_and_unknown_position(self):
        job, _ = self.jetson.start("sw3")
        self.assertIsNotNone(job)
        job2, msg = self.jetson.start("sw1")
        self.assertIsNone(job2)
        self.assertIn("busy", msg)
        time.sleep(0.3)                                       # off SW1, between sensors
        self.jetson.stop()
        self.assertFalse(job["ok"])
        time.sleep(0.6)                                       # PC state report "모름" keeps the spot
        self.assertTrue(rr.is_spot(self.jetson.pos), self.jetson.pos)
        self.assertTrue(self.jetson.pos.startswith("SW1 d0.") and self.jetson.pos.endswith(":SW3"))
        job3, msg = self.jetson.start("sw2")                  # between SW1 and SW3: side of SW2 unknown
        self.assertIsNone(job3)
        self.assertIn("unknown", msg)

    def test_stop_between_sensors_and_come_back(self):
        job, _ = self.jetson.start("sw2")
        time.sleep(0.2)
        self.jetson.stop()
        here = self.jetson.pos
        self.assertTrue(rr.is_spot(here), here)
        self.assertEqual(job["stopped_at"], here)
        time.sleep(0.5)
        x_stop = self.fake.x
        self.assertGreater(x_stop, 0.1)
        self.assertLess(x_stop, 0.9)
        self.assertEqual(self.jetson.pos, here)
        ok, msg = self.jetson.goto("sw1", timeout=6)          # from the spot: direction known (u)
        self.assertTrue(ok, msg)
        self.assertAlmostEqual(self.fake.x, 0.0)
        ok, msg = self.jetson.goto(here, timeout=6)           # SW1 then the same timed step
        self.assertTrue(ok, msg)
        self.assertEqual(self.jetson.pos, here)
        self.assertAlmostEqual(self.fake.x, x_stop, delta=0.12)
        ok, msg = self.jetson.goto("sw2", timeout=6)
        self.assertTrue(ok, msg)
        self.assertAlmostEqual(self.fake.x, 1.0)

    def test_jog_without_sensors(self):
        ok, msg = self.jetson.goto("d,0.2", timeout=5)          # panel ▼ d: timed, no sensor
        self.assertTrue(ok, msg)
        self.assertIn("d,0.2", self.fake.written)
        self.assertGreater(self.fake.x, 0.1)
        time.sleep(0.5)
        self.assertIsNone(self.jetson.pos)                      # between sensors, not a remembered spot
        ok, msg = self.jetson.goto("sw1", timeout=6)            # an end is still reachable
        self.assertTrue(ok, msg)
        self.assertAlmostEqual(self.fake.x, 0.0)

    def test_stop_right_after_start_wins(self):
        job, _ = self.jetson.start("sw3")
        self.jetson.stop()                                    # may reach the PC before its move thread runs
        time.sleep(1.5)
        self.assertEqual(self.fake.dir, 0)
        self.assertLess(self.fake.x, 1.0, "the rail must not run on to SW3 after X")

    def test_link_loss_stops_the_rail(self):
        self.fake.speed = 0.2                                 # slow: still moving when the link dies
        job, _ = self.jetson.start("sw3")
        time.sleep(0.5)
        self.assertNotEqual(self.fake.dir, 0)
        conn = self.jetson._conn
        conn.shutdown(socket.SHUT_RDWR)                       # cable pulled (both ends see it)
        t_end = time.monotonic() + 3
        while self.fake.dir != 0 and time.monotonic() < t_end:
            time.sleep(0.05)
        self.assertEqual(self.fake.dir, 0, "PC must stop the rail when the Jetson link drops")
        self.assertTrue(job["done"].is_set())
        self.assertFalse(job["ok"])
        self.assertFalse(self.jetson.health()[0])


class _FakeRailClient(rr._RailBase):
    """In-process rail for the path tests: moves finish after `dur` seconds."""
    mode = "fake"

    def __init__(self, pos="SW2", dur=0.2):
        super().__init__(log=quiet)
        self.pos, self.dur, self.log_ = pos, dur, []

    def connected(self):
        return True

    def why_down(self):
        return ""

    def _send_move(self, job):
        self.log_.append(("start", job["target"]) if job["target"] in rr.SENSORS else ("start", job["target"], job["cmd"]))
        threading.Timer(self.dur, lambda: self._finish(job, True, "ok", pos=job["target"])).start()

    def _send_stop(self):
        self.log_.append(("stop",))


class SpotTest(unittest.TestCase):
    def test_spots(self):
        p = rr.spot("SW1", "d", 12.3, "SW2")
        self.assertEqual(p, "SW1 d12.30:SW2")
        self.assertEqual(rr.parse_pos(p), ("SW1", [("d", 12.3, "SW2")]))
        self.assertEqual(rr.span(p), (0, 1))
        self.assertEqual(rr.span(rr.spot(p, "u", 4, "SW1")), (0, 1))
        self.assertEqual(rr.span(rr.spot("SW3", "u", 50, "SW1")), (0, 2))
        self.assertIsNone(rr.spot(None, "d", 1, "SW2"))
        self.assertFalse(rr.is_spot("SW2"))
        self.assertEqual(rr.plan_move("sw2", p), ("d,sw2", "SW2", None))
        self.assertEqual(rr.plan_move("sw3", p), ("d,sw3", "SW3", None))
        self.assertEqual(rr.plan_move("sw1", p), ("u,sw1", "SW1", None))
        self.assertIn("SW1~SW2", rr.label(p))

    def test_step_to_a_spot(self):
        rail = _FakeRailClient("SW1")
        job, msg = rail.start("SW1 d0.30:SW2")
        self.assertEqual(job["cmd"], "d,0.30")
        rail.wait(job)
        self.assertEqual(rail.pos, "SW1 d0.30:SW2")
        rail.pos = "SW3"
        job, msg = rail.start("SW1 d0.30:SW2")
        self.assertIsNone(job)
        self.assertTrue(msg.startswith(rr.NEEDS_GOTO))
        job, _ = rail.start("SW1 d0.30:SW2", via=("u", 0.7))      # the way back of a reversed drive
        self.assertEqual(job["cmd"], "u,0.70")


class RailPathTest(unittest.TestCase):
    def rec(self):
        n = 30
        q = np.zeros((n, 7))
        q[:, 0] = np.linspace(0, 1, n)
        return dict(t=np.arange(n) * 0.1, q=q, rail0="SW2",
                    rail_events=[{"i_s": 10, "i_d": 18, "from": "SW2", "to": "SW1", "ok": True}])

    def test_reverse_and_trim(self):
        ev, r0 = rail_path.reverse(self.rec()["rail_events"], 30, "SW2")
        self.assertEqual(r0, "SW1")
        self.assertEqual(ev, [{"i_s": 11, "i_d": 19, "from": "SW1", "to": "SW2", "ok": True}])
        ev2, start = rail_path.trim(self.rec()["rail_events"], "SW2", 12)     # started during the rail move
        self.assertEqual((ev2, start), ([], "SW1"))
        ev3, start = rail_path.trim(self.rec()["rail_events"], "SW2", 5)
        self.assertEqual((ev3[0]["i_s"], ev3[0]["i_d"], start), (5, 13, "SW2"))
        fin = rail_path.finalize([{"i_s": 3, "i_d": None, "from": "SW1", "to": "SW2"}, {"i_s": 50, "i_d": 52}], 20)
        self.assertEqual([(e["i_s"], e["i_d"]) for e in fin], [(3, 19)])

    def test_replay_order(self):
        rail = _FakeRailClient("SW3")                        # not where the drive starts
        calls = []

        def smooth(t, q):
            calls.append(("smooth", round(float(q[0, 0]), 3), round(float(q[-1, 0]), 3), list(rail.log_)))
            return True

        def raw(t, q):
            calls.append(("raw", len(q), rail.busy()))
            return True
        ok, msg = rail_path.replay(self.rec(), rail, smooth, raw, lambda dt: time.sleep(dt), log=quiet)
        self.assertTrue(ok, msg)
        self.assertEqual(rail.log_, [("start", "SW2"), ("start", "SW1")])   # first to the drive's start, then the event
        self.assertEqual(calls[0][0], "smooth")
        self.assertEqual(calls[0][3], [("start", "SW2")])                  # rail at the start BEFORE the arm moved
        self.assertEqual(calls[1], ("raw", 9, True))                       # samples 10..18 while the rail runs
        self.assertEqual(calls[2][0], "smooth")
        self.assertEqual(rail.pos, "SW1")

    def test_stop_between_sensors_replays_and_reverses(self):
        n, spot = 30, "SW2 u1.50:SW1"
        q = np.zeros((n, 7))
        rec = dict(t=np.arange(n) * 0.1, q=q, rail0="SW2", rail_events=[
            {"i_s": 5, "i_d": 12, "from": "SW2", "to": spot, "via": ["u", 1.5], "cmd": "u,sw1", "ran_s": 1.5, "ok": True},
            {"i_s": 20, "i_d": 25, "from": spot, "to": "SW1", "cmd": "u,sw1", "ran_s": 2.0, "ok": True}])
        rail = _FakeRailClient("SW2", dur=0.05)
        ok, msg = rail_path.replay(rec, rail, lambda t, q: True, lambda t, q: True, lambda dt: time.sleep(dt), log=quiet)
        self.assertTrue(ok, msg)
        self.assertEqual(rail.log_, [("start", spot, "u,1.50"), ("start", "SW1")])
        ev, r0 = rail_path.reverse(rec["rail_events"], n, "SW2")
        self.assertEqual(r0, "SW1")
        self.assertEqual([(e["from"], e["to"], e.get("via")) for e in ev],
                         [("SW1", spot, ["d", 2.0]), (spot, "SW2", None)])
        rail = _FakeRailClient("SW1", dur=0.05)
        ok, msg = rail_path.replay(dict(rec, rail0=r0, rail_events=ev), rail, lambda t, q: True, lambda t, q: True,
                                   lambda dt: time.sleep(dt), log=quiet)
        self.assertTrue(ok, msg)
        self.assertEqual(rail.log_, [("start", spot, "d,2.00"), ("start", "SW2")])

    def test_refusals(self):
        self.assertIn("--rail-listen", rail_path.check(self.rec(), None))
        bad = self.rec()
        bad["rail_events"][0]["ok"] = False
        self.assertIn("again", rail_path.check(bad, _FakeRailClient()))
        self.assertIsNone(rail_path.check(dict(t=[0, 1], q=[[0] * 7] * 2), None))   # old drives without rail

    def test_stations_roundtrip(self):
        import tempfile
        import stations as stn
        r = self.rec()
        with tempfile.TemporaryDirectory() as d:
            stn.save_path("pick_1", "place_2", r["t"], r["q"], directory=d, rail0="SW2", rail_events=r["rail_events"])
            fwd, rev = stn.load_path_any("pick_1", "place_2", d)
            self.assertFalse(rev)
            self.assertEqual(fwd["rail_events"][0]["to"], "SW1")
            back, rev = stn.load_path_any("place_2", "pick_1", d)
            self.assertTrue(rev)
            self.assertEqual(back["rail0"], "SW1")
            self.assertEqual(back["rail_events"][0]["to"], "SW2")
            q_now = back["q"][15]                                          # arm in the middle of the drive
            tr, _ = stn.trim_path_to_start(back, q_now)
            self.assertEqual(tr["rail0"], "SW2")                           # the reversed rail move lies behind
            self.assertEqual(tr["rail_events"], [])
            tr, sk = stn.trim_path_to_start(back, q_now, rail_now="SW2")  # rail where that sample was taken
            self.assertGreater(sk, 0)
            tr, sk = stn.trim_path_to_start(back, q_now, rail_now="SW1")  # same joints, other rail spot
            self.assertNotEqual(tr["rail0"], "SW2")


if __name__ == "__main__":
    unittest.main()
