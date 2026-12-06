"""Button panel link (src/teleop/control_link.py): keys reach the loop, stale clicks are dropped,
rail stop is urgent, the log is forwarded without [hud] lines. No hardware.

    ~/venv/bin/python -m unittest tests.test_control_link
"""
import json
import os
import socket
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "teleop"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "demo"))
import control_link  # noqa: E402


class Client:
    def __init__(self, addr):
        self.s = socket.create_connection(addr, timeout=3)
        self.f = self.s.makefile("rb")

    def send(self, **msg):
        self.s.sendall((json.dumps(msg) + "\n").encode())

    def wait_for(self, pred, timeout=3.0):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            m = json.loads(self.f.readline())
            if pred(m):
                return m
        raise AssertionError("message not seen")

    def close(self):
        self.s.close()


class ControlLinkTest(unittest.TestCase):
    def setUp(self):
        self.urgent, self.logs = [], []
        self.srv = control_link.ControlServer(("127.0.0.1", 0), status_fn=lambda: dict(mode="LOCK"),
                                              urgent_fn=self.urgent.append, log=self.logs.append)
        self.c = Client(self.srv.listen)
        t_end = time.monotonic() + 2
        while not self.srv.connected() and time.monotonic() < t_end:
            time.sleep(0.01)

    def tearDown(self):
        self.c.close()
        self.srv.close()

    def drain(self, timeout=1.0):
        out, t_end = "", time.monotonic() + timeout
        while time.monotonic() < t_end:
            k = self.srv.poll()
            if k:
                out += k
            else:
                time.sleep(0.005)
        return out

    def test_keys_reach_the_loop_in_order(self):
        self.c.send(keys="x2")
        self.c.send(keys="30\r")
        self.assertEqual(self.drain(), "x230\r")

    def test_click_while_the_loop_was_blocked_is_dropped(self):
        self.c.send(keys="d")
        time.sleep(control_link.STALE_S + 0.2)          # the loop was inside an automatic move
        self.assertIsNone(self.srv.poll())
        m = self.c.wait_for(lambda m: m.get("t") == "reject")
        self.assertEqual(m["keys"], "d")

    def test_rail_stop_is_urgent(self):
        self.c.send(urgent="rail_stop")
        t_end = time.monotonic() + 2
        while not self.urgent and time.monotonic() < t_end:
            time.sleep(0.01)
        self.assertEqual(self.urgent, ["rail_stop"])
        self.assertIsNone(self.srv.poll())               # not a key for the loop

    def test_status_and_log_without_hud(self):
        self.c.wait_for(lambda m: m.get("t") == "status" and m.get("mode") == "LOCK")
        self.srv.push_log("[hud] LOCK p=...\n[teleop] pick_30 sa")
        self.srv.push_log("ved\r[teleop] tag 3_")
        self.srv.push_log("\n")
        a = self.c.wait_for(lambda m: m.get("t") == "log")
        b = self.c.wait_for(lambda m: m.get("t") == "log")
        self.assertEqual([a["line"], b["line"]], ["[teleop] pick_30 saved", "[teleop] tag 3_"])

    def test_new_client_replaces_the_old(self):
        c2 = Client(self.srv.listen)
        try:
            c2.wait_for(lambda m: m.get("t") == "status")
            c2.send(keys="g")
            self.assertEqual(self.drain(0.5), "g")
        finally:
            c2.close()

    def test_command_reaches_the_loop_and_goes_stale(self):
        self.c.send(cmd="delete_station", name="pick_30")
        t_end = time.monotonic() + 1
        got = None
        while got is None and time.monotonic() < t_end:
            got = self.srv.poll_cmd()
            time.sleep(0.005)
        self.assertEqual(got, dict(cmd="delete_station", name="pick_30"))
        self.assertIsNone(self.srv.poll())               # not a key
        self.c.send(cmd="delete_station", name="pick_2")
        time.sleep(control_link.STALE_S + 0.2)          # loop was busy: never runs later
        self.assertIsNone(self.srv.poll_cmd())
        self.c.wait_for(lambda m: m.get("t") == "reject")

    def test_trash_station_moves_only_its_own_files(self):
        import tempfile
        import stations
        d = tempfile.mkdtemp()
        st, rc = os.path.join(d, "st"), os.path.join(d, "rc")
        os.makedirs(st)
        os.makedirs(rc)
        for f in ["pick_2", "pick_25", "place_1", "path_pick_2_to_mid", "path_pick_25_to_mid",
                  "path_pick_2_to_place_1", "path_place_1_to_pick_2"]:
            open(os.path.join(st, f + ".json"), "w").write("{}")
        for f in ["pick_2_place_1", "pick_25_place_1"]:
            open(os.path.join(rc, f + ".json"), "w").write("{}")
        moved = stations.trash_station("pick_2", st, rc)
        self.assertEqual(sorted(os.path.basename(a) for a, _ in moved),
                         ["path_pick_2_to_mid.json", "path_pick_2_to_place_1.json", "path_place_1_to_pick_2.json",
                          "pick_2.json", "pick_2_place_1.json"])
        self.assertEqual(stations.list_stations(st), ["pick_25", "place_1"])
        self.assertTrue(all(os.path.isfile(b) for _, b in moved))   # recoverable
        with self.assertRaises(FileNotFoundError):
            stations.trash_station("pick_2", st, rc)
        with self.assertRaises(ValueError):
            stations.trash_station("../x", st, rc)

    def test_quiet_client_stays_connected(self):
        time.sleep(6.0)                                  # the PC only listens; it sends nothing for a while
        self.assertTrue(self.srv.connected())
        self.c.send(keys="v")
        self.assertEqual(self.drain(0.5), "v")

    def test_peer_allowlist(self):
        srv = control_link.ControlServer(("127.0.0.1", 0), peer="10.9.9.9", log=self.logs.append)
        try:
            c = socket.create_connection(srv.listen, timeout=2)
            c.settimeout(2)
            self.assertEqual(c.recv(10), b"")             # closed at once
            c.close()
            self.assertFalse(srv.connected())
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
