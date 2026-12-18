"""Remote button panel for the teleop (tools/gui_pc.py on the desktop connects here).

Jetson side of a small TCP link (newline-delimited JSON, one client at a time; a new client replaces
the old one):

  client → teleop   {"keys": "h"}          the same keys as the terminal ("x2" = rail to SW2,
                                            "30\\r" = go to the station of tag 30)
                    {"cmd": "delete_station", "name": "pick_30"}   run by the loop like a key
                    {"cmd": "rail_jog", "dir": "u"|"d", "s": 1.0}  short timed rail move
                    {"cmd": "cycle", "spec": "pick_30>place_2, pick_25>place_1", "repeat": 1}  pick & place
                                            cycle (blocks the loop until done); {"urgent": "cycle_stop"} ends it
                                            after the current pair
                    {"urgent": "rail_stop"} handled at once on the link thread, even while the arm
                                            is busy with an automatic move
                    {"urgent": "arm_stop"}   software E-stop (same path): the streamer aborts the move
                                            within one cycle and holds; {"urgent": "arm_release"} unlatches
  teleop → client   {"t": "status", ...}   ~4 Hz snapshot (status_fn), "busy" while the 100 Hz loop
                                            is inside a blocking move
                    {"t": "pose", "q": [...], "qc": [...]}  ~20 Hz joint angles (3D view on the PC)
                    {"t": "log", "line": s} every printed line except the [hud] lines
                    {"t": "reject", "keys": s, "why": ...}

Manual control never depends on this link: the puck and the terminal keys keep working when it is
down, nothing here blocks the 100 Hz loop (bounded queues, sends on their own thread), and a click
that arrives while the loop is blocked (auto move) is dropped with a reason instead of firing
later, when the arm may be somewhere else.
"""
from __future__ import annotations

import json
import queue
import socket
import struct
import threading
import time

STALE_S = 0.5            # a command older than this when the loop gets to it is dropped
STATUS_PERIOD_S = 0.25
POSE_PERIOD_S = 0.05


class ControlServer:
    def __init__(self, listen=("0.0.0.0", 5812), peer=None, status_fn=None, urgent_fn=None, log=print, pose_fn=None):
        self.peer, self.status_fn, self.urgent_fn, self.log = peer, status_fn, urgent_fn, log
        self.pose_fn = pose_fn
        self._inbox = queue.Queue()               # (t_received, keys)
        self._cmds = queue.Queue()                # (t_received, {"cmd": ...})
        self._cur = ""                            # rest of the command being fed to the loop
        self._out = None                          # queue.Queue of the current client
        self._conn = None
        self._lock = threading.Lock()
        self._line = ""                           # partial stdout line
        self._closing = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(listen)
        self._srv.listen(1)
        self._srv.settimeout(0.5)
        self.listen = self._srv.getsockname()
        threading.Thread(target=self._serve, daemon=True, name="ctl-serve").start()
        threading.Thread(target=self._status_loop, daemon=True, name="ctl-status").start()
        self.log(f"[control] button panel link on {self.listen[0]}:{self.listen[1]}"
                 + (f" (only {peer})" if peer else "") + " — tools/gui_pc.py on the PC")

    # ---- the teleop loop side ------------------------------------------------
    def poll(self):
        """Next key for SpaceMouseTeleop._handle_keys (None = nothing)."""
        if self._cur:
            k, self._cur = self._cur[0], self._cur[1:]
            return k
        try:
            t, keys = self._inbox.get_nowait()
        except queue.Empty:
            return None
        if time.monotonic() - t > STALE_S:
            why = "the arm was busy (automatic move) — not run, press again"
            self.log(f"[control] ignored {keys!r}: {why}")
            self._send(dict(t="reject", keys=keys, why=why))
            return None
        self._cur = keys[1:]
        return keys[0]

    def poll_cmd(self):
        """Next panel command for the loop ({"cmd": ...}) or None; stale ones are dropped like keys."""
        try:
            t, msg = self._cmds.get_nowait()
        except queue.Empty:
            return None
        if time.monotonic() - t > STALE_S:
            why = "the arm was busy (automatic move) — not run, press again"
            self.log(f"[control] ignored {msg.get('cmd')}: {why}")
            self._send(dict(t="reject", keys=str(msg.get("cmd")), why=why))
            return None
        return msg

    def push_log(self, text):
        """Called from stdout (any thread): forward complete lines, never block."""
        if self._out is None:
            return
        with self._lock:
            buf = self._line + text.replace("\r", "\n")
            *lines, self._line = buf.split("\n")
        for ln in lines:
            ln = ln.split("[hud]")[0].rstrip()    # a [hud] line printed after an unfinished one
            if ln and not ln.startswith("[hud]"):
                self._send(dict(t="log", line=ln))

    def connected(self):
        return self._conn is not None

    def close(self):
        self._closing.set()
        conn, self._conn, self._out = self._conn, None, None
        for s in (conn, self._srv):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    # ---- link ----------------------------------------------------------------
    def _send(self, msg):
        out = self._out
        if out is None:
            return
        try:
            out.put_nowait(msg)
        except queue.Full:
            pass                                  # slow client: drop, never wait

    def _serve(self):
        while not self._closing.is_set():
            try:
                conn, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            if self.peer and addr[0] != self.peer:
                self.log(f"[control] refused {addr[0]} (only {self.peer})")
                conn.close()
                continue
            try:
                import vision_link as vl  # noqa: WPS433
                vl.tune(conn)
            except Exception:  # noqa: BLE001
                pass
            conn.settimeout(None)
            old = self._conn
            out = queue.Queue(maxsize=2000)
            self._conn, self._out = conn, out
            if old is not None:
                try:
                    old.close()
                except OSError:
                    pass
            self.log(f"[control] button panel connected from {addr[0]}")
            threading.Thread(target=self._writer, args=(conn, out), daemon=True, name="ctl-write").start()
            threading.Thread(target=self._reader, args=(conn,), daemon=True, name="ctl-read").start()

    def _drop(self, conn, why):
        if self._conn is conn:
            self._conn, self._out = None, None
            if not self._closing.is_set():
                self.log(f"[control] button panel disconnected ({why}) — puck and terminal keys still work")
        try:
            conn.close()
        except OSError:
            pass

    def _writer(self, conn, out):
        # a hung client is dropped after 5 s of a full send buffer (SO_SNDTIMEO: send side only, the
        # reader keeps blocking); only this thread waits, never the 100 Hz loop
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 5, 0))
        while self._conn is conn:
            try:
                msg = out.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                conn.sendall((json.dumps(msg, default=str) + "\n").encode())
            except OSError as e:
                self._drop(conn, f"send: {e}")
                return

    def _reader(self, conn):
        f = conn.makefile("rb")
        while self._conn is conn:
            try:
                raw = f.readline()
            except OSError as e:
                self._drop(conn, f"read: {e}")
                return
            if not raw:
                self._drop(conn, "closed by the PC")
                return
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if msg.get("urgent"):
                self._urgent(str(msg["urgent"]))
            elif msg.get("cmd"):
                self._cmds.put((time.monotonic(), msg))
            elif msg.get("keys"):
                self._inbox.put((time.monotonic(), str(msg["keys"])))

    def _urgent(self, what):
        if self.urgent_fn is None:
            return
        try:
            self.urgent_fn(what)
        except Exception as e:  # noqa: BLE001
            self.log(f"[control] {what} failed: {e.__class__.__name__}: {e}")

    def _status_loop(self):
        t_status = 0.0
        while not self._closing.is_set():
            time.sleep(POSE_PERIOD_S if self.pose_fn is not None else STATUS_PERIOD_S)
            if self._out is None:
                continue
            if self.pose_fn is not None:
                try:
                    self._send(dict(self.pose_fn(), t="pose"))
                except Exception:  # noqa: BLE001
                    pass
            now = time.monotonic()
            if self.status_fn is None or now - t_status < STATUS_PERIOD_S:
                continue
            t_status = now
            try:
                st = self.status_fn()
            except Exception as e:  # noqa: BLE001   (read from another thread: a torn read is skipped)
                st = dict(error=f"{e.__class__.__name__}: {e}")
            self._send(dict(st, t="status"))
