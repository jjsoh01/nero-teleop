#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Linear rail (Arduino Uno "레일 지휘 v4", 3 photo sensors) for the teleop and the recipe runner.

The Uno may sit on the desktop PC (distributed setup) or on the Jetson itself:

    Jetson  RailRemote  listens on --rail-listen (e.g. 192.168.50.2:5811)
    PC      tools/rail_pc.py --jetson 192.168.50.2:5811   opens the Uno, relays the commands
    local   RailLocal   (--rail-port auto | /dev/ttyACMx)  the Uno is plugged into the Jetson

Firmware facts (measured 2026-12-05 on the real Uno):
  * opening the port resets the Uno; it prints a banner + one status line.
  * the FIRST motion command after a reset is answered "Unknown. u,<sec> / d,<sec> / s" and the rail
    does not move — so every opener sends one "s" first (primer) and swallows that answer.
  * `?` prints  "SW1(D2):가려짐 ... | 위치: SW1 | 정지 상태"   (위치: SW1..SW3 | 모름 ; 정지 상태 | 이동 중 ...)
    and works during a move. A sensor move ends with "SW1 도착. 정지.".
  * sensor moves are given WITH a direction: u,swN / d,swN (SW1 = u end, SW3 = d end).
    SW1 → SW2 takes ~35 s; the firmware itself caps a move at 60 s.

Wire (same framing as vision_link, its own TCP port, so a vision outage does not stop the rail):
  Jetson → PC  {"type": "move", "id", "cmd", "target", "timeout"} | {"type": "stop"} | {"type": "ping"}
  PC → Jetson  {"type": "hello", "port"} | {"type": "state", "pos", "moving", "line"}
               {"type": "done", "id", "ok", "pos", "msg"}
The PC stops the rail (`s`) when the link to the Jetson drops.
"""
from __future__ import annotations

import glob
import re
import socket
import threading
import time

SENSORS = ("SW1", "SW2", "SW3")            # SW1 = u (up) end, SW3 = d (down) end
MOVE_TIMEOUT_S = 75.0                      # firmware caps a sensor move at 60 s
_STATUS = re.compile(r"위치:\s*(SW[123]|모름)\s*\|\s*(정지 상태|이동 중)")
_ARRIVED = re.compile(r"(SW[123])\s*도착")
_ACK = re.compile(r"\bC?CW\s+[\d.]+\s*sec")


def parse_status(line):
    """'... | 위치: SW1 | 정지 상태' → ('SW1', False); '위치: 모름 | 이동 중 ...' → (None, True); else None."""
    m = _STATUS.search(line)
    if not m:
        return None
    return (None if m.group(1) == "모름" else m.group(1)), m.group(2) == "이동 중"


def normalize_target(target):
    """'sw2' / 'SW2' / 2 → 'SW2';  'u,3' / 'd,1.5' → None (timed move);  else ValueError."""
    t = str(target).strip().upper()
    if t.isdigit():
        t = f"SW{t}"
    if t in SENSORS:
        return t
    if re.fullmatch(r"[UD],\d+(\.\d+)?", t):
        return None
    raise ValueError(f"rail target {target!r}: use sw1 / sw2 / sw3 (or u,<s> / d,<s>)")


def plan_move(target, pos):
    """→ (firmware command | None if already there, target sensor | None, error | None).
    Sensor moves always carry a direction (u,swN / d,swN), worked out from the known position.
    Position unknown: sw1 / sw3 are ends (always reachable in their own direction), sw2 is refused."""
    tgt = normalize_target(target)
    if tgt is None:                                              # timed move: pass through
        return str(target).strip().lower(), None, None
    if pos == tgt:
        return None, tgt, None
    if pos in SENSORS:
        d = "d" if SENSORS.index(tgt) > SENSORS.index(pos) else "u"
    elif tgt == "SW1":
        d = "u"
    elif tgt == "SW3":
        d = "d"
    else:
        return None, tgt, "rail position unknown — send it to an end first (x1 = SW1 or x3 = SW3)"
    return f"{d},{tgt.lower()}", tgt, None


def find_uno():
    c = sorted(glob.glob("/dev/serial/by-id/usb-Arduino*"))
    if not c:
        raise RuntimeError("no Arduino on /dev/serial/by-id (Uno plugged in? `ls /dev/serial/by-id`)")
    return c[0]


# ============================================================================ the Uno itself
class UnoRail:
    """Serial driver: one reader thread parses every line; move() blocks until the rail stops."""

    def __init__(self, port="auto", log=print, ser=None, on_line=None, banner_s=3.5, prime_s=1.0):
        self.log = log
        self.on_line = on_line                        # callback(line) for every firmware line (PC relays them)
        if ser is None:
            import serial  # noqa: WPS433
            self.port = find_uno() if port in (None, "auto") else port
            try:
                ser = serial.Serial(self.port, 9600, timeout=0.1)
            except serial.SerialException as e:
                raise RuntimeError(f"{self.port}: {e} — Arduino IDE serial monitor still open?") from e
        else:
            self.port = getattr(ser, "port", "fake")
        self.ser = ser
        self.pos, self.moving = None, False
        self.t_status = 0.0
        self.last_line = ""
        self._arrived, self._t_arrived = None, 0.0
        self._t_unknown = self._t_ack = 0.0
        self._wlock, self._mlock = threading.Lock(), threading.Lock()
        self._stop = threading.Event()
        self._rx = threading.Thread(target=self._read_loop, daemon=True, name="rail-rx")
        self._rx.start()
        t_end = time.monotonic() + banner_s           # the Uno resets on open: wait for its status line
        while time.monotonic() < t_end and self.t_status == 0.0:
            time.sleep(0.05)
        self.write("s")                               # primer: the first command after a reset is "Unknown"
        time.sleep(prime_s)
        if self.t_status == 0.0:
            self.write("?")
            time.sleep(0.6)
        self.log(f"[rail] Uno on {self.port}: position {self.pos or 'unknown'}"
                 + (" (moving)" if self.moving else ""))

    # -- io ---------------------------------------------------------------------
    def write(self, cmd):
        with self._wlock:
            self.ser.write((cmd.strip() + "\n").encode("utf-8"))

    def _read_loop(self):
        raw = b""
        while not self._stop.is_set():
            try:
                chunk = self.ser.read(256)
            except Exception as e:  # noqa: BLE001  (unplugged)
                self.log(f"[rail] serial error: {e}")
                self.moving = False
                return
            if not chunk:
                continue
            raw += chunk
            while b"\n" in raw:
                line, raw = raw.split(b"\n", 1)
                line = line.decode("utf-8", "replace").strip()
                if line:
                    self._on_line(line)

    def _on_line(self, line):
        now = time.monotonic()
        self.last_line = line
        st = parse_status(line)
        if st is not None:
            self.pos, self.moving = st
            self.t_status = now
        m = _ARRIVED.search(line)
        if m:
            self._arrived, self._t_arrived = m.group(1), now
            self.pos, self.moving = m.group(1), False
        if line.startswith("Unknown"):
            self._t_unknown = now
        if _ACK.search(line):
            self._t_ack = now
        if self.on_line is not None:
            self.on_line(line)

    # -- commands ---------------------------------------------------------------
    def refresh(self, timeout=1.0):
        """Ask `?` and wait for the answer → pos (the last status otherwise goes stale after a stop)."""
        t = time.monotonic()
        self.write("?")
        while self.t_status <= t and time.monotonic() - t < timeout:
            time.sleep(0.02)
        return self.pos

    def stop(self, refresh=True):
        self.write("s")
        self.moving = False
        if refresh:
            time.sleep(0.2)
            self.refresh()

    def move(self, cmd, target=None, timeout=MOVE_TIMEOUT_S, cancel=None, poll_s=1.0):
        """Send one motion command and wait until the rail stands still again.
        target = 'SW1'..'SW3' (ok only when that sensor is reached) or None (timed move: ok when stopped).
        → (ok, message). Timeout / cancel send `s`."""
        with self._mlock:
            t_send = time.monotonic()
            self.write(cmd)
            resent = False
            next_q = t_send + poll_s
            while True:
                now = time.monotonic()
                if cancel is not None and cancel.is_set():
                    self.stop()
                    return False, f"stopped at {self.pos or 'unknown position'}"
                if now - t_send > timeout:
                    self.stop()
                    return False, f"no stop after {timeout:.0f} s — sent s (position {self.pos or 'unknown'})"
                if target is not None and self._t_arrived > t_send and self._arrived == target:
                    return True, f"{target} reached in {now - t_send:.1f} s"
                if (not resent and self._t_unknown > t_send and self._t_ack < t_send
                        and now - self._t_unknown > 0.3):
                    self.log(f"[rail] firmware answered 'Unknown' to {cmd!r} — stop, resend once")
                    self.write("s")
                    time.sleep(0.6)
                    t_send = time.monotonic()
                    self.write(cmd)
                    resent, next_q = True, t_send + poll_s
                    continue
                if self.t_status > t_send + 0.3 and not self.moving:
                    if target is None or self.pos == target:
                        return True, (f"{target} reached" if target else "timed move done") + f" in {now - t_send:.1f} s"
                    return False, f"stopped at {self.pos or 'unknown position'}, wanted {target} ({self.last_line})"
                if now >= next_q:
                    self.write("?")
                    next_q = now + poll_s
                time.sleep(0.05)

    def close(self):
        self._stop.set()
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass


# ============================================================================ Jetson-side clients
class _RailBase:
    """Common front end: start() returns at once (teleop loop keeps running), wait()/goto() block
    while calling idle() (the streamer's hold) so the arm keeps getting setpoints."""

    mode = "?"

    def __init__(self, log=print):
        self.log = log
        self.pos, self.moving = None, False
        self._job = None                       # {"id", "target", "t0", "done": Event, "ok", "msg"}
        self._jid = 0
        self._lock = threading.Lock()

    # subclass: _send_move(job, cmd) and _send_stop(), connected(), why_down()
    def health(self):
        return (True, "") if self.connected() else (False, self.why_down())

    def busy(self):
        j = self._job
        return j is not None and not j["done"].is_set()

    def start(self, target, on_done=None, timeout=MOVE_TIMEOUT_S):
        """→ (job | None, message). job None = nothing sent (already there, refused, or link down)."""
        ok, why = self.health()
        if not ok:
            return None, f"rail down: {why}"
        if self.busy():
            return None, f"rail busy (moving to {self._job['target'] or 'timed move'})"
        try:
            cmd, tgt, err = plan_move(target, self.pos)
        except ValueError as e:
            return None, str(e)
        if err:
            return None, err
        if cmd is None:
            return None, f"rail already at {tgt}"
        with self._lock:
            self._jid += 1
            job = dict(id=self._jid, target=tgt, cmd=cmd, t0=time.monotonic(), done=threading.Event(),
                       ok=False, msg="", on_done=on_done, timeout=float(timeout))
            self._job = job
        self.moving = True
        self._send_move(job)
        return job, f"rail {cmd} ({self.pos or '?'} → {tgt or cmd})"

    def _finish(self, job, ok, msg, pos=None):
        if job["done"].is_set():
            return
        if pos is not None or ok:
            self.pos = pos if pos is not None else job["target"]
        job["ok"], job["msg"] = bool(ok), msg
        self.moving = False
        job["done"].set()
        cb = job.get("on_done")
        if cb is not None:
            try:
                cb(job)
            except Exception as e:  # noqa: BLE001
                self.log(f"[rail] on_done callback failed: {e}")

    def wait(self, job, idle=None, timeout=None):
        """Block until job finishes; idle(dt) is called meanwhile (e.g. streamer.hold). → (ok, msg)."""
        t_end = time.monotonic() + (job["timeout"] + 5.0 if timeout is None else timeout)
        while not job["done"].is_set():
            if time.monotonic() > t_end:
                self.stop()
                self._finish(job, False, "no answer from the rail — sent stop")
                break
            if idle is not None:
                idle(0.1)
            else:
                job["done"].wait(0.1)
        return job["ok"], job["msg"]

    def goto(self, target, idle=None, timeout=MOVE_TIMEOUT_S):
        """Blocking move. Already there → (True, ...). → (ok, msg)."""
        job, msg = self.start(target, timeout=timeout)
        if job is None:
            return msg.startswith("rail already at"), msg
        return self.wait(job, idle)

    def stop(self):
        self._send_stop()
        j = self._job
        if j is not None and not j["done"].is_set():
            self._finish(j, False, "stopped (X)", pos=None)
            self.pos = None                     # stopped between sensors (the next state report corrects it)

    def status_line(self):
        ok, why = self.health()
        if not ok:
            return f"RAIL DOWN: {why}"
        j = self._job
        if j is not None and not j["done"].is_set():
            return f"rail → {j['target'] or j['cmd']} {time.monotonic() - j['t0']:.0f}s"
        return f"rail {self.pos or '?'}"


class RailLocal(_RailBase):
    """The Uno is plugged into this machine."""

    mode = "local"

    def __init__(self, port="auto", log=print, ser=None, **kw):
        super().__init__(log)
        self.uno = UnoRail(port, log=log, ser=ser, **kw)
        self.pos, self.moving = self.uno.pos, self.uno.moving
        self._cancel = threading.Event()

    def connected(self):
        return self.uno._rx.is_alive()

    def why_down(self):
        return "Uno serial port lost"

    def _send_move(self, job):
        self._cancel.clear()

        def run():
            ok, msg = self.uno.move(job["cmd"], job["target"], job["timeout"], cancel=self._cancel)
            self._finish(job, ok, msg, pos=self.uno.pos)
        threading.Thread(target=run, daemon=True, name="rail-move").start()

    def _send_stop(self):
        self._cancel.set()
        self.uno.stop()

    def close(self):
        if self.busy() or self.uno.moving:
            self.uno.stop()
        self.uno.close()


class RailRemote(_RailBase):
    """Jetson side: tools/rail_pc.py on the PC connects here and drives the Uno."""

    mode = "remote"

    def __init__(self, listen=("0.0.0.0", 5811), peer=None, log=print, link_timeout=3.0):
        import vision_link as vl  # noqa: WPS433
        super().__init__(log)
        self.vl = vl
        self.peer, self.link_timeout = peer, float(link_timeout)
        self._conn = None
        self._last_rx = 0.0
        self.peer_addr = None
        self._why = f"rail PC not connected (Jetson waits on {listen[0]}:{listen[1]}; start tools/rail_pc.py)"
        self._stop_ev = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(listen)
        self._srv.listen(1)
        self._srv.settimeout(0.5)
        self.listen = self._srv.getsockname()
        threading.Thread(target=self._serve, daemon=True, name="rail-serve").start()
        threading.Thread(target=self._ping, daemon=True, name="rail-ping").start()
        self.log(f"[rail] waiting for tools/rail_pc.py on {self.listen[0]}:{self.listen[1]}"
                 + (f" (only {peer})" if peer else ""))

    def connected(self):
        return self._conn is not None and time.monotonic() - self._last_rx < self.link_timeout

    def why_down(self):
        if self._conn is not None:
            return f"rail PC silent for {time.monotonic() - self._last_rx:.1f} s"
        return self._why

    def _send(self, msg):
        conn = self._conn
        if conn is None:
            return False
        try:
            self.vl.send_msg(conn, msg)
            return True
        except OSError as e:
            self._drop(f"send failed ({e})")
            return False

    def _send_move(self, job):
        if not self._send(dict(type="move", id=job["id"], cmd=job["cmd"], target=job["target"], timeout=job["timeout"])):
            self._finish(job, False, "rail link lost")

    def _send_stop(self):
        self._send(dict(type="stop"))

    def _drop(self, why):
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
            self._why = f"rail PC link closed: {why}"
            self.log(f"[rail] PC link closed: {why}")
        j = self._job
        if j is not None and not j["done"].is_set():
            self._finish(j, False, f"rail link lost during the move ({why}); the PC stops the rail")
            self.pos = None

    def _serve(self):
        while not self._stop_ev.is_set():
            try:
                conn, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            if self.peer and addr[0] != self.peer:
                self.log(f"[rail] refused a connection from {addr[0]} (--rail-peer {self.peer})")
                conn.close()
                continue
            if self._conn is not None:
                self._drop("replaced by a new connection")
            self.vl.tune(conn, self.link_timeout)
            self._conn, self.peer_addr, self._last_rx = conn, addr[0], time.monotonic()
            self.log(f"[rail] PC connected from {addr[0]}:{addr[1]}")
            threading.Thread(target=self._read, args=(conn,), daemon=True, name="rail-read").start()

    def _read(self, conn):
        try:
            while self._conn is conn:
                hdr, _ = self.vl.recv_msg(conn)
                self._last_rx = time.monotonic()
                kind = hdr.get("type")
                if kind == "state":
                    j = self._job
                    if j is None or j["done"].is_set():      # between moves the PC's report is the truth
                        self.pos, self.moving = hdr.get("pos"), bool(hdr.get("moving"))
                elif kind == "hello":
                    self.pos, self.moving = hdr.get("pos"), bool(hdr.get("moving"))
                    self.log(f"[rail] PC Uno on {hdr.get('port')}: position {self.pos or 'unknown'}")
                elif kind == "done":
                    j = self._job
                    if j is not None and j["id"] == hdr.get("id"):
                        self._finish(j, hdr.get("ok"), hdr.get("msg", ""), pos=hdr.get("pos"))
                        if not hdr.get("pos"):
                            self.pos = None
        except (OSError, ValueError, self.vl.LinkClosed) as e:
            if self._conn is conn:
                self._drop(str(e) or e.__class__.__name__)

    def _ping(self):
        while not self._stop_ev.is_set():
            time.sleep(0.5)
            if self._conn is not None:
                if time.monotonic() - self._last_rx > self.link_timeout:
                    self._drop(f"no message for {time.monotonic() - self._last_rx:.1f} s")
                else:
                    self._send(dict(type="ping"))

    def close(self):
        if self.busy():
            self._send_stop()
        self._stop_ev.set()
        self._drop("Jetson closing")
        try:
            self._srv.close()
        except OSError:
            pass


def open_rail(listen=None, port=None, peer=None, log=print):
    """--rail-listen HOST:PORT → RailRemote;  --rail-port auto|/dev/... → RailLocal;  neither → None."""
    if listen:
        import vision_link as vl  # noqa: WPS433
        return RailRemote(vl.parse_hostport(listen, 5811), peer=peer, log=log)
    if port:
        return RailLocal(port, log=log)
    return None


# ============================================================================ PC relay (tools/rail_pc.py)
class RailRelay:
    """PC side: hold the Uno open, connect to the Jetson (retry forever), run its move/stop requests.
    Link lost → `s` to the Uno."""

    def __init__(self, jetson, uno: UnoRail, log=print, state_s=0.5, link_timeout=3.0):
        import vision_link as vl  # noqa: WPS433
        self.vl, self.uno, self.log = vl, uno, log
        self.addr = vl.parse_hostport(jetson, 5811)
        self.state_s, self.link_timeout = state_s, link_timeout
        self.stop_ev = threading.Event()
        self._cancel = threading.Event()
        self._busy = threading.Lock()
        self._conn = None
        self._slock = threading.Lock()

    def _send(self, msg):
        conn = self._conn
        if conn is None:
            return
        try:
            with self._slock:
                self.vl.send_msg(conn, msg)
        except OSError:
            pass

    def _run_move(self, hdr):
        with self._busy:
            if self._cancel.is_set():                      # a stop arrived before this thread ran
                self._send(dict(type="done", id=hdr["id"], ok=False, pos=self.uno.pos, msg="stopped before it started"))
                return
            self.log(f"[rail-pc] move {hdr['cmd']} (target {hdr.get('target') or '-'})")
            ok, msg = self.uno.move(hdr["cmd"], hdr.get("target"), float(hdr.get("timeout", MOVE_TIMEOUT_S)),
                                    cancel=self._cancel)
            self.log(f"[rail-pc] {'OK' if ok else 'FAILED'}: {msg}")
            self._send(dict(type="done", id=hdr["id"], ok=ok, pos=self.uno.pos, msg=msg))

    def serve_once(self, conn):
        """One connected session; returns when the link drops."""
        self._conn = conn
        last_rx = [time.monotonic()]
        self._send(dict(type="hello", port=self.uno.port, pos=self.uno.pos, moving=self.uno.moving))

        def reader():
            try:
                while self._conn is conn:
                    hdr, _ = self.vl.recv_msg(conn)
                    last_rx[0] = time.monotonic()
                    kind = hdr.get("type")
                    if kind == "move":
                        if self._busy.locked():
                            self._send(dict(type="done", id=hdr["id"], ok=False, pos=self.uno.pos, msg="rail busy"))
                        else:
                            self._cancel.clear()           # here, in message order: a later stop wins
                            threading.Thread(target=self._run_move, args=(hdr,), daemon=True).start()
                    elif kind == "stop":
                        self._cancel.set()
                        self.uno.stop()
                        self.log("[rail-pc] stop (from the Jetson)")
            except (OSError, ValueError, self.vl.LinkClosed) as e:
                self.log(f"[rail-pc] link: {e or e.__class__.__name__}")
            finally:
                if self._conn is conn:
                    self._conn = None

        rd = threading.Thread(target=reader, daemon=True, name="rail-pc-read")
        rd.start()
        while self._conn is conn and not self.stop_ev.is_set():
            if time.monotonic() - last_rx[0] > self.link_timeout:
                self.log(f"[rail-pc] Jetson silent for {time.monotonic() - last_rx[0]:.1f} s")
                break
            self._send(dict(type="state", pos=self.uno.pos, moving=self.uno.moving, line=self.uno.last_line))
            time.sleep(self.state_s)
        self._conn = None
        try:
            conn.close()
        except OSError:
            pass
        self._cancel.set()
        self.uno.stop()                                    # never leave the rail running without its master
        self.log("[rail-pc] link down → rail stopped (s)")

    def run(self):
        while not self.stop_ev.is_set():
            try:
                conn = socket.create_connection(self.addr, timeout=2.0)
            except OSError as e:
                self.log(f"[rail-pc] Jetson {self.addr[0]}:{self.addr[1]} not reachable ({e}) — retrying")
                self.stop_ev.wait(2.0)
                continue
            conn.settimeout(None)
            self.vl.tune(conn, self.link_timeout)
            self.log(f"[rail-pc] connected to the Jetson {self.addr[0]}:{self.addr[1]}")
            self.serve_once(conn)
            self.stop_ev.wait(1.0)
