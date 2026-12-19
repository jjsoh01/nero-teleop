#!/usr/bin/env python3
"""Button panel for the distributed setup, in the desktop's browser (stdlib only: no Tk/Qt needed).

    ~/venv/bin/python tools/gui_pc.py                 # then open http://127.0.0.1:8765
    ~/venv/bin/python tools/gui_pc.py --jetson 192.168.50.2 --ssh me@192.168.50.2

What it does
  * starts / stops the three programs: the teleop on the Jetson (over ssh, detached with nohup, so it
    keeps running when this panel closes), tools/vision_pc.py and tools/rail_pc.py here;
  * connects to the teleop's --control-listen port (5812): every button sends the same key as the
    terminal (rail stop is sent "urgent" and works even during an automatic move), and the status
    and the log come back.

Manual control never depends on this panel: the puck and the terminal keys keep working. The panel
cannot start anything during an automatic move (go to a station, d, u, wizards), but its red
"팔 비상정지" button / Esc (urgent "arm_stop", 2026-12-18) aborts one: the arm holds where it is, the rail
stops, puck and keys stay locked until "해제" (urgent "arm_release") or the terminal key E.
The page is served on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "tools", "gui", "panel.html")
ASSETS = os.path.join(ROOT, "assets", "nero")                       # tools/fetch_nero_urdf.sh (3D view)
TELEOP_PAT = "src/teleop/[s]pacemouse_teleop.py"         # [s]: pgrep/pkill must not match their own shell
REMOTE_OUT = "src/data/logs/gui_teleop.out"
LABELS = os.path.expanduser("~/.config/nero-teleop/gui_labels.json")   # station button names (display only)


class Hub:
    """Fan-out to the browser tabs (server-sent events) + a short history for a fresh tab."""

    def __init__(self):
        self.clients = set()
        self.lock = threading.Lock()
        self.logs = []
        self.status = None
        self.state = {}

    def publish(self, msg):
        with self.lock:
            if msg.get("t") == "log":
                self.logs.append(msg)
                del self.logs[:-400]
            elif msg.get("t") == "status":
                self.status = msg
            elif msg.get("t") == "state":
                self.state = msg
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def log(self, src, line):
        self.publish(dict(t="log", src=src, line=line))

    def subscribe(self):
        q = queue.Queue(maxsize=3000)
        with self.lock:
            for m in [self.state] + self.logs + ([self.status] if self.status else []):
                if m:
                    q.put_nowait(m)
            self.clients.add(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.discard(q)


class ControlClient:
    """PC side of src/teleop/control_link.py; reconnects by itself."""

    def __init__(self, hub, addr, on_change):
        self.hub, self.addr, self.on_change = hub, addr, on_change
        self.sock = None
        self.lock = threading.Lock()
        self.why = "not connected yet"
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def up(self):
        return self.sock is not None

    def send(self, msg):
        with self.lock:
            s = self.sock
            if s is None:
                return False, f"teleop link down ({self.why})"
            try:
                s.sendall((json.dumps(msg) + "\n").encode())
                return True, ""
            except OSError as e:
                return False, f"send failed: {e}"

    def _run(self):
        while True:
            try:
                s = socket.create_connection(self.addr, timeout=1.5)
            except OSError as e:
                self.why = f"{self.addr[0]}:{self.addr[1]} {e.__class__.__name__}"
                time.sleep(1.0)
                continue
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            s.settimeout(3.0)                                # status comes at ~4 Hz: 3 s silence = dead
            self.sock = s
            self.on_change()
            self.hub.log("gui", f"teleop link up ({self.addr[0]}:{self.addr[1]})")
            f = s.makefile("rb")
            why = "closed"
            try:
                for raw in f:
                    try:
                        msg = json.loads(raw)
                    except ValueError:
                        continue
                    if msg.get("t") == "log":
                        msg["src"] = "teleop"
                    self.hub.publish(msg)
            except OSError as e:
                why = f"{e.__class__.__name__}: {e}"
            with self.lock:
                self.sock = None
            try:
                s.close()
            except OSError:
                pass
            self.why = why
            self.hub.log("gui", f"teleop link down ({why})")
            self.hub.publish(dict(t="status", gone=True))
            self.on_change()
            time.sleep(1.0)


class LocalProc:
    """vision_pc.py / rail_pc.py on this PC; output goes to the panel's log."""

    def __init__(self, hub, name, argv):
        self.hub, self.name, self.argv = hub, name, argv
        self.p = None

    @property
    def running(self):
        return self.p is not None and self.p.poll() is None

    def start(self):
        if self.running:
            return False, f"{self.name} already running (pid {self.p.pid})"
        self.hub.log("gui", f"start {self.name}: {' '.join(self.argv)}")
        self.p = subprocess.Popen(self.argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._pump, args=(self.p,), daemon=True).start()
        return True, ""

    def _pump(self, p):
        for line in p.stdout:
            self.hub.log(self.name, line.rstrip())
        self.hub.log("gui", f"{self.name} exited (code {p.wait()})")

    def stop(self):
        if not self.running:
            return False, f"{self.name} not running"
        p = self.p
        p.send_signal(signal.SIGINT)                     # rail_pc stops the rail on its way out
        try:
            p.wait(4.0)
        except subprocess.TimeoutExpired:
            p.terminate()
        return True, ""


class Panel:
    def __init__(self, a):
        self.a = a
        self.hub = Hub()
        self.pc_ip = a.pc_ip or self._my_ip(a.jetson)
        py = [sys.executable, "-u"]
        vision = (py + ["tools/vision_pc.py", "--jetson", f"{a.jetson}:{a.vision_port}", "--stream", f"127.0.0.1:{a.stream_port}"]
                  + (["--view"] if a.vision_window else []))
        self.procs = {"vision": LocalProc(self.hub, "vision", vision),
                      "rail": LocalProc(self.hub, "rail", py + ["tools/rail_pc.py", "--jetson", f"{a.jetson}:{a.rail_port}"])}
        try:
            with open(LABELS) as f:
                self.labels = {str(k): str(v) for k, v in json.load(f).items()}
        except (OSError, ValueError):
            self.labels = {}
        self.teleop_remote = None                         # True / False / None (unknown) from pgrep over ssh
        self._tail = None
        self.ctl = ControlClient(self.hub, (a.jetson, a.control_port), self.push_state)
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def _my_ip(host):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((host, 9))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except OSError:
            return None

    def push_state(self):
        self.hub.publish(dict(t="state", control=self.ctl.up, control_why=self.ctl.why,
                              teleop=self.teleop_remote, vision=self.procs["vision"].running,
                              rail=self.procs["rail"].running, jetson=self.a.jetson, pc_ip=self.pc_ip,
                              labels=self.labels, stream=f"http://127.0.0.1:{self.a.stream_port}/stream"))

    def set_label(self, name, label):
        name, label = str(name), str(label).strip()[:40]
        if not name or len(name) > 60:
            return False, "bad station name"
        if label and label != name:
            self.labels[name] = label
        else:
            self.labels.pop(name, None)
        os.makedirs(os.path.dirname(LABELS), exist_ok=True)
        tmp = LABELS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.labels, f, ensure_ascii=False, indent=1)
        os.replace(tmp, LABELS)
        self.push_state()
        return True, ""

    def _ssh(self, cmd, timeout=10):
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self.a.ssh, cmd]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
            return r.returncode, (r.stdout + r.stderr).strip()
        except subprocess.TimeoutExpired:
            return 255, "ssh timed out"

    def _watch(self):
        while True:
            if self.a.demo:
                self.teleop_remote = self.ctl.up
            else:
                rc, _ = self._ssh(f"pgrep -f '{TELEOP_PAT}' >/dev/null", timeout=6)
                self.teleop_remote = True if rc == 0 else (False if rc == 1 else None)
            if self.ctl.up and self._tail is not None:
                self._stop_tail()                         # the link carries the log now
            self.push_state()
            time.sleep(3.0)

    # ---- teleop on the Jetson ---------------------------------------------------
    def teleop_args(self, o):
        args = []
        if o.get("camera", True):
            args += ["--camera", "--vision-listen", f"{self.a.jetson}:{self.a.vision_port}"]
        if o.get("xl430", True):
            args += ["--xl430"]
            if o.get("force") not in (None, ""):
                args += ["--xl430-force", str(float(o["force"]))]
        if o.get("rail", True):
            args += ["--rail-listen", f"{self.a.jetson}:{self.a.rail_port}"]
        imu = o.get("imu", "checkpoint")
        args += {"loop": ["--imu-loop"], "checkpoint": ["--imu-checkpoint"], "monitor": ["--no-imu-loop"], "off": ["--no-imu"]}[imu]
        if o.get("hover_mm") not in (None, ""):
            args += ["--hover-mm", str(float(o["hover_mm"]))]
        args += ["--control-listen", f"{self.a.jetson}:{self.a.control_port}"]
        if self.pc_ip:
            args += ["--vision-peer", self.pc_ip, "--rail-peer", self.pc_ip, "--control-peer", self.pc_ip]
        args += shlex.split(o.get("extra") or "")
        return args

    def teleop_start(self, o):
        try:
            args = self.teleop_args(o)
        except (ValueError, KeyError) as e:
            return False, f"bad option: {e}"
        cmd = (f"cd {self.a.remote_dir} && if pgrep -f '{TELEOP_PAT}' >/dev/null; then echo ALREADY; exit 3; fi; "
               f"PYTHONUNBUFFERED=1 nohup setsid bash tools/start.sh {' '.join(shlex.quote(x) for x in args)} "
               f"> {REMOTE_OUT} 2>&1 < /dev/null & echo STARTED")
        self.hub.log("gui", f"start teleop on {self.a.ssh}: bash tools/start.sh {' '.join(args)}")
        rc, out = self._ssh(cmd)
        if "ALREADY" in out:
            return False, "teleop already running on the Jetson"
        if rc != 0 or "STARTED" not in out:
            return False, f"ssh failed ({rc}): {out[-300:]}"
        self._start_tail()
        return True, ""

    def _start_tail(self):
        self._stop_tail()
        argv = ["ssh", "-o", "BatchMode=yes", self.a.ssh, f"tail -n +1 -F {self.a.remote_dir}/{REMOTE_OUT}"]
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             text=True, bufsize=1)
        self._tail = p

        def pump():
            t_end = time.monotonic() + 90
            for line in p.stdout:
                if not line.startswith("[hud]"):
                    self.hub.log("jetson", line.rstrip())
                if time.monotonic() > t_end:
                    break
            if p.poll() is None:
                p.terminate()
        threading.Thread(target=pump, daemon=True).start()

    def _stop_tail(self):
        p, self._tail = self._tail, None
        if p is not None and p.poll() is None:
            p.terminate()

    def teleop_stop(self):
        if self.ctl.up:
            ok, why = self.ctl.send(dict(keys="q"))
            if ok:
                return True, "sent q"
        rc, out = self._ssh(f"pkill -INT -f '{TELEOP_PAT}'")
        return (True, "sent Ctrl-C over ssh") if rc == 0 else (False, f"nothing to stop ({out or rc})")

    # ---- api ------------------------------------------------------------------
    def api(self, path, body):
        if path == "/api/keys":
            keys = str(body.get("keys", ""))
            if not keys or len(keys) > 8:
                return False, "bad keys"
            return self.ctl.send(dict(keys=keys))
        if path == "/api/label":
            ok, msg = self.set_label(body.get("name", ""), body.get("label", ""))
            return ok, msg
        if path == "/api/cmd" and body.get("cmd") == "rail_jog":
            try:
                secs = float(body.get("s", 0))
            except (TypeError, ValueError):
                secs = 0.0
            if body.get("dir") not in ("u", "d") or not 0.05 <= secs <= 10.0:
                return False, "bad jog"
            return self.ctl.send(dict(cmd="rail_jog", dir=body["dir"], s=secs))
        if path == "/api/cmd" and body.get("cmd") == "cycle":
            spec = str(body.get("spec", "")).strip()
            try:
                rep = int(body.get("repeat", 1))
            except (TypeError, ValueError):
                rep = 0
            if not spec or len(spec) > 300 or not 1 <= rep <= 100:
                return False, "bad cycle"
            return self.ctl.send(dict(cmd="cycle", spec=spec, repeat=rep))
        if path == "/api/cmd":
            if body.get("cmd") != "delete_station" or not str(body.get("name", "")).strip():
                return False, "bad command"
            name = str(body["name"])
            ok, msg = self.ctl.send(dict(cmd="delete_station", name=name))
            if ok and name in self.labels:
                self.set_label(name, "")
            return ok, msg
        if path == "/api/urgent":
            return self.ctl.send(dict(urgent=str(body.get("what", ""))))
        if path == "/api/proc":
            if self.a.demo and body.get("name") != "vision":
                return False, "demo mode: only the vision button works (no Jetson teleop, no rail)"
            name, action = body.get("name"), body.get("action")
            if name == "teleop":
                r = self.teleop_start(body.get("opts") or {}) if action == "start" else self.teleop_stop()
            elif name in self.procs:
                pr = self.procs[name]
                r = pr.start() if action == "start" else pr.stop()
            else:
                return False, "unknown program"
            self.push_state()
            return r
        return False, "unknown endpoint"

    def close(self):
        for pr in self.procs.values():
            if pr.running:
                pr.stop()
        self._stop_tail()


def make_handler(panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0] in ("/", "/index.html", "/demo"):     # /demo: same page, demo layout
                with open(PAGE, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path.startswith("/nero/"):
                rel = self.path[len("/nero/"):].split("?")[0]
                if rel not in ("urdf/nero_description.urdf",) and not (
                        rel.startswith("meshes/") and rel.endswith(".stl") and "/" not in rel[7:] and ".." not in rel):
                    self.send_error(404)
                    return
                fp = os.path.join(ASSETS, rel)
                if not os.path.isfile(fp):
                    self.send_error(404, "run: bash tools/fetch_nero_urdf.sh")
                    return
                with open(fp, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream" if rel.endswith(".stl") else "text/xml")
                self.send_header("Cache-Control", "max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                q = panel.hub.subscribe()
                try:
                    while True:
                        try:
                            msg = q.get(timeout=10)
                            self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    panel.hub.unsubscribe(q)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.headers.get("X-Nero") != "1":        # other web pages can't send this header without CORS
                self.send_error(403)
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            ok, msg = panel.api(self.path, body)
            if not ok:
                panel.hub.log("gui", f"{self.path} {body}: {msg}")
            self._json(200, dict(ok=ok, msg=msg, labels=panel.labels))
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jetson", default="192.168.50.2", help="the Jetson's IP on the direct link")
    ap.add_argument("--ssh", default=None, help="ssh target for the Jetson (default: --jetson, your user name)")
    ap.add_argument("--remote-dir", default="~/nero-teleop")
    ap.add_argument("--pc-ip", default=None, help="this PC's IP as the Jetson sees it (default: found from the route)")
    ap.add_argument("--vision-port", type=int, default=5810)
    ap.add_argument("--rail-port", type=int, default=5811)
    ap.add_argument("--control-port", type=int, default=5812)
    ap.add_argument("--vision-window", action="store_true", help="also open vision_pc.py's own camera window (the panel shows the view anyway)")
    ap.add_argument("--stream-port", type=int, default=8766, help="vision_pc.py's camera stream for the panel (127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="web page port (127.0.0.1 only)")
    ap.add_argument("--demo", action="store_true",
                    help="UI preview against a local --dry-run teleop: only the vision button works (teleop / rail refused)")
    a = ap.parse_args()
    a.ssh = a.ssh or a.jetson
    panel = Panel(a)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(panel))
    srv.daemon_threads = True
    print(f"[gui] open http://127.0.0.1:{a.port}   (Jetson {a.jetson}, this PC {panel.pc_ip}; Ctrl-C quits)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        panel.close()
        print("[gui] closed (vision_pc / rail_pc stopped here; the teleop on the Jetson keeps running)")


if __name__ == "__main__":
    main()
