#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rail CLI — talks to the Arduino Uno rail controller ("레일 지휘 v4 (포토센서)")
exactly like the Arduino serial monitor does, so the IDE monitor must be CLOSED.

    python tools/rail.py status                 # sensors / position / running?
    python tools/rail.py sw2                     # move to photo sensor 2 (sw1 = top end, sw4 = bottom end)
    python tools/rail.py u 10                    # up for 10 s        (d 10 = down for 10 s)
    python tools/rail.py u sw2                   # up until sensor 2  (d sw2 = down until sensor 2)
    python tools/rail.py stop                    # s
    python tools/rail.py raw "u,3"               # send any firmware command verbatim
    python tools/rail.py                         # interactive: keeps the port open (no Uno reset per command)

Protocol: /dev/ttyACM0 (Arduino Uno), 9600 baud, one command per line. Firmware help (`?`):
    ? / m / sw1~4 / u,sw2 / d,sw2 / u,10 / d,10 / s          (number = seconds)
Opening the port resets the Uno (DTR) and it prints a banner for ~2 s; the CLI waits that out.
The first command after that reset is answered "Unknown" and does nothing, so the CLI sends one `s`
first (primer). Give sensor moves a direction: u,sw1 / d,sw2 (bare sw2 leaves it to the firmware).
Ctrl-C during a move sends `s` first. The teleop / recipe side lives in src/demo/rail_remote.py
(tools/rail_pc.py relays it when the Uno is on the desktop PC).
"""
from __future__ import annotations

import argparse
import glob
import sys
import time

import serial

BAUD = 9600
BANNER = "레일 지휘"


def find_port(explicit=None):
    if explicit:
        return explicit
    cands = sorted(glob.glob("/dev/serial/by-id/usb-Arduino*"))
    if not cands:
        raise SystemExit("no Arduino on /dev/serial/by-id (plugged in? `ls /dev/serial/by-id`)")
    return cands[0]


class Rail:
    def __init__(self, port=None, log=print):
        self.port = find_port(port)
        self.log = log
        try:
            self.ser = serial.Serial(self.port, BAUD, timeout=0.1)
        except serial.SerialException as e:
            raise SystemExit(f"{self.port}: {e} — Arduino IDE serial monitor still open?") from e
        self._wait_banner()
        self.ser.write(b"s\n")          # primer: the first command after the reset is answered "Unknown"
        self.read_lines(1.0)

    def _wait_banner(self, timeout=3.0):
        """The Uno resets when the port opens; swallow its banner (and show it once)."""
        t0, raw = time.monotonic(), b""
        while time.monotonic() - t0 < timeout:
            raw += self.ser.read(256)
            buf = raw.decode("utf-8", "replace")
            if BANNER in buf and buf.rstrip().endswith("상태"):
                break
        self.ser.reset_input_buffer()
        for line in raw.decode("utf-8", "replace").splitlines():
            if line.strip():
                self.log(f"[rail] {line.strip()}")

    def read_lines(self, seconds):
        t0, raw, out = time.monotonic(), b"", []
        while time.monotonic() - t0 < seconds:
            raw += self.ser.read(256)
            while b"\n" in raw:
                line, raw = raw.split(b"\n", 1)
                line = line.decode("utf-8", "replace").strip()
                if line:
                    out.append(line)
                    self.log(f"[rail] {line}")
        tail = raw.decode("utf-8", "replace").strip()
        if tail:
            out.append(tail)
            self.log(f"[rail] {tail}")
        return out

    def send(self, cmd, listen=1.0):
        self.ser.write((cmd.strip() + "\n").encode("utf-8"))
        return self.read_lines(listen)

    def stop(self):
        return self.send("s", 0.8)

    def status(self):
        return self.send("?", 1.0)

    def move(self, cmd, max_s):
        """Send a motion command and echo the firmware while it runs.
        Timed moves listen for the duration + 1.5 s; sensor moves until a line says it stopped
        (or max_s). Ctrl-C sends `s`."""
        try:
            self.ser.write((cmd + "\n").encode("utf-8"))
            t0, raw = time.monotonic(), b""
            while time.monotonic() - t0 < max_s:
                raw += self.ser.read(256)
                while b"\n" in raw:
                    line, raw = raw.split(b"\n", 1)
                    line = line.decode("utf-8", "replace").strip()
                    if line:
                        self.log(f"[rail] {line}")
                        if "도착" in line or ("정지" in line and "상태" in line and time.monotonic() - t0 > 0.5):
                            return True
            if cmd.split(",")[-1].startswith("sw"):
                self.log(f"[rail] no arrival after {max_s:.0f} s → s")
                self.stop()
                return False
            return True
        except KeyboardInterrupt:
            self.log("[rail] Ctrl-C → s")
            self.stop()
            return False

    def close(self):
        self.ser.close()


def build_cmd(args):
    """CLI words → firmware command, and how long to listen."""
    a = [x.lower() for x in args]
    if not a:
        return None, 0
    if a[0] in ("status", "?"):
        return "?", 1.0
    if a[0] in ("stop", "s"):
        return "s", 0.8
    if a[0] in ("sw1", "sw2", "sw3", "sw4"):
        return a[0], 75.0
    if a[0] in ("u", "d", "up", "down"):
        if len(a) < 2:
            raise SystemExit("u/d needs a target: seconds (u 10) or a sensor (u sw2)")
        tgt = a[1]
        if tgt in ("sw1", "sw2", "sw3", "sw4"):
            return f"{a[0][0]},{tgt}", 75.0
        try:
            sec = float(tgt)
        except ValueError as e:
            raise SystemExit(f"'{tgt}' is neither seconds nor sw1..sw4") from e
        return f"{a[0][0]},{int(sec) if sec == int(sec) else sec}", sec + 1.5
    if a[0] == "raw":
        return " ".join(args[1:]), 3.0
    if a[0] in ("m", "monitor"):
        return "m", 3.0
    raise SystemExit(f"unknown command {args[0]!r} — see --help")


def interactive(rail):
    print("rail> commands: status | sw1 sw2 sw3 sw4 | u <s|swN> | d <s|swN> | stop | raw <cmd> | quit")
    while True:
        try:
            line = input("rail> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("q", "quit", "exit"):
            break
        cmd, listen = build_cmd(line.split())
        if cmd is None:
            continue
        if cmd in ("?", "s", "m") or line.split()[0].lower() == "raw":
            rail.send(cmd, listen)
        else:
            rail.move(cmd, listen)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--port", default=None, help="serial port (default: first /dev/serial/by-id/usb-Arduino*)")
    ap.add_argument("words", nargs="*", help="status | sw1..4 | u <s|swN> | d <s|swN> | stop | raw <cmd>")
    a = ap.parse_args()
    rail = Rail(a.port)
    try:
        if not a.words:
            interactive(rail)
            return
        cmd, listen = build_cmd(a.words)
        if cmd in ("?", "s", "m") or a.words[0].lower() == "raw":
            rail.send(cmd, listen)
        else:
            ok = rail.move(cmd, listen)
            sys.exit(0 if ok else 1)
    finally:
        rail.close()


if __name__ == "__main__":
    main()
