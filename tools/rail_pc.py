#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rail relay on the desktop PC: the Arduino Uno rail stays plugged into the PC, the Jetson's
teleop / recipe runner drives it over the direct link (its own port, independent of the vision link).

    ~/venv/bin/python tools/rail_pc.py --jetson 192.168.50.2:5811              # Uno = first /dev/serial/by-id/usb-Arduino*
    ~/venv/bin/python tools/rail_pc.py --jetson 192.168.50.2:5811 --port /dev/ttyACM0

Close the Arduino IDE serial monitor first (it holds the port). Needs only pyserial (+ numpy, as vision_pc).
The Jetson must run with --rail-listen 192.168.50.2:5811. When the link drops the rail is stopped (s).
Ctrl-C stops the rail and exits.
"""
from __future__ import annotations

import argparse
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(_SRC, "demo"))

import rail_remote as rr  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--jetson", required=True, metavar="HOST:PORT", help="the Jetson's --rail-listen address")
    ap.add_argument("--port", default="auto", help="Uno serial port (default: first /dev/serial/by-id/usb-Arduino*)")
    ap.add_argument("--quiet", action="store_true", help="do not echo the firmware's status lines")
    a = ap.parse_args()

    def echo(line):
        if not (a.quiet and rr.parse_status(line) is not None):
            print(f"[rail] {line}", flush=True)

    uno = rr.UnoRail(a.port, on_line=echo)
    relay = rr.RailRelay(a.jetson, uno)
    try:
        relay.run()
    except KeyboardInterrupt:
        print("\n[rail-pc] Ctrl-C → s")
    finally:
        relay.stop_ev.set()
        uno.stop()
        uno.close()


if __name__ == "__main__":
    main()
