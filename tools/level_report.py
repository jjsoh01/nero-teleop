#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auto-leveling test report from a recorded teleop episode (key `e`).

    python tools/level_report.py                         # newest src/data/episodes/*.npz
    python tools/level_report.py src/data/episodes/ep_20261124_181200.npz
    python tools/level_report.py --settle-below 0.2 --disturb-above 1.0

Prints, for the LOCK segments: IMU tilt statistics, the IMU correction the
controller applied (angle between R and R_sent), and every disturbance
(tilt > disturb-above) with the time it took to settle back below settle-below.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
sys.path.insert(0, os.path.join(_SRC, "teleop"))
from nero_stream import log_rot  # noqa: E402


def newest():
    files = sorted(glob.glob(os.path.join(_SRC, "data", "episodes", "*.npz")))
    if not files:
        sys.exit("no episodes in src/data/episodes — record one with `e` in the teleop (--imu needed)")
    return files[-1]


def pct(a, q):
    return float(np.nanpercentile(a, q)) if np.isfinite(a).any() else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", nargs="?", default=None)
    ap.add_argument("--settle-below", type=float, default=0.2, help="deg")
    ap.add_argument("--disturb-above", type=float, default=1.0, help="deg")
    a = ap.parse_args()
    path = a.npz or newest()
    d = np.load(path)
    meta_path = os.path.splitext(path)[0] + ".json"
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    t = d["t"] - d["t"][0]
    print(f"episode {os.path.basename(path)}  {t[-1]:.1f} s  {len(t)} cycles  "
          f"({len(t) / max(t[-1], 1e-9):.0f} Hz)  {meta.get('started', '')}")
    if "imu_tilt_deg" not in d.files:
        sys.exit("no IMU columns in this episode — run the teleop with --imu and press i first")
    tilt = d["imu_tilt_deg"].astype(float)
    locked = d["locked"].astype(bool)
    corr = np.array([math.degrees(np.linalg.norm(log_rot(Rs.reshape(3, 3) @ R.reshape(3, 3).T)))
                     for R, Rs in zip(d["R"], d["R_sent"])])
    v = np.linalg.norm(d["v_base"][:, :3], axis=1)
    moving = v > 0.01

    def block(name, m):
        if not m.any():
            print(f"{name:<22} (none)")
            return
        x = tilt[m]
        print(f"{name:<22} {m.sum() / len(t) * t[-1]:6.1f} s   tilt mean {np.nanmean(x):5.2f}°  "
              f"p95 {pct(x, 95):5.2f}°  max {np.nanmax(x):5.2f}°   IMU corr mean {corr[m].mean():.2f}° "
              f"max {corr[m].max():.2f}°")

    print(f"{'segment':<22} {'time':>6}")
    block("LOCK, still", locked & ~moving)
    block("LOCK, moving", locked & moving)
    block("FREE", ~locked)
    valid = np.isfinite(tilt)
    print(f"IMU samples valid {valid.mean() * 100:.0f}%,  IMU corr saturated (≥ 6°): {(corr >= 5.99).sum()} cycles")

    # disturbances: tilt rises above threshold in LOCK → time until it stays below settle-below for 0.3 s
    print(f"\ndisturbances in LOCK (tilt > {a.disturb_above}°) and settle time (< {a.settle_below}° for 0.3 s):")
    i, n, found = 0, len(t), 0
    dt = float(np.median(np.diff(t))) if n > 1 else 0.01
    hold = max(1, int(0.3 / dt))
    while i < n:
        if locked[i] and np.isfinite(tilt[i]) and tilt[i] > a.disturb_above:
            t0, peak = t[i], tilt[i]
            j = i
            while j < n and locked[j]:
                peak = max(peak, tilt[j]) if np.isfinite(tilt[j]) else peak
                w = tilt[j:j + hold]
                if len(w) == hold and np.all(w < a.settle_below):
                    break
                j += 1
            if j < n and locked[j]:
                print(f"  t={t0:6.1f} s  peak {peak:5.2f}°  settled in {t[j] - t0:5.2f} s")
            else:
                print(f"  t={t0:6.1f} s  peak {peak:5.2f}°  not settled before LOCK ended / episode end")
            found += 1
            i = max(j, i + 1)
        else:
            i += 1
    if not found:
        print("  none")


if __name__ == "__main__":
    main()
