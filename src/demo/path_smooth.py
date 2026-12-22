#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Turn a hand-driven (spacemouse) joint recording into a robot-like trajectory.

    t_s, q_s, info = smooth_path(t, q, fk, tol_m=0.015, qdot_max=1.0, qddot_max=2.0)

1. drop pauses / duplicates,
2. resample uniformly along the joint path and low-pass it (Gaussian, sigma =
   smooth_deg of joint-chord length, halved until the TCP stays within tol_m of
   the demonstration) — tremor and wiggles disappear, the route is kept,
3. a trapezoidal speed profile along the smoothed path capped by qdot_max /
   qddot_max per joint (bends slow down), resampled at dt.

`info` reports the waypoint count, the max TCP deviation from the demonstration
and the new duration. The first and last joint vectors are kept exactly.
"""
from __future__ import annotations

import math

import numpy as np


def _rdp(points, tol):
    """Indices kept by Ramer-Douglas-Peucker on an N x d polyline."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 3:
        return list(range(n))
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        pa, pb = pts[a], pts[b]
        d = pb - pa
        L2 = float(d @ d)
        seg = pts[a + 1:b]
        if L2 < 1e-12:
            dist = np.linalg.norm(seg - pa, axis=1)
        else:
            tt = np.clip((seg - pa) @ d / L2, 0.0, 1.0)
            dist = np.linalg.norm(seg - pa - np.outer(tt, d), axis=1)
        i = int(np.argmax(dist))
        if dist[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return [int(i) for i in np.where(keep)[0]]


def _catmull_rom(P, samples_per_seg=40, alpha=0.5):
    """Centripetal Catmull-Rom through the rows of P (K x d). Returns M x d."""
    P = np.asarray(P, float)
    K = len(P)
    if K == 1:
        return P.copy()
    if K == 2:
        s = np.linspace(0, 1, samples_per_seg + 1)[:, None]
        return P[0] + s * (P[1] - P[0])
    ext = np.vstack([P[0] + (P[0] - P[1]), P, P[-1] + (P[-1] - P[-2])])
    out = []
    for i in range(K - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]

        def tj(ti, pi, pj):
            return ti + max(np.linalg.norm(pj - pi), 1e-9) ** alpha

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        ts = np.linspace(t1, t2, samples_per_seg, endpoint=(i == K - 2))
        for t in ts:
            A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
            out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    return np.asarray(out)


def _trapezoid(L, v_max, a_max, dt):
    """Path parameter s(t) in [0, L] with a trapezoidal / triangular speed profile."""
    if L <= 1e-9:
        return np.array([0.0]), np.array([0.0])
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc ** 2
    if 2 * d_acc >= L:                       # triangular
        t_acc = math.sqrt(L / a_max)
        v_max = a_max * t_acc
        T = 2 * t_acc
        t = np.arange(0.0, T + dt, dt)
        s = np.where(t < t_acc, 0.5 * a_max * t ** 2, L - 0.5 * a_max * np.maximum(T - t, 0) ** 2)
    else:
        t_flat = (L - 2 * d_acc) / v_max
        T = 2 * t_acc + t_flat
        t = np.arange(0.0, T + dt, dt)
        s = np.where(t < t_acc, 0.5 * a_max * t ** 2,
                     np.where(t < t_acc + t_flat, d_acc + v_max * (t - t_acc),
                              L - 0.5 * a_max * np.maximum(T - t, 0) ** 2))
    return t, np.clip(s, 0.0, L)


def _resample_uniform(q, step):
    """Resample a joint polyline at uniform joint-chord spacing `step` [rad]."""
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    if L < 1e-9:
        return q[:1].copy(), cum[:1]
    su = np.linspace(0.0, L, max(int(L / step) + 1, 2))
    return np.column_stack([np.interp(su, cum, q[:, j]) for j in range(q.shape[1])]), su


def _dist_to_polyline(points, poly):
    """For each point, distance to the nearest SEGMENT of the polyline (not just its vertices)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    out = np.empty(len(points))
    for k, p in enumerate(points):
        tt = np.clip(np.einsum("ij,j->i", p - a, np.ones(3)) * 0 + np.einsum("ij,ij->i", p - a, ab) / L2, 0.0, 1.0)
        out[k] = np.min(np.linalg.norm(p - (a + tt[:, None] * ab), axis=1))
    return out


def _gauss_smooth(q, sigma_samples):
    """Gaussian low-pass along the path with edge padding (endpoints move little)."""
    if sigma_samples < 0.5:
        return q.copy()
    r = int(math.ceil(3 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    pad = np.vstack([np.repeat(q[:1], r, axis=0), q, np.repeat(q[-1:], r, axis=0)])
    return np.column_stack([np.convolve(pad[:, j], k, mode="valid") for j in range(q.shape[1])])


def smooth_path(t, q, fk, tol_m=0.015, qdot_max=1.0, qddot_max=2.0, dt=0.01, smooth_deg=6.0, min_wp_dq=0.02,
                ease_s=0.0, min_duration=0.0, ease_dev_m=0.010):
    """Robot-like version of a hand-driven joint recording that stays close to it:
    pauses removed → uniform resampling along the joint path → Gaussian low-pass
    (sigma = smooth_deg of joint-chord length; halved until the TCP stays within
    tol_m of the demonstration) → trapezoidal speed profile under the joint
    speed / acceleration caps. fk(q) -> (R, p). Returns (t_new, q_new, info).
    min_duration [s]: stretch the time law uniformly to at least this long (2026-12-22: the arm's part of a
    rail move fills the rail's time instead of a burst and a stop). ease_s [s] (2026-12-22, user: the
    accelerations go "ta-da-dak"): the timed path is run through two moving averages of ease_s/2 (ends held),
    so the acceleration ramps (over ~ease_s/2) instead of jumping; never faster or harder than the
    trapezoid; halved while it cuts a bend by more than ease_dev_m (10 mm: the middle is free space). The duration grows by about ease_s."""
    t = np.asarray(t, float)
    q = np.asarray(q, float)
    n, nj = q.shape
    keep = [0]
    for i in range(1, n):
        if np.abs(q[i] - q[keep[-1]]).max() > 1e-3:
            keep.append(i)
    if keep[-1] != n - 1:
        keep.append(n - 1)
    q1 = q[keep]
    p1 = np.array([fk(qi)[1] for qi in q1])
    step = math.radians(0.5)
    qu, su = _resample_uniform(q1, step)
    if len(qu) < 3:
        return np.array([0.0, dt]), np.vstack([q[0], q[-1]]), dict(waypoints=2, max_dev_mm=0.0, duration_s=dt,
                                                                   raw_duration_s=float(t[-1] - t[0]), raw_points=int(n))
    sigma_deg = float(smooth_deg)
    for _ in range(4):
        dense = _gauss_smooth(qu, math.radians(sigma_deg) / step)
        dense[0], dense[-1] = q[0], q[-1]
        p_d = np.array([fk(qi)[1] for qi in dense[::max(1, len(dense) // 150)]])
        dev = float(np.max(_dist_to_polyline(p_d, p1)))
        if dev <= tol_m or sigma_deg <= 2.0:            # never below 2 deg: that is the whole point
            break
        sigma_deg /= 2.0
    # time law on the smoothed path: a speed limit v(s) from the joint speed cap (slope) and the
    # joint accel cap at bends (curvature), then forward/backward passes with the accel cap, so
    # straight stretches run fast and only the bends slow down
    seg = np.diff(dense, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    L = float(seg_len.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    m = max(int(L / 0.005), 50)
    su2 = np.linspace(0.0, L, m)
    dense_u = np.column_stack([np.interp(su2, cum, dense[:, j]) for j in range(nj)])
    ds = su2[1] - su2[0]
    dq_ds = np.gradient(dense_u, ds, axis=0)
    d2q_ds2 = np.gradient(dq_ds, ds, axis=0)
    slope = np.maximum(np.max(np.abs(dq_ds), axis=1), 1e-6)
    curv = np.max(np.abs(d2q_ds2), axis=1)
    # tangential + centripetal accelerations add up: give each ~60 % of the cap
    v_lim = qdot_max / slope
    v_lim = np.minimum(v_lim, np.sqrt(0.6 * qddot_max / np.maximum(curv, 1e-9)))
    a_path = 0.6 * qddot_max / float(np.max(slope))
    v = np.minimum(v_lim, 1e9)
    v[0] = 0.0
    for i in range(1, m):                                   # forward: accelerate within the cap
        v[i] = min(v_lim[i], math.sqrt(v[i - 1] ** 2 + 2 * a_path * ds))
    v[-1] = 0.0
    for i in range(m - 2, -1, -1):                          # backward: be able to brake
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_path * ds))
    v_mid = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-4)
    t_u = np.concatenate([[0.0], np.cumsum(ds / v_mid)])
    stretch = 1.0
    if min_duration > t_u[-1] > 0:
        stretch = float(min_duration / t_u[-1])
        t_u = t_u * stretch
    t_new = np.arange(0.0, t_u[-1] + dt, dt)
    s_new = np.interp(t_new, t_u, su2)
    q_new = np.column_stack([np.interp(s_new, su2, dense_u[:, j]) for j in range(nj)])
    q_new[0], q_new[-1] = q[0], q[-1]
    eased = 0.0
    tw = float(ease_s)
    if tw >= 2 * dt and len(q_new) > 2:
        p_ref = np.array([fk(qi)[1] for qi in q_new[::max(1, len(q_new) // 150)]])
        while tw >= 2 * dt:
            q_e = ease(q_new, tw, dt)
            p_e = np.array([fk(qi)[1] for qi in q_e[::max(1, len(q_e) // 150)]])
            if float(np.max(_dist_to_polyline(p_e, p_ref))) <= ease_dev_m:
                q_new, eased = q_e, tw
                break
            tw /= 2.0
        t_new = np.arange(len(q_new)) * dt
    info = dict(waypoints=int(len(dense)), max_dev_mm=dev * 1e3, duration_s=float(t_new[-1]),
                raw_duration_s=float(t[-1] - t[0]), raw_points=int(n), sigma_deg=sigma_deg,
                eased_s=eased, stretch=stretch)
    return t_new, q_new, info


def ease(q, tw, dt):
    """Two moving averages of tw/2 [s] each over a path sampled every dt, both ends held (padded): the start
    and end stay exactly where they were, at rest; speed and acceleration never exceed the input's; the
    acceleration ramps instead of jumping. Longer by about tw."""
    q = np.asarray(q, float)
    k = max(int(round(0.5 * tw / dt)), 1)
    if k < 2:
        return q.copy()
    out = q
    w = np.ones(k) / k
    for _ in range(2):
        pad = np.vstack([np.repeat(out[:1], k, axis=0), out, np.repeat(out[-1:], k, axis=0)])
        out = np.column_stack([np.convolve(pad[:, j], w, mode="valid") for j in range(q.shape[1])])
    out[0], out[-1] = q[0], q[-1]
    return out


# ---- slow ends: leaving / entering a rack (2026-12-18) -------------------------------------
# The smoothed time law above only knows joint speed / accel caps, so the first centimetres of a
# drive that starts inside a rack (pull-out after the grip) ran at up to ~57 mm/s and the Gaussian
# smoothing already turned sideways before the part was out (pick_30 → place_2: 5 mm off at 27 mm).
# Near the ends the recorded path is replayed AS DRIVEN (no smoothing) under a TCP speed cap.

def retime_cartesian(q, fk, v_max=0.015, a_max=0.05, dt=0.01, rot_m_per_rad=0.2, smooth_deg=1.0):
    """The recorded joint path q (pauses dropped) on a trapezoidal profile along its length:
    TCP speed <= v_max [m/s] AND every joint <= v_max / rot_m_per_rad [rad/s] (0.075 rad/s = 4.3 deg/s:
    a wrist turn while the TCP hardly moves is paced too — 2026-12-18 it ran at 22 deg/s and the wrist
    shook), accel <= a_max. The 20 Hz samples are resampled and lightly low-passed (smooth_deg of joint
    chord, ends pinned) so the hand's sample-to-sample corners do not jerk the wrist. → (t, q_t)."""
    q = np.asarray(q, float)
    keep = [0]
    for i in range(1, len(q)):
        if np.abs(q[i] - q[keep[-1]]).max() > 1e-4:
            keep.append(i)
    qk = q[keep]
    if len(qk) < 2:
        return np.array([0.0, dt]), np.vstack([q[0], q[-1]])
    step = math.radians(0.1)
    qu, _ = _resample_uniform(qk, step)
    if len(qu) >= 5 and smooth_deg > 0:
        qu = _gauss_smooth(qu, math.radians(smooth_deg) / step)
        qu[0], qu[-1] = qk[0], qk[-1]
    qk = qu
    p = np.array([fk(x)[1] for x in qk])
    ds = np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), rot_m_per_rad * np.abs(np.diff(qk, axis=0)).max(axis=1))
    ds = np.maximum(ds, 1e-9)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    t, s_t = _trapezoid(float(s[-1]), v_max, a_max, dt)
    q_t = np.column_stack([np.interp(s_t, s, qk[:, j]) for j in range(qk.shape[1])])
    q_t[0], q_t[-1] = q[0], q[-1]
    return t, q_t


def split_slow_ends(q, fk, zone_m, slow_start=True, slow_end=True):
    """Indices (a, b) of a recorded segment: q[:a+1] lies within zone_m (straight-line TCP distance)
    of its start and q[b:] within zone_m of its end — the parts to replay slowly. a >= b means
    the whole segment is slow. zone_m <= 0 → (0, len-1) (nothing slow)."""
    q = np.asarray(q, float)
    n = len(q)
    a, b = 0, n - 1
    if zone_m <= 0 or n < 2:
        return a, b
    p = np.array([fk(x)[1] for x in q])
    if slow_start:
        far = np.nonzero(np.linalg.norm(p - p[0], axis=1) >= zone_m)[0]
        a = int(far[0]) if len(far) else n - 1
    if slow_end:
        far = np.nonzero(np.linalg.norm(p - p[-1], axis=1) >= zone_m)[0]
        b = int(far[-1]) if len(far) else 0
    return a, b


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _hold_fade(dist, zone_m, span_m):
    """Weight of an end fit vs the TCP distance from that end: 1 (the whole shift) inside zone_m — the rack
    zone moves rigidly, so a vertical pull-out stays vertical — then fading to 0 over the next zone_m in free
    space (2026-12-18: fading inside the zone turned a 13 mm drift into a slanted descent that hit the 24-well
    rack). Short stretches (span < 4 zone_m) shrink both parts so the two ends never overlap."""
    hold = min(zone_m, max(span_m, 1e-6) / 4.0)
    return 1.0 - _smoothstep((np.asarray(dist, float) - hold) / hold)


def vertical_tail(q, fk, up, lat_m=0.006, min_m=0.015, drop_m=0.003):
    """The drive's last part that went straight down onto the station: walking back from the end while the
    TCP stays within lat_m of the vertical line through the end and keeps rising (drop_m slack).
    → (k, h): the replay ends at sample k, h [m] above the end, and the rest is a straight vertical line
    (2026-12-18: the replayed entry into the 24-well rack came down slanted and hit it). None if < min_m."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    p = np.array([fk(x)[1] for x in q])
    d = p - p[-1]
    h = d @ up
    lat = np.linalg.norm(d - h[:, None] * up[None, :], axis=1)
    k, top = len(q) - 1, 0.0
    for i in range(len(q) - 2, -1, -1):
        if lat[i] > lat_m or h[i] < top - drop_m:
            break
        if h[i] > top:
            top, k = float(h[i]), i
    return (k, top) if top >= min_m else None


def fit_ends(q, fk, zone_m, q_start=None, q_goal=None, max_deg=5.0, log=print, tag="[path]"):
    """Encoder drift (2026-12-18): a drive recorded days ago ends where the station WAS in joint space;
    after H re-taught the station (and the arm now stands where it really is) the drive's ends are a few
    degrees off — the replay went to the old pose (almost on the floor) and the tag alignment climbed back.
    Shift the first zone_m of the path by (q_start - q[0]) fading out, and the last zone_m by (q_goal - q[-1])
    fading in (smoothstep over the TCP distance from that end), so the drive leaves from where the arm is and
    ends exactly on the station; the shape near the rack is kept (a joint offset is what drift is).
    A shift above max_deg (any joint) is not applied (wrong station / not drift) — logged. → q'."""
    q = np.asarray(q, float).copy()
    if zone_m <= 0 or len(q) < 2 or (q_start is None and q_goal is None):
        return q
    p = np.array([fk(x)[1] for x in q])
    ws = _hold_fade(np.linalg.norm(p - p[0], axis=1), zone_m, float(np.linalg.norm(p[-1] - p[0])))
    we = _hold_fade(np.linalg.norm(p - p[-1], axis=1), zone_m, float(np.linalg.norm(p[-1] - p[0])))
    if ws[-1] > 0 or we[0] > 0:                      # the whole stretch is inside both zones: blend along it
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        f = L / max(L[-1], 1e-9)
        ws, we = 1.0 - f, f
    out = q.copy()
    for name, qq, q_ref, w in (("start", q_start, q[0], ws), ("end", q_goal, q[-1], we)):
        if qq is None:
            continue
        d = np.asarray(qq, float) - q_ref
        dmax = float(np.degrees(np.abs(d).max()))
        if dmax < 0.05:
            continue
        if dmax > max_deg:
            log(f"{tag}   drive {name} is {dmax:.1f} deg (joint) from the {'arm' if name == 'start' else 'station'} — "
                f"NOT fitted (> {max_deg:.0f} deg: wrong station / not encoder drift?)")
            continue
        out += w[:, None] * d[None, :]
        dp = (fk(qq)[1] - p[0 if name == "start" else -1]) * 1e3
        log(f"{tag}   drive {name} fitted to the {'arm' if name == 'start' else 're-taught station'}: "
            f"{dmax:.2f} deg max joint, {np.linalg.norm(dp):.1f} mm, whole shift in the first {zone_m*1e3:.0f} mm "
            f"(rack), faded over the next {zone_m*1e3:.0f} mm")
    return out


def _exp_rot(rv):
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(rv, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _log_rot(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(th))
    return w * th


def other_elbow(streamer, q0, max_deg=5.0, near_m=0.03, near_deg=10.0):
    """True when the arm holds the tool where the recording starts (within near_m / near_deg) but with
    another elbow (joints > max_deg apart, 7-DoF). An arm that is simply elsewhere is not this case
    (the joint replay moves it to the start first, as before)."""
    if math.degrees(float(np.abs(np.asarray(streamer.q_cmd, float) - np.asarray(q0, float)).max())) <= max_deg:
        return False
    R0, p0 = streamer.fk(np.asarray(q0, float))
    return (float(np.linalg.norm(np.asarray(streamer.p) - p0)) < near_m
            and math.degrees(float(np.linalg.norm(_log_rot(np.asarray(streamer.R) @ R0.T)))) < near_deg)


def pose_warp(fk, q, streamer, zone_m, fit_start, q_goal, max_mm=30.0, max_deg=10.0, log=print, tag="[path]"):
    """Tool-path version of fit_ends: shift the recorded TCP poses near the start onto the arm's TCP and
    near the end onto the station's pose (fk(q_goal)), faded over zone_m. → warp(p, R) or None."""
    R0, P0 = fk(q[0])
    R1, P1 = fk(q[-1])
    span = float(np.linalg.norm(P1 - P0))
    zone = min(zone_m, max(span / 4.0, 1e-3))
    fits = []
    for name, use, Rr, Pr, Rt, Pt in (("start", fit_start, R0, P0, streamer.R, streamer.p),
                                      ("end", q_goal is not None, R1, P1, *(fk(q_goal) if q_goal is not None else (None, None)))):
        if not use:
            continue
        dp, rv = np.asarray(Pt) - Pr, _log_rot(np.asarray(Rt) @ Rr.T)
        mm, deg = float(np.linalg.norm(dp)) * 1e3, math.degrees(float(np.linalg.norm(rv)))
        if mm > max_mm or deg > max_deg:
            log(f"{tag}   tool path {name} is {mm:.0f} mm / {deg:.1f} deg from the {'arm' if name == 'start' else 'station'} "
                f"— NOT fitted (> {max_mm:.0f} mm / {max_deg:.0f} deg)")
            if name == "start":
                return False
            continue
        if mm > 0.05 or deg > 0.05:
            log(f"{tag}   tool path {name} fitted to the {'arm' if name == 'start' else 're-taught station'}: "
                f"{mm:.1f} mm / {deg:.2f} deg, whole shift in the first {zone*1e3:.0f} mm, faded over the next {zone*1e3:.0f} mm")
            fits.append((Pr, dp, rv))
    if not fits:
        return None

    def warp(p, R):
        ws = [float(_hold_fade(np.linalg.norm(p - Pr), zone, span)) for Pr, _, _ in fits]   # on the recorded pose
        for w, (_, dp, rv) in zip(ws, fits):
            if w > 0:
                p, R = p + w * dp, _exp_rot(w * rv) @ R
        return p, R
    return warp


def follow_raw(streamer, t, q, rot_corr=None, log=print, tag="[path]", max_deg=5.0):
    """A stretch replayed at the recorded pace (the rail is moving the arm meanwhile): joints as taught,
    or the tool path with the arm's own elbow when that differs from the recording. → ok."""
    if other_elbow(streamer, q[0], max_deg):
        return streamer.follow_pose_path(q, t, rot_corr=rot_corr, log=log)
    return streamer.follow_joint_path(q, t, speedup=1.0, qdot_max=1.0, log=log, rot_corr=rot_corr)[0]


def follow_with_slow_ends(streamer, t, q, smooth_kw, zone_m=0.05, v_slow=0.015, a_slow=None,
                          slow_start=True, slow_end=True, rot_corr=None, log=print, tag="[path]",
                          q_start=None, q_goal=None, fit_max_deg=5.0, swing_max_deg=60.0, fill=False):
    """Replay one arm-only stretch of a recorded drive: the first / last zone_m (TCP distance from the
    stretch's start / end) as driven at <= v_slow, the middle smoothed (smooth_path(**smooth_kw)).
    q_start / q_goal (given only for the drive's first / last stretch, None = no fitting): fit those ends
    onto the arm / the (re-taught) station — encoder drift. zone_m <= 0 = smoothed throughout.
    fill: the smoothed middle takes at least as long as it did when taught (the arm's part of a rail move:
    it ends when the rail arrives instead of rushing and stopping to wait).
    Elbow (7-DoF, 2026-12-18): when the arm holds the tool with another elbow than the recording (a station
    re-taught after the puck's null-space drift moved the elbow; pick_31: 35 deg, not reachable by turning
    the elbow alone), the joints are NOT replayed (that swung the arm through the rack) — the recorded TOOL
    path is followed with the arm's own elbow instead (streamer.follow_pose_path), same timing. → ok."""
    t = np.asarray(t, float)
    q = np.asarray(q, float)
    fk = streamer.fk
    qdot = float(smooth_kw.get("qdot_max", 1.0))
    a, b = split_slow_ends(q, fk, zone_m, slow_start, slow_end)
    tool_mode = hasattr(streamer, "follow_pose_path") and other_elbow(streamer, q[0], fit_max_deg)
    warp = None
    if tool_mode:
        d0 = math.degrees(float(np.abs(streamer.q_cmd - q[0]).max()))
        log(f"{tag}   the arm's elbow is {d0:.0f} deg (joint) off the recording — following your recorded TOOL path "
            "with the elbow as it is (no joint swing)")
        warp = pose_warp(fk, q, streamer, zone_m if zone_m > 0 else 0.05, slow_start and q_start is not None,
                         q_goal if slow_end else None, log=log, tag=tag)
        if warp is False:
            log(f"{tag}   NOT replaying: the tool is not where the drive starts — go to the station first (digit key / b)")
            return False
    else:
        far = math.degrees(float(np.abs(np.asarray(streamer.q_cmd, float) - q[0]).max()))
        if slow_start and far > swing_max_deg:
            log(f"{tag}   NOT replaying: the arm is {far:.0f} deg (joint) from where this drive starts — a joint move "
                "there would swing the arm; drive it near the station first (puck / b / digit key)")
            return False
        if slow_end and q_goal is not None and zone_m > 0 and hasattr(streamer, "ik_near"):
            # the station's pose solved from the drive's own end: only the drift is left, whatever elbow H used
            R_g, p_g = fk(q_goal)
            q_g = streamer.ik_near(q[-1], p_g, R_g)
            if q_g is not None:
                q_goal = q_g
        q = fit_ends(q, fk, zone_m, q_start if slow_start else None, q_goal if slow_end else None,
                     max_deg=fit_max_deg, log=log, tag=tag)

    def run(q_p, t_p, qdot_cap, in_rack=False):
        if rot_corr is not None and hasattr(rot_corr, "hold"):
            rot_corr.hold = in_rack                # IMU: keep the correction, no trimming next to the rack
        try:
            return _run(q_p, t_p, qdot_cap, in_rack)
        finally:
            if rot_corr is not None and hasattr(rot_corr, "hold"):
                rot_corr.hold = False

    def _run(q_p, t_p, qdot_cap, in_rack):
        if tool_mode:
            # inside the rack zone the elbow stays as it is (no sweep next to the rack); outside it is pulled
            # back toward the recorded posture
            return streamer.follow_pose_path(q_p, t_p, warp=warp, rot_corr=rot_corr, log=log,
                                             ns_rate=None if in_rack else 0.3)
        return streamer.follow_joint_path(q_p, t_p, speedup=1.0, qdot_max=qdot_cap, log=log, rot_corr=rot_corr)[0]

    if zone_m > 0 and a >= b:
        parts = [("slow", 0, len(q) - 1)]
    else:
        parts = ([("slow", 0, a)] if a > 0 else []) + [("smooth", a, b)] + ([("slow", b, len(q) - 1)] if b < len(q) - 1 else [])
    # a_slow None: 0.05 m/s^2 at 15 mm/s, scaled with (v_slow / 15 mm/s)^2 — same profile, faster (2026-12-22)
    a_s = a_slow if a_slow is not None else 0.05 * max(1.0, (v_slow / 0.015) ** 2)
    for kind, i, j in parts:
        if j <= i:
            continue
        if kind == "slow":
            t_s, q_s = retime_cartesian(q[i:j + 1], fk, v_max=v_slow, a_max=a_s, dt=streamer.dt)
            log(f"{tag}   {'leaving' if (i == 0 and slow_start) else 'entering'} slowly: {zone_m*1e3:.0f} mm as driven, "
                f"<= {v_slow*1e3:.0f} mm/s ({t_s[-1]:.1f} s)")
            ok = run(q_s, t_s, 1.0, in_rack=True)
        else:
            kw = dict(smooth_kw)
            if fill:
                kw["min_duration"] = float(t[j] - t[i])
            t_r, q_r, info = smooth_path(t[i:j + 1], q[i:j + 1], fk, dt=streamer.dt, **kw)
            log(f"{tag}   smoothed: {info['waypoints']} waypoints, {info['duration_s']:.1f} s "
                f"(recorded {info['raw_duration_s']:.1f} s), max {info['max_dev_mm']:.0f} mm off your path"
                + (f", eased {info['eased_s']:.2f} s" if info.get("eased_s") else "")
                + (f", paced to the rail x{info['stretch']:.1f}" if info.get("stretch", 1.0) > 1.0 else ""))
            ok = run(q_r, t_r, qdot * 1.05)
        if not ok:
            return False
    return True
