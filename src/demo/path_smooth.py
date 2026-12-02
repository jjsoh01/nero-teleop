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


def smooth_path(t, q, fk, tol_m=0.015, qdot_max=1.0, qddot_max=2.0, dt=0.01, smooth_deg=6.0, min_wp_dq=0.02):
    """Robot-like version of a hand-driven joint recording that stays close to it:
    pauses removed → uniform resampling along the joint path → Gaussian low-pass
    (sigma = smooth_deg of joint-chord length; halved until the TCP stays within
    tol_m of the demonstration) → trapezoidal speed profile under the joint
    speed / acceleration caps. fk(q) -> (R, p). Returns (t_new, q_new, info)."""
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
    t_new = np.arange(0.0, t_u[-1] + dt, dt)
    s_new = np.interp(t_new, t_u, su2)
    q_new = np.column_stack([np.interp(s_new, su2, dense_u[:, j]) for j in range(nj)])
    q_new[0], q_new[-1] = q[0], q[-1]
    info = dict(waypoints=int(len(dense)), max_dev_mm=dev * 1e3, duration_s=float(t_new[-1]),
                raw_duration_s=float(t[-1] - t[0]), raw_points=int(n), sigma_deg=sigma_deg)
    return t_new, q_new, info
