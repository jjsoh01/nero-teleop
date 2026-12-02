#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-program calibration wizards — nothing to edit in the code afterwards.

All of them move the arm a little by themselves through the NeroStreamer
(clear the workspace), read the sensor, and return what goes into
nero_setup.json:

    mouse_map_wizard    the arm moves 1.5 cm along each TCP axis; you push the
                        puck the way the tool went → M_tool_from_mouse
    camera_fit_wizard   with a tag in view: ±2 cm translations give the camera
                        rotation (Kabsch), ±6° rotations give its position
                        (linear least squares) → T_tool_cam
    imu_mount_fit       ±4° tilts about two tool axes → R_tool_imu
    imu_level_reference the tool (or a gripped plate) is physically level NOW
                        → u_ref_imu

Hand-eye maths (camera_fit_wizard). TCP translation d·e_i in the tool frame
moves the tag in the camera frame by −R_cam_tool·d·e_i, so three such moves
pin R_cam_tool. A rotation ΔR of the tool about the TCP changes the observed
tag position from p to
    p' = Rᵀ ΔRᵀ R p + Rᵀ (ΔRᵀ − I) t          (R = R_tool_cam, t = t_tool_cam)
which is linear in t → stack two or three rotations and solve.
"""
from __future__ import annotations

import math
import time

import numpy as np

from nero_stream import exp_rot, log_rot, make_T
from wt901c import fit_rotation


def _axis_vec(i):
    e = np.zeros(3)
    e[i] = 1.0
    return e


# ----------------------------------------------------------------------------
def mouse_map_wizard(streamer, mouse, log=print, dist=0.015, timeout=8.0, read_fn=None, notify=None):
    """Returns (M_tool_from_mouse 3x3, ok, message). notify(i) is called before
    the puck is read for TCP axis i (tests)."""
    read = read_fn or (lambda: mouse.read()[0])
    names = ["fwd", "left", "up"]
    cols = {}                                    # puck axis j -> (tool axis i, sign)
    for i in range(3):
        e = _axis_vec(i)
        log(f"[mouse-map] moving the tool +{dist*1e3:.0f} mm along TCP axis {i} and back …")
        if not streamer.move_tool(dp_tool=e * dist, v=0.03):
            return None, False, f"move rejected: {streamer.last_reject}"
        streamer.hold(0.4)
        streamer.move_tool(dp_tool=-e * dist, v=0.03)
        log("[mouse-map] now push the puck the way the tool just went (hold ~0.5 s)")
        if notify:
            notify(i)
        # wait for release, then for a sustained dominant axis
        t_end = time.monotonic() + timeout
        held_since, pick = None, None
        while time.monotonic() < t_end:
            axes = read()
            streamer.send()
            if axes is None:
                time.sleep(0.01)
                continue
            tr = np.asarray(axes[:3], float)
            j = int(np.argmax(np.abs(tr)))
            if abs(tr[j]) > 0.5 and np.abs(np.delete(tr, j)).max() < 0.5 * abs(tr[j]):
                if held_since is None or pick != (j, np.sign(tr[j])):
                    held_since, pick = time.monotonic(), (j, float(np.sign(tr[j])))
                elif time.monotonic() - held_since > 0.4:
                    break
            else:
                held_since, pick = None, None
            time.sleep(0.01)
        else:
            return None, False, f"no puck input for TCP axis {i}"
        j, sgn = pick
        if j in cols:
            return None, False, f"puck axis '{names[j]}' used twice — redo"
        cols[j] = (i, sgn)
        log(f"[mouse-map] TCP axis {i}  ←  puck {names[j]} {'+' if sgn > 0 else '-'}")
        # wait for release
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            axes = read()
            streamer.send()
            if axes is None or np.abs(axes[:3]).max() < 0.1:
                break
            time.sleep(0.01)
    M = np.zeros((3, 3))
    for j, (i, sgn) in cols.items():
        M[i, j] = sgn
    if np.linalg.det(M) < 0:
        return M, False, ("mapping is left-handed (det = -1): one direction was pushed the wrong "
                          "way — redo the wizard")
    return M, True, "ok"


# ----------------------------------------------------------------------------
def _nearest_tag(dets):
    if not dets:
        return None
    return min(dets, key=lambda k: np.linalg.norm(dets[k].T_cam_tag[:3, 3]))


def _avg_tag(detect, tag_id, n=4, wait=0.03):
    ps, R = [], None
    for _ in range(n):
        d = detect()
        if tag_id in d:
            T = np.asarray(d[tag_id].T_cam_tag, float)
            ps.append(T[:3, 3])
            R = T[:3, :3] if R is None else R
        time.sleep(wait)
    if not ps:
        return None
    return make_T(R, np.mean(ps, axis=0))


def camera_fit_wizard(streamer, detect, log=print, dist=0.02, angle_deg=6.0, tag_id=None):
    """Returns (T_tool_cam 4x4, ok, info dict)."""
    dets = detect()
    if tag_id is None:
        tag_id = _nearest_tag(dets)
    if tag_id is None or tag_id not in dets:
        return None, False, dict(msg="no tag in view")
    T0 = _avg_tag(detect, tag_id)
    p0 = T0[:3, 3]
    log(f"[cam-fit] using tag {tag_id} at {np.round(p0*1e3, 1)} mm")

    # 1) rotation from three translations
    src, dst = [], []
    for i in range(3):
        e = _axis_vec(i)
        if not streamer.move_tool(dp_tool=e * dist, v=0.03):
            return None, False, dict(msg=f"move rejected: {streamer.last_reject}")
        streamer.hold(0.45)
        Ti = _avg_tag(detect, tag_id)
        streamer.move_tool(dp_tool=-e * dist, v=0.03)
        streamer.hold(0.3)
        if Ti is None:
            return None, False, dict(msg=f"tag lost during translation along axis {i}")
        dp_cam = Ti[:3, 3] - p0
        src.append(e)
        dst.append(-dp_cam / np.linalg.norm(dp_cam))
        log(f"[cam-fit] TCP axis {i}: tag moved {np.round(dp_cam*1e3, 1)} mm "
            f"(|Δ| {np.linalg.norm(dp_cam)*1e3:.1f} of {dist*1e3:.0f})")
    R_cam_tool = fit_rotation(src, dst)
    R = R_cam_tool.T                                  # R_tool_cam
    res_rot = [math.degrees(math.acos(min(1.0, float(d @ (R_cam_tool @ s))))) for s, d in zip(src, dst)]

    # 2) position from rotations about the TCP
    A, b = [], []
    th = math.radians(angle_deg)
    for i in range(3):
        a = _axis_vec(i)
        if not streamer.move_tool(drot_tool=a * th, w=0.2):
            return None, False, dict(msg=f"rotation rejected: {streamer.last_reject}")
        streamer.hold(0.45)
        Tr = _avg_tag(detect, tag_id)
        streamer.move_tool(drot_tool=-a * th, w=0.2)
        streamer.hold(0.3)
        if Tr is None:
            log(f"[cam-fit] tag lost during rotation about axis {i} — skipping it")
            continue
        dR = exp_rot(a * th)
        A.append(R.T @ (dR.T - np.eye(3)))
        b.append(Tr[:3, 3] - R.T @ dR.T @ R @ p0)
    if len(A) < 2:
        return None, False, dict(msg="not enough rotations with the tag in view")
    A, b = np.vstack(A), np.concatenate(b)
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    res_t = float(np.sqrt(np.mean((A @ t - b) ** 2))) * 1e3
    T = make_T(R, t)
    info = dict(tag_id=int(tag_id), rot_residual_deg=float(np.max(res_rot)), pos_residual_mm=res_t,
                t_mm=np.round(t * 1e3, 1).tolist())
    log(f"[cam-fit] R residual {info['rot_residual_deg']:.2f} deg, t = {info['t_mm']} mm "
        f"(fit residual {res_t:.2f} mm)")
    return T, info["rot_residual_deg"] < 5.0 and res_t < 5.0, info


# ----------------------------------------------------------------------------
def _imu_average_up(streamer, imu, seconds=0.6):
    us = []
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        s = imu.latest()
        if np.linalg.norm(s.accel) > 0.5:
            us.append(s.accel / np.linalg.norm(s.accel))
        streamer.send()
        time.sleep(streamer.dt)
    u = np.mean(us, axis=0)
    return u / np.linalg.norm(u)


_last_pairs = []            # (R_base_tool_fk, up_imu) of the last mount fit (teleop refits after an up change)
BASE_AXES = {"+x": (1.0, 0, 0), "-x": (-1.0, 0, 0), "+y": (0, 1.0, 0),
             "-y": (0, -1.0, 0), "+z": (0, 0, 1.0), "-z": (0, 0, -1.0)}


def _collect_tilt_pairs(streamer, imu, level, log, angle_deg):
    """Tilt the tool ±angle about the two tool axes ⟂ level.a_up_tool and
    record (R_base_tool_fk, up_imu) at every pose (plus the start pose)."""
    a = level.a_up_tool / np.linalg.norm(level.a_up_tool)
    h1 = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(h1) < 0.1:
        h1 = np.cross(a, [0, 1.0, 0])
    h1 /= np.linalg.norm(h1)
    h2 = np.cross(a, h1)
    saved_filter, streamer.R_filter = streamer.R_filter, None
    R0, p0 = streamer.R.copy(), streamer.p.copy()
    streamer.hold(0.4)
    pairs = [(streamer.fk(streamer.q_meas)[0], _imu_average_up(streamer, imu))]
    for axis in (h1, -h1, h2, -h2):
        if not streamer.move_tool(drot_tool=axis * math.radians(angle_deg), w=0.15):
            log(f"[imu-fit] aborted: {streamer.last_reject}")
            break
        streamer.hold(0.6)
        pairs.append((streamer.fk(streamer.q_meas)[0], _imu_average_up(streamer, imu)))
        streamer.move_line(p0, R0, w=0.15)
        streamer.hold(0.3)
    streamer.R_filter = saved_filter
    return pairs


def _fit_rms(pairs, up_world):
    """Kabsch fit of R_tool_imu for a given world-up; returns (R, rms_deg)."""
    import wt901c  # noqa: WPS433
    u = np.asarray(up_world, float) / np.linalg.norm(up_world)
    up_tool = [R.T @ u for R, _ in pairs]
    up_imu = [v for _, v in pairs]
    R = wt901c.fit_rotation(up_imu, up_tool)
    res = [math.degrees(math.acos(max(-1.0, min(1.0, float(a @ (R @ b)))))) for a, b in zip(up_tool, up_imu)]
    return R, float(np.sqrt(np.mean(np.square(res))))


def estimate_up(pairs, up_current=None):
    """Which base axis is 'up'? Try the six base axes as world-up and keep the
    one whose mount fit is most consistent. Also refines a free direction with
    least squares (reported only). Returns dict(best, rms, table, refined,
    refined_rms, clear)."""
    table = {k: _fit_rms(pairs, v)[1] for k, v in BASE_AXES.items()}
    best = min(table, key=table.get)
    ranked = sorted(table.values())
    clear = ranked[0] < 1.5 and (len(ranked) < 2 or ranked[1] > 2.0 * ranked[0] + 0.3)
    refined, refined_rms = np.asarray(BASE_AXES[best], float), table[best]
    try:
        from scipy.optimize import minimize  # noqa: WPS433
        b = refined
        e1 = np.cross(b, [0, 0, 1.0]) if abs(b[2]) < 0.9 else np.cross(b, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(b, e1)
        f = lambda x: _fit_rms(pairs, b + x[0] * e1 + x[1] * e2)[1]  # noqa: E731
        r = minimize(f, [0.0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4))
        v = b + r.x[0] * e1 + r.x[1] * e2
        refined, refined_rms = v / np.linalg.norm(v), float(r.fun)
    except Exception:  # noqa: BLE001
        pass
    return dict(best=best, up=np.asarray(BASE_AXES[best], float), rms=table[best], table=table,
                refined=refined, refined_rms=refined_rms, clear=clear,
                refined_off_deg=math.degrees(math.acos(max(-1.0, min(1.0, float(refined @ BASE_AXES[best]))))))


def imu_mount_fit(streamer, imu, level, log=print, angle_deg=4.0, estimate_world_up=False):
    """±angle tilts about the two tool axes ⟂ the up axis → level.R_tool_imu.
    Returns rms deg; with estimate_world_up=True returns (rms, info) where
    info = estimate_up(...) and info["up_changed"] tells whether the best base
    axis differs from streamer.up (the caller decides what to do with it)."""
    pairs = _collect_tilt_pairs(streamer, imu, level, log, angle_deg)
    _last_pairs[:] = pairs
    if len(pairs) < 3:
        log("[imu-fit] not enough poses — mount NOT fitted")
        return (float("nan"), None) if estimate_world_up else float("nan")
    info = None
    up = np.asarray(streamer.up, float)
    if estimate_world_up:
        info = estimate_up(pairs, up)
        cur = min(BASE_AXES, key=lambda k: np.linalg.norm(np.asarray(BASE_AXES[k]) - up / np.linalg.norm(up)))
        info["current"] = cur
        info["up_changed"] = bool(info["clear"] and info["best"] != cur)
        row = "  ".join(f"{k} {v:.2f}°" for k, v in sorted(info["table"].items(), key=lambda kv: kv[1]))
        log(f"[imu-fit] world-up candidates (fit rms): {row}")
        log(f"[imu-fit] best {info['best']} (current {cur}){' — CLEAR' if info['clear'] else ' — ambiguous'}; "
            f"free-direction refinement {info['refined_off_deg']:.1f}° off {info['best']} "
            f"(rms {info['refined_rms']:.2f}°)")
    rms = level.fit_mount([(R, u, up) for R, u in pairs])
    log(f"[imu-fit] R_tool_imu from {len(pairs)} poses, rms {rms:.2f} deg (world up {np.round(up, 2)})")
    return (rms, info) if estimate_world_up else rms


def imu_level_reference(streamer, imu, level, log=print, seconds=1.0):
    """Average the IMU for `seconds` while the tool rests level → level.u_ref_imu."""
    samples = []
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        samples.append(imu.latest())
        streamer.send()
        time.sleep(streamer.dt)
    u, spread = level.set_level_reference(samples)
    log(f"[imu-level] reference set (spread {spread:.3f} deg)")
    return spread
