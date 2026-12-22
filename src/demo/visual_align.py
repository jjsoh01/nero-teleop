#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Teach-by-showing visual alignment with the tool camera.

At teach time the station stores T_cam_tag_taught: how the AprilTag looked
from the tool camera when the TCP was where we wanted it. At run time we move
the TCP until the tag looks the same again. The goal lives in the CAMERA
frame, so:
  * backlash / sag of the joints do not matter (we servo on what the camera
    sees, not on FK),
  * the camera-to-tool extrinsic T_tool_cam only converts the camera-frame
    error into a tool motion direction — an error there slows convergence,
    it does not bias the final pose.

Per iteration:
    T_cam_cam'  = T_cam_tag_now @ inv(T_cam_tag_taught)   # camera motion wanted
    T_tool_tool'= T_tool_cam @ T_cam_cam' @ inv(T_tool_cam)
    move the TCP by `gain` × that (tool frame), settle, look again,
until the remaining translation < tol_mm and rotation < tol_deg.
With yaw_only=True (roll/pitch locked and leveled by the IMU) only the
rotation about world-up is taken from the tag.

FULL_6DOF (default True, 2026-12-18): LOCK stations are aligned in all 6 axes too —
roll/pitch included — because the arm's joint encoders drift over days and a yaw-only
alignment left 1-2.5 deg of tilt at the grasp. Rollback: --align-yaw-only (teleop and
run_demo) sets FULL_6DOF = False = the old yaw-only behaviour.

SMOOTH (default True, 2026-12-18): each correction step is acceleration-capped (ALIGN_A_LIN /
ALIGN_A_ANG) — before, the step's duration shrank with its size, so the last 0.5-1 mm steps
were 0.02-0.05 s jolts (2.6-5 m/s^2); d's guided 5 mm steps (its short last step too) and the blind
d / u move (apply_relative) get the same cap — and the next alignment look waits until the measured joints have
stopped moving (streamer.settle) instead of a fixed 0.35 s. Rollback: --align-jerky.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_SRC, "teleop") not in sys.path:
    sys.path.insert(0, os.path.join(_SRC, "teleop"))
from nero_stream import inv_T, log_rot, exp_rot, make_T  # noqa: E402


def tcp_correction(T_cam_tag_now, T_cam_tag_taught, T_tool_cam):
    """Relative TCP motion (4x4, current tool frame) that makes the camera see
    the tag as it was taught."""
    T_cam_cam2 = np.asarray(T_cam_tag_now, float) @ inv_T(np.asarray(T_cam_tag_taught, float))
    T_tool_cam = np.asarray(T_tool_cam, float)
    return T_tool_cam @ T_cam_cam2 @ inv_T(T_tool_cam)


def split(T):
    """4x4 -> (translation, rotation vector)."""
    return T[:3, 3].copy(), log_rot(T[:3, :3])


@dataclass
class AlignResult:
    ok: bool
    iters: int
    final_mm: float
    final_deg: float
    history: list = field(default_factory=list)
    reason: str = ""


MIN_TAG_PX = 60            # below this the PnP orientation gets noisy (small tag / far away)


def average_detection(detect, tag_id, n=6, wait=0.0):
    """Average n detections of one tag: translation mean and a proper rotation
    mean (chordal, via SVD) — with small tags (40-60 px) the per-frame rotation
    noise is several degrees, so averaging matters. Returns T_cam_tag or None."""
    Ts = []
    for _ in range(n):
        d = detect()
        if getattr(d, "unavailable", False):
            return None                                   # no camera data at all: do not average stale views
        if tag_id in d:
            Ts.append(np.asarray(d[tag_id].T_cam_tag, float))
        if wait:
            time.sleep(wait)
    if not Ts:
        return None
    T = Ts[0].copy()
    T[:3, 3] = np.mean([t[:3, 3] for t in Ts], axis=0)
    if len(Ts) > 1:
        M = np.mean([t[:3, :3] for t in Ts], axis=0)
        u, _, vt = np.linalg.svd(M)
        R = u @ vt
        if np.linalg.det(R) < 0:
            u[:, -1] *= -1
            R = u @ vt
        T[:3, :3] = R
    return T


def visible_anchor(station, tags):
    """The station anchor to align with given the tags in view: the primary if
    visible, else the first other taught tag that is. None if none is seen."""
    anchors = station.all_anchors if hasattr(station, "all_anchors") else ([station.anchor] if station.anchor else [])
    for a in anchors:
        if a.tag_id in tags:
            return a
    return None


def station_correction(station, tags, T_tool_cam):
    """(anchor, dp, rv) toward the station using whichever taught tag is in view, or None."""
    a = visible_anchor(station, tags)
    if a is None:
        return None
    dp, rv = split(tcp_correction(tags[a.tag_id].T_cam_tag, np.asarray(a.T_cam_tag, float), T_tool_cam))
    return a, dp, rv


def pre_pose(station, back_m=0.05, up_m=0.05, fwd_tool=(1.0, 0, 0), up_tool=(0, 0, 1.0), up_world=None):
    """Pose `back_m` behind and `up_m` above the station, same orientation (so
    the camera still looks at the tag area even if the tag moved a few cm).
    'up' is WORLD up (up_world) when given — the tool may be tilted; 'back' is
    the horizontal part of the tool's forward axis (fwd_tool = puck forward).
    Without up_world both are taken along the tool axes (fwd_tool / up_tool)."""
    f = np.asarray(fwd_tool, float) / np.linalg.norm(fwd_tool)
    R = station.R_np
    if up_world is None:
        u = np.asarray(up_tool, float) / np.linalg.norm(up_tool)
        return station.p_np + R @ (-back_m * f + up_m * u), R.copy()
    u = np.asarray(up_world, float) / np.linalg.norm(up_world)
    f_w = R @ f
    f_w = f_w - u * float(f_w @ u)                       # horizontal component of the tool forward axis
    n = np.linalg.norm(f_w)
    if n < 0.2:                                          # tool points straight up/down: use its 'up' axis' horizontal part
        f_w = R @ (np.asarray(up_tool, float) / np.linalg.norm(up_tool))
        f_w = f_w - u * float(f_w @ u)
        n = np.linalg.norm(f_w)
    f_w = f_w / n if n > 1e-6 else np.zeros(3)
    return station.p_np - back_m * f_w + up_m * u, R.copy()


def _yaw_to_face(R, up, cam_fwd_tool, dir_move):
    """Rotation about `up` that turns the camera's horizontal viewing direction onto dir_move."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    c = R @ np.asarray(cam_fwd_tool, float)
    c = c - u * float(c @ u)
    d = np.asarray(dir_move, float)
    d = d - u * float(d @ u)
    if np.linalg.norm(c) < 0.2 or np.linalg.norm(d) < 1e-6:
        return R.copy()
    c /= np.linalg.norm(c)
    d /= np.linalg.norm(d)
    ang = math.atan2(float(np.cross(c, d) @ u), float(c @ d))
    return exp_rot(u * ang) @ R


def transit_to(streamer, p_goal, R_goal, transit_m=0.10, guard=None, cam_fwd_tool=None, v=0.08, w=0.4,
               log=print, min_dist=0.03, face_motion=False):
    """Over-the-top transit: rise along world up to max(start, goal) + transit_m,
    (turn the camera to face the motion), move horizontally, turn back, descend
    to (p_goal, R_goal). With a DepthGuard the flight height is raised above what
    the camera sees in the corridor and the horizontal leg stops if something
    appears right ahead. Returns (ok, reason)."""
    up = streamer.up
    p0, R0 = streamer.p.copy(), streamer.R.copy()
    p_goal = np.asarray(p_goal, float)
    if np.linalg.norm(p_goal - p0) < min_dist:
        return streamer.move_line(p_goal, R_goal, v=v, w=w), ""
    h0, h1 = float(p0 @ up), float(p_goal @ up)
    h_top = max(h0, h1) + transit_m
    if guard is not None:
        top, n = guard.clearance(p0, p_goal)
        if n < 0:                                   # guard requested but blind: do not fly unguarded
            why = f"blocked by the depth guard: {guard.last_reason} — not starting the transit"
            log(f"[transit] {why}")
            return False, why
        if top is not None:
            need = top + 0.06
            log(f"[transit] depth: {n} pts in the corridor, highest {1e3*(top - min(h0, h1)):.0f} mm above the lower station"
                + (f" → flying at +{1e3*(need - max(h0, h1)):.0f} mm" if need > h_top else ""))
            h_top = max(h_top, need)
        else:
            log("[transit] depth: nothing seen in the corridor (out of range / view) — using the default height")
    p_top0 = p0 + up * (h_top - h0)
    p_top1 = p_goal + up * (h_top - h1)

    def leg(name, p, R, abort=None):
        """A Cartesian leg with one retry (re-sync, half speed) when the IK rejects a waypoint."""
        for attempt in (1, 2):
            if streamer.move_line(p, R, v=v / attempt, w=w / attempt, abort=abort):
                return True, ""
            if guard is not None and getattr(guard, "_last_blocked", False):
                return False, "blocked by the depth guard" + (f": {guard.last_reason}" if getattr(guard, "last_reason", "") else "")
            why = streamer.last_reject
            if attempt == 1:
                log(f"[transit] {name}: {why} — re-syncing and retrying slower")
                streamer.resync()
        return False, f"{name} rejected: {why}"

    ok, why = leg("rise", p_top0, R0)
    if not ok:
        return False, why
    # 2) optionally face the motion direction (yaw only) so the depth camera looks where we go
    #    (off by default: the Nero wrist (joint 6: -42..50 deg) often cannot do that turn)
    R_fly = _yaw_to_face(R0, up, cam_fwd_tool, p_top1 - p_top0) if (face_motion and cam_fwd_tool is not None) else R0
    if face_motion and cam_fwd_tool is not None and not leg("turn", streamer.p.copy(), R_fly)[0]:
        log("[transit] could not turn toward the motion — flying without turning")
        R_fly = streamer.R.copy()
    # 3) horizontal leg with the guard
    abort = guard.abort_fn(p_top1 - p_top0) if guard is not None else None
    ok, why = leg("horizontal", p_top1, R_fly, abort)
    if not ok:
        return False, why
    # 4) turn back to the goal yaw, 5) descend
    ok, why = leg("turn-back", streamer.p.copy(), R_goal)
    if not ok:
        return False, why
    ok, why = leg("descent", p_goal, R_goal)
    return ok, why


def return_and_align(streamer, detect, station, T_tool_cam, back_m=0.05, up_m=0.05,
                     fwd_tool=(1.0, 0, 0), up_tool=(0, 0, 1.0), qdot=0.5, log=print,
                     transit_m=None, guard=None, cam_fwd_tool=None, **align_kw):
    """Go back to a station the safe way: to the PRE-POSE (behind + above the
    taught pose) — by an over-the-top Cartesian transit when transit_m is given
    (falls back to a joint move if a leg is rejected), else by a joint move —
    then camera-align down onto the tag.
    Returns dict(pre_ok, pre_cam_mm, pre_cam_deg, anchor, result, path)."""
    p_pre, R_pre = pre_pose(station, back_m, up_m, fwd_tool, up_tool, up_world=streamer.up)
    out = dict(pre_ok=False, pre_cam_mm=float("nan"), pre_cam_deg=float("nan"), anchor=None, result=None, path="joint")
    if back_m == 0 and up_m == 0:
        q_pre = station.q_np
    else:
        q_pre, pe, ae = streamer.model.ik(station.q_np, p_pre, R_pre, streamer.R_t, streamer.t_t, iters=60)
        if pe > 2e-3 or ae > math.radians(1.0):
            log(f"[return] pre-pose unreachable (IK {pe*1e3:.1f} mm / {math.degrees(ae):.1f} deg) — "
                "falling back to the taught pose")
            q_pre, p_pre, R_pre = station.q_np, station.p_np, station.R_np
    done = False
    if transit_m is not None:
        ok, why = transit_to(streamer, p_pre, R_pre, transit_m, guard, cam_fwd_tool, log=log)
        if ok:
            done, out["path"] = True, "transit"
        elif "blocked" in why:
            log(f"[return] {why} — holding here (clear the obstacle, then press again)")
            out["result"] = AlignResult(False, 0, float("nan"), float("nan"), reason=why)
            out["path"] = "blocked"
            return out
        else:
            # a leg was rejected by the IK (joint limit / singularity): the arm is already up at
            # the flight height, so finish with a joint move to the pre-pose and say so
            log(f"[return] {why} — finishing with a joint move to the pre-pose")
    if not done:
        # no transit: a straight, slow Cartesian line to the pre-pose (no excursions); if the IK
        # rejects it, re-sync and retry slower, then fall back to a joint-space interpolation
        ok = False
        for attempt in (1, 2):
            if streamer.move_line(p_pre, R_pre, v=0.06 / attempt, w=0.3 / attempt):
                ok, out["path"] = True, "line"
                break
            log(f"[return] straight line rejected ({streamer.last_reject}) — " + ("retrying slower" if attempt == 1 else "joint move"))
            streamer.resync()
        if not ok:
            streamer.goto_joints(q_pre, qdot=qdot)
            streamer.R, streamer.p = R_pre.copy(), p_pre.copy()
    streamer.hold(0.5)
    out["pre_ok"] = True
    tags = detect()
    if getattr(tags, "unavailable", False):
        why = f"vision unavailable: {getattr(tags, 'reason', '')}"
        log(f"[return] at the pre-pose, {why} — not aligning")
        out["result"] = AlignResult(False, 0, float("nan"), float("nan"), reason=why)
        return out
    sc = station_correction(station, tags, T_tool_cam)
    if sc is None:
        log(f"[return] at the pre-pose but no taught tag of {station.name} in view "
            f"(seen: {sorted(tags) or 'none'}) — not aligning")
        out["result"] = AlignResult(False, 0, float("nan"), float("nan"), reason="no taught tag in view")
        return out
    a, dp, rv = sc
    out.update(anchor=a, pre_cam_mm=float(np.linalg.norm(dp)) * 1e3, pre_cam_deg=math.degrees(float(np.linalg.norm(rv))))
    log(f"[return] pre-pose: tag {a.tag_id} in view, {out['pre_cam_mm']:.1f} mm / {out['pre_cam_deg']:.1f} deg to the taught view")
    align_kw.setdefault("max_iters", 12)
    out["result"] = align(streamer, detect, station, T_tool_cam, log=log, **align_kw)
    return out


FULL_6DOF = True           # False = old behaviour: LOCK stations align yaw only (--align-yaw-only)
TOL_DEG_6DOF = 0.5         # full-rotation tolerance (roll/pitch of a small tag is noisier than its yaw)

SMOOTH = True              # False = old behaviour: min-jerk step timed by v/w only + fixed settle (--align-jerky)
ALIGN_A_LIN = 0.05         # m/s^2 peak, per correction step (1 mm → 0.34 s, 10 mm → 1.1 s; the puck allows 0.8)
ALIGN_A_ANG = 0.5          # rad/s^2 peak (0.5 deg → 0.32 s, 2 deg → 0.64 s)
SETTLE_MAX_S = 1.5         # look anyway after this long if the joints still creep

def _acc_kw(scale=1.0):
    """move_tool kwargs for the acceleration cap (alignment steps, d's guided steps, blind d / u).
    scale: d / u at k x 10 mm/s pass k^2 (same profile shape, k x faster; 2026-12-22)."""
    return dict(a=ALIGN_A_LIN * scale, alpha=ALIGN_A_ANG * scale) if SMOOTH else {}


def du_acc_scale(v):
    """Acceleration scale for d / u at speed v [m/s]: (v / 10 mm/s)^2, never below 1."""
    return max(1.0, (float(v) / 0.01) ** 2)


MAX_STEP_M = 0.12          # a single camera correction larger than this is not a real pose error
MAX_SCALE_MISMATCH = 0.35  # |taught tag distance / seen tag distance - 1| above this → tag size / station mismatch


def align(streamer, detect, station, T_tool_cam, gain=0.7, tol_mm=1.0, tol_deg=None,
          max_iters=8, yaw_only=None, v=0.04, w=0.3, settle_s=0.35, log=print,
          on_iter=None, max_step_m=MAX_STEP_M, rot_max_deg=None):
    """Drive `streamer` until a taught tag of `station` is seen as taught
    (the primary tag if visible, else any other tag saved with the station).

    detect() -> {tag_id: Detection}. Returns AlignResult. On a lost tag the
    streamer is left where it is (the caller decides what to do)."""
    if station.anchor is None and not getattr(station, "anchors", None):
        return AlignResult(False, 0, float("nan"), float("nan"), reason="station has no anchor")
    if yaw_only is None:
        yaw_only = bool(station.locked) and not FULL_6DOF
    if tol_deg is None:
        tol_deg = 0.3 if yaw_only else TOL_DEG_6DOF
    hist = []
    anchor = None
    R_start = streamer.R.copy()
    rot_budget = None if rot_max_deg is None else math.radians(rot_max_deg)
    for it in range(1, max_iters + 1):
        tags = detect()
        if getattr(tags, "unavailable", False):
            return AlignResult(False, it - 1, float("nan"), float("nan"), hist,
                               reason=f"vision unavailable: {getattr(tags, 'reason', '')}")
        a = visible_anchor(station, tags)
        if a is None:
            return AlignResult(False, it - 1, float("nan"), float("nan"), hist,
                               reason=f"no taught tag of {station.name} in view (seen {sorted(tags) or 'none'})")
        if anchor is None or a.tag_id != anchor.tag_id:
            anchor = a
            T_taught = np.asarray(anchor.T_cam_tag, float)
            if anchor is not station.anchor:
                log(f"[align] using tag {anchor.tag_id} (primary tag not in view)")
        T_now = average_detection(detect, anchor.tag_id)
        if T_now is None:
            return AlignResult(False, it - 1, float("nan"), float("nan"), hist,
                               reason=f"tag {anchor.tag_id} not seen")
        dT = tcp_correction(T_now, T_taught, T_tool_cam)
        dp, rv = split(dT)
        if yaw_only:
            u_tool = streamer.R.T @ streamer.up      # world up in the tool frame
            rv = u_tool * float(rv @ u_tool)
        e_mm, e_deg = float(np.linalg.norm(dp)) * 1e3, math.degrees(float(np.linalg.norm(rv)))
        hist.append((e_mm, e_deg))
        # sanity: a correction this large, or a tag seen at a very different distance than the FK
        # predicts from here (taught pose + taught snapshot), means the tag size / station /
        # extrinsic does not match — refuse rather than drive off
        d_now = float(np.linalg.norm(T_now[:3, 3]))
        T_exp = (inv_T(np.asarray(T_tool_cam, float)) @ inv_T(make_T(streamer.R, streamer.p))
                 @ make_T(station.R_np, station.p_np) @ np.asarray(T_tool_cam, float) @ T_taught)
        d_exp = float(np.linalg.norm(T_exp[:3, 3]))
        scale = d_exp / max(d_now, 1e-6)
        if e_mm > max_step_m * 1e3 or abs(scale - 1.0) > MAX_SCALE_MISMATCH and it == 1:
            why = (f"correction {e_mm:.0f} mm, tag {anchor.tag_id} seen at {d_now*1e3:.0f} mm but expected "
                   f"{d_exp*1e3:.0f} mm from here (x{scale:.2f}) — tag size changed / wrong station / camera extrinsic? "
                   "NOT moving; re-teach the station")
            log(f"[align] REFUSED: {why}")
            return AlignResult(False, it - 1, e_mm, e_deg, hist, reason=why)
        if on_iter:
            on_iter(it, e_mm, e_deg)
        log(f"[align] iter {it}: {e_mm:.2f} mm, {e_deg:.2f} deg")
        if e_mm < tol_mm and e_deg < tol_deg:
            return AlignResult(True, it, e_mm, e_deg, hist)
        if len(hist) >= 3 and hist[-1][0] > hist[-2][0] * 1.15 > hist[-3][0] * 1.15 ** 2 and hist[-1][0] > 20:
            why = (f"error GROWS with every correction ({hist[-3][0]:.0f} → {hist[-2][0]:.0f} → {hist[-1][0]:.0f} mm): "
                   "the camera extrinsic does not match the mount — press c (tag in view) to re-calibrate T_tool_cam")
            log(f"[align] REFUSED: {why}")
            return AlignResult(False, it, e_mm, e_deg, hist, reason=why)
        # last iteration: take the full step so the final residual is measured
        g = 1.0 if it == max_iters - 1 else gain
        rv_step = g * rv
        if rot_budget is not None:                      # cap the total turn since the start of this alignment
            turned = float(np.linalg.norm(log_rot(streamer.R @ R_start.T)))
            room = max(rot_budget - turned, 0.0)
            n_rv = float(np.linalg.norm(rv_step))
            if n_rv > room:
                rv_step = rv_step * (room / n_rv) if n_rv > 1e-9 else rv_step
        ok = streamer.move_tool(g * dp, rv_step, v=v, w=w, **_acc_kw())
        if not ok:
            return AlignResult(False, it, e_mm, e_deg, hist, reason=f"move rejected: {streamer.last_reject}")
        if SMOOTH and hasattr(streamer, "settle"):
            t_s, still = streamer.settle(min_s=min(settle_s, 0.2), max_s=SETTLE_MAX_S)
            if not still:
                log(f"[align]   joints still moving after {t_s:.1f} s — looking anyway")
        else:
            streamer.hold(settle_s)
    T_now = average_detection(detect, anchor.tag_id) if anchor is not None else None
    if T_now is None:
        return AlignResult(False, max_iters, float("nan"), float("nan"), hist, reason="tag lost")
    dp, rv = split(tcp_correction(T_now, T_taught, T_tool_cam))
    e_mm, e_deg = float(np.linalg.norm(dp)) * 1e3, math.degrees(float(np.linalg.norm(rv)))
    ok = e_mm < tol_mm and e_deg < tol_deg
    return AlignResult(ok, max_iters, e_mm, e_deg, hist,
                       reason="" if ok else ("did not converge" if e_mm >= tol_mm else f"attitude {e_deg:.2f} deg off (turn capped)"))


def servo_descend(streamer, detect, station, T_tool_cam, step_m=0.005, gain=0.6, lateral_max_m=0.008,
                  v=0.02, w=0.2, tol_mm=0.5, tol_deg=0.15, log=print, rotate=False, final_rot_max_deg=1.0):
    """Insertion with the camera watching: from the (aligned) hover pose move along the
    taught approach in `step_m` steps; after each step compare the tag with its snapshot
    taken AT THE GRASP POSE and correct the components perpendicular to the approach axis
    with `gain`. The ATTITUDE is left alone during the steps (rotate=False: the aligned,
    IMU-held attitude is what the rack was taught with; per-frame tag rotation is noisy);
    the final alignment onto the grasp snapshot may turn at most final_rot_max_deg (yaw
    only for LOCK stations when FULL_6DOF is off). Returns dict(ok, steps, blind_mm, final_mm, final_deg, reason)."""
    gv = station.grasp_view
    T_rel = station.T_pre_grasp_np if getattr(station, "T_pre_grasp", None) is not None else None
    if gv is None or T_rel is None:
        return dict(ok=False, steps=0, blind_mm=float("nan"), final_mm=float("nan"), final_deg=float("nan"),
                    reason="station has no grasp-pose tag snapshot (re-teach with the tag visible at the grasp pose)")
    dp_total, rv_total = split(T_rel)
    L = float(np.linalg.norm(dp_total))
    axis = dp_total / L if L > 1e-6 else np.zeros(3)
    n_steps = max(int(math.ceil(L / step_m)), 1)
    travelled, blind, steps = 0.0, 0.0, 0
    for k in range(n_steps + 2):
        tags = detect()
        if getattr(tags, "unavailable", False):        # no data ≠ tag occluded: never continue blind on a dead view
            return dict(ok=False, steps=steps, blind_mm=blind * 1e3, final_mm=float("nan"), final_deg=float("nan"),
                        reason=f"vision unavailable after {travelled*1e3:.0f} mm: {getattr(tags, 'reason', '')} — stopped")
        sc = station_correction(gv, tags, T_tool_cam)
        remaining_est = L - travelled
        lateral = np.zeros(3)
        rv_c = np.zeros(3)
        if sc is not None:
            _, dp_c, rv_c = sc                                  # full move (tool frame) that would reach the goal view
            along = float(dp_c @ axis)
            lateral = dp_c - along * axis
            if np.linalg.norm(lateral) > lateral_max_m:
                return dict(ok=False, steps=steps, blind_mm=blind * 1e3, final_mm=float(np.linalg.norm(dp_c)) * 1e3,
                            final_deg=math.degrees(float(np.linalg.norm(rv_c))),
                            reason=f"lateral error {np.linalg.norm(lateral)*1e3:.1f} mm at {travelled*1e3:.0f} mm — stopped")
            remaining_est = max(along, 0.0)
            if along < 2 * step_m:
                break                                           # close enough: final alignment below
        else:
            blind += min(step_m, remaining_est)
        if remaining_est <= 0.5e-3:
            break
        adv = min(step_m, remaining_est)
        move = axis * adv + gain * lateral
        rot = np.zeros(3)
        if rotate:
            rot = gain * rv_c
            rn = float(np.linalg.norm(rot))
            if rn > math.radians(0.5):
                rot *= math.radians(0.5) / rn
        if not streamer.move_tool(move, rot, v=v, w=w, **_acc_kw(du_acc_scale(v))):
            return dict(ok=False, steps=steps, blind_mm=blind * 1e3, final_mm=float("nan"), final_deg=float("nan"),
                        reason=f"move rejected: {streamer.last_reject}")
        streamer.hold(0.15)
        travelled += adv
        steps += 1
    R_before = streamer.R.copy()
    # the attitude is deliberately held (IMU level / taught hold) and may only turn final_rot_max_deg: a
    # residual rotation inside that cap is not a failure — position is what the insertion needs
    res = align(streamer, detect, gv, T_tool_cam, gain=0.7, tol_mm=tol_mm, tol_deg=max(tol_deg, final_rot_max_deg),
                max_iters=6, v=v, w=w, settle_s=0.3, log=log, max_step_m=0.03, yaw_only=bool(getattr(gv, "locked", True)) and not FULL_6DOF,
                rot_max_deg=final_rot_max_deg)
    turned = math.degrees(float(np.linalg.norm(log_rot(streamer.R @ R_before.T))))
    return dict(ok=res.ok, steps=steps, blind_mm=blind * 1e3, final_mm=res.final_mm, final_deg=res.final_deg,
                reason=res.reason, turned_deg=turned)


def apply_relative(streamer, T_rel_tool, v=0.03, w=0.2, gain=1.0):
    """Move the TCP by a stored relative transform (station tool frame)."""
    dp, rv = split(np.asarray(T_rel_tool, float))
    return streamer.move_tool(gain * dp, gain * rv, v=v, w=w, **_acc_kw(du_acc_scale(v)))


__all__ = ["tcp_correction", "align", "apply_relative", "AlignResult", "exp_rot",
           "visible_anchor", "station_correction", "pre_pose", "return_and_align", "transit_to", "servo_descend"]
