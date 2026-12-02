#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Station repeatability test: teach a tag station, then N times move away,
come back (joint replay) and camera-align — report how close you get.

    python tools/station_repeat_test.py --teach --trials 5                 # teach st_NN at the CURRENT pose (tag in view), then test
    python tools/station_repeat_test.py --station st_01 --trials 5         # test an existing station
    python tools/station_repeat_test.py --station st_01 --no-align         # joint replay only (what the arm does alone)
    python tools/station_repeat_test.py --calib-cam --teach                # run the camera-extrinsic wizard first (tag in view)
    python tools/station_repeat_test.py --dry-run --teach --trials 3       # fake arm + fake camera self-test

Per trial:  perturb (random ±offset-mm / ±offset-deg from the station) →
            joint move to the PRE-POSE (--pre-back behind / --pre-up above the taught pose, tool frame,
            so a moved tag is still in the camera's view) → camera error seen from there →
            align down onto the tag → camera residual AFTER align, iterations, TCP offset vs the taught pose.
            --pre-back 0 --pre-up 0 reproduces the old "replay the exact joints, then align".
A JSON report goes to src/data/reports/.
"""
import argparse
import datetime as _dt
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
for d in ("teleop", "demo"):
    sys.path.insert(0, os.path.join(_SRC, d))
import arm_models  # noqa: E402
import calib_wizards as cw  # noqa: E402
import stations as stn  # noqa: E402
import vision_d405 as vd  # noqa: E402
import visual_align as va  # noqa: E402
from nero_stream import NeroStreamer, StreamConfig, FakeRobot, make_T, exp_rot, log_rot  # noqa: E402
from setup_store import Setup  # noqa: E402

REPORT_DIR = os.path.join(_SRC, "data", "reports")


def cam_error(detect, st, T_tool_cam):
    """(mm, deg) TCP correction the camera asks for right now, or (nan, nan) if the tag is not seen."""
    T = va.average_detection(detect, st.anchor.tag_id)
    if T is None:
        return float("nan"), float("nan")
    dp, rv = va.split(va.tcp_correction(T, st.T_cam_tag_np, T_tool_cam))
    return float(np.linalg.norm(dp)) * 1e3, math.degrees(float(np.linalg.norm(rv)))


def pose_delta(s, st):
    """FK pose of the current command vs the taught station pose: (mm, deg)."""
    dp = s.p - st.p_np
    return float(np.linalg.norm(dp)) * 1e3, math.degrees(float(np.linalg.norm(log_rot(s.R @ st.R_np.T))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="nero")
    ap.add_argument("--can", default="can0")
    ap.add_argument("--fw", default="auto")
    ap.add_argument("--speed", type=int, default=40, help="arm speed percent")
    ap.add_argument("--station", default=None, help="station name (default: newest in src/data/stations)")
    ap.add_argument("--teach", action="store_true", help="save the current pose + nearest tag as a new station first")
    ap.add_argument("--calib-cam", action="store_true", help="run the camera-extrinsic wizard first (tag in view)")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--offset-mm", type=float, default=30.0)
    ap.add_argument("--offset-deg", type=float, default=5.0)
    ap.add_argument("--no-align", action="store_true", help="joint replay only, no camera correction")
    ap.add_argument("--tag-size", type=float, default=None)
    ap.add_argument("--tag-black", default=None, metavar="ID:MM,...",
                    help="per-tag size, edge of the BLACK square in mm, e.g. 12:24.2,13:30")
    ap.add_argument("--tag-overall", default=None, metavar="ID:MM,...",
                    help="per-tag size given as the OVERALL printed size incl. the white border, e.g. 12:30.2 "
                         "(black edge = overall x 8/(8+2*quiet modules))")
    ap.add_argument("--quiet-modules", type=int, default=1, help="white border width in modules for --tag-overall (default 1)")
    ap.add_argument("--tag-candidates", default=None, metavar="MM,MM", help="possible BLACK-edge sizes; each tag's size is identified from the stereo depth (default: setup, 24,32)")
    ap.add_argument("--tag-overall-candidates", default=None, metavar="MM,MM", help="possible OVERALL sizes incl. the white border, e.g. 30,40")
    ap.add_argument("--save-tag-sizes", action="store_true", help="store the per-tag sizes in the setup file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before the arm starts moving")
    ap.add_argument("--view", action="store_true", help="live camera window with the detections")
    ap.add_argument("--view-rotate", type=int, default=180, choices=[0, 90, 180, 270], help="rotate the window (display only)")
    ap.add_argument("--pre-back", type=float, default=0.05, help="pre-pose: this far behind the station [m]")
    ap.add_argument("--pre-up", type=float, default=0.05, help="pre-pose: this far above the station [m]")
    a = ap.parse_args()

    setup = Setup(arm=a.arm)
    model = arm_models.get_model(a.arm)
    tag_size = a.tag_size if a.tag_size is not None else setup.tag_size
    tag_sizes = dict(setup.tag_sizes)
    tag_sizes.update(vd.parse_tag_sizes(a.tag_black, a.tag_overall, a.quiet_modules))
    if a.save_tag_sizes and tag_sizes:
        setup.set("tag_sizes_m", {str(k): v for k, v in tag_sizes.items()}, "per-tag sizes (CLI)")
        print(f"[tags] per-tag sizes saved → {setup.path}")
    cands = vd.parse_candidates(a.tag_candidates, a.tag_overall_candidates, a.quiet_modules) or setup.tag_size_candidates
    if a.save_tag_sizes and (a.tag_candidates or a.tag_overall_candidates):
        setup.set("tag_size_candidates_m", cands, "tag size candidates (CLI)")
    tag_size_map = dict(tag_sizes, default=tag_size, candidates=cands)
    T_tool_cam = setup.T_tool_cam
    scfg = StreamConfig(up=setup.up.copy(), speed_percent=a.speed,
                        tcp_xyz=tuple(setup.d["tcp_xyz"]), tcp_rpy=tuple(setup.d["tcp_rpy"]))
    print(f"[repeat] {setup.summary()}")
    if not setup.was_set("T_tool_cam") and not a.dry_run and not a.calib_cam:
        print("[repeat] WARNING: camera extrinsic T_tool_cam is the DEFAULT guess — align may step the wrong way. "
              "Run with --calib-cam (tag in view) or press c in the teleop first.")

    # ---- hardware / fakes ------------------------------------------------------
    if a.dry_run:
        q0 = np.array([0.0, -1.2, 0.0, 1.6, 0.0, 0.3, 0.0]) if model.n == 7 else np.array([0.0, 1.635, -0.765, 0.0, 0.787, 0.0])
        robot = FakeRobot(q0, lag=0.06, joint_offset=np.array([0.0, 0.010, -0.012, 0.0, 0.015, 0.008, 0.006][:model.n]))
        s = NeroStreamer(robot, scfg, model=model)
        T_true = lambda: make_T(*s.fk(robot.q_actual()))  # noqa: E731
        T_tag_in_cam = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [0.0, 0.0, 0.12])   # 12 cm in front
        cam = vd.FakeCamera(T_true, T_tool_cam, {7: T_true() @ T_tool_cam @ T_tag_in_cam})
        detect = cam.detect
        print("[repeat] DRY RUN: fake arm (hidden sag/backlash) + fake tag 7 at 12 cm")
    else:
        robot = (arm_models.connect_nero(a.can, a.fw, a.speed) if a.arm == "nero"
                 else arm_models.connect_piper(a.can, a.fw, a.arm, a.speed))
        s = NeroStreamer(robot, scfg, model=model)
        d405 = vd.D405Camera()
        det = vd.TagDetector(d405.intrinsics(), tag_size_map)
        cam = vd.CameraWorker(d405, det, view=a.view, rotate=a.view_rotate)
        detect = cam.detect
        tags = detect()
        print(f"[repeat] D405 ready, tag sizes {det.describe()}, tags in view now: "
              + (", ".join(f"{k} @ {np.linalg.norm(v.T_cam_tag[:3, 3])*1e3:.0f} mm" for k, v in tags.items()) or "NONE"))

    def confirm(msg):
        if a.yes or a.dry_run:
            return True
        return input(f"{msg} [Enter = go, n = abort] ").strip().lower() not in ("n", "q")

    # ---- camera extrinsic wizard --------------------------------------------------
    if a.calib_cam:
        if not confirm("[repeat] CAMERA wizard: the arm moves ±2 cm / ±6° with the tag in view."):
            return
        T, ok, info = cw.camera_fit_wizard(s, detect)
        if T is None or not ok:
            print(f"[repeat] camera fit failed/poor: {info.get('msg', info)} — stopping"); return
        T_tool_cam = T
        if setup.was_set("T_tool_cam"):
            setup.set("T_tool_cam_prev", setup.d["T_tool_cam"], "previous camera extrinsic (for tools/migrate_stations.py)")
        setup.set("T_tool_cam", T, f"camera_fit_wizard tag {info['tag_id']} (station_repeat_test)")
        print(f"[repeat] T_tool_cam saved:\n{np.round(T, 3)}")

    # ---- station --------------------------------------------------------------------
    if a.teach:
        tags = detect()
        if not tags:
            print("[repeat] no tag in view — move the camera over a tag (10-25 cm) and retry"); return
        tid = min(tags, key=lambda k: np.linalg.norm(tags[k].T_cam_tag[:3, 3]))
        d = tags[tid]
        n = len(stn.list_stations()) + 1
        name = a.station or f"st_{n:02d}"
        sz = (lambda k: det.size_for(k) if not a.dry_run else tag_size)
        st = stn.make_station(name, s.q_cmd, s.p, s.R, True, (tid, sz(tid), d.T_cam_tag, d.reproj_err_px),
                              note="station_repeat_test --teach",
                              detections=[(k, sz(k), v.T_cam_tag, v.reproj_err_px) for k, v in sorted(tags.items())])
        print(f"[repeat] taught {name}: tags {sorted(tags)} (primary {tid} at {np.round(d.T_cam_tag[:3, 3]*1e3, 1)} mm, "
              f"reproj {d.reproj_err_px:.2f} px) → {st.save()}")
    else:
        names = stn.list_stations()
        if not names and a.station is None:
            print("[repeat] no stations yet — use --teach with a tag in view"); return
        st = stn.Station.load(a.station or names[-1])
        if st.anchor is None:
            print(f"[repeat] {st.name} has no tag snapshot — teach it again with a tag in view"); return
        print(f"[repeat] station {st.name}: tags {[x.tag_id for x in st.all_anchors]}, taught {st.saved_at}")

    fwd_tool = setup.M @ np.array([1.0, 0.0, 0.0])
    up_tool = np.asarray((setup.d.get("imu") or {}).get("a_up_tool") or (setup.M @ np.array([0.0, 0.0, 1.0])), float)
    if not confirm(f"[repeat] {a.trials} trials: ±{a.offset_mm:.0f} mm / ±{a.offset_deg:.0f}° perturbation → "
                   f"pre-pose ({a.pre_back*1e2:.0f} cm back, {a.pre_up*1e2:.0f} cm up) → "
                   f"{'align' if not a.no_align else 'no align'} at {st.name}. Arm will move."):
        return

    # ---- trials -----------------------------------------------------------------------
    rng = np.random.default_rng(a.seed)
    rows = []
    for k in range(1, a.trials + 1):
        # 1) go to the station first (so the perturbation is relative to it), then perturb
        s.goto_joints(st.q_np, qdot=0.5)
        s.R, s.p = st.R_np.copy(), st.p_np.copy()
        s.hold(0.3)
        dp = rng.uniform(-1, 1, 3); dp = dp / np.linalg.norm(dp) * a.offset_mm * 1e-3 * rng.uniform(0.5, 1.0)
        rv = rng.uniform(-1, 1, 3); rv = rv / np.linalg.norm(rv) * math.radians(a.offset_deg) * rng.uniform(0.5, 1.0)
        if not s.move_line(st.p_np + dp, exp_rot(rv) @ st.R_np, v=0.05, w=0.4):
            print(f"[repeat] trial {k}: perturbation rejected ({s.last_reject}) — smaller --offset-mm?")
            continue
        s.hold(0.4)
        # 2) come back: pre-pose (behind + above, tool frame) then align down
        t0 = time.perf_counter()
        if a.no_align:
            p_pre, R_pre = va.pre_pose(st, a.pre_back, a.pre_up, fwd_tool, up_tool, up_world=s.up)
            q_pre = st.q_np if (a.pre_back == 0 and a.pre_up == 0) else s.model.ik(st.q_np, p_pre, R_pre, s.R_t, s.t_t, iters=60)[0]
            s.goto_joints(q_pre, qdot=0.5)
            s.R, s.p = R_pre.copy(), p_pre.copy()
            s.hold(0.5)
            pre_mm, pre_deg = cam_error(detect, st, T_tool_cam)
            row = dict(trial=k, perturb_mm=float(np.linalg.norm(dp)) * 1e3, perturb_deg=math.degrees(np.linalg.norm(rv)),
                       pre_cam_mm=pre_mm, pre_cam_deg=pre_deg, t_total_s=time.perf_counter() - t0)
            print(f"[repeat] trial {k}: perturb {row['perturb_mm']:.0f} mm/{row['perturb_deg']:.1f}° → pre-pose sees "
                  f"{pre_mm:.1f} mm/{pre_deg:.1f}° to the taught view" + ("" if np.isfinite(pre_mm) else "  (tag NOT seen)"))
        else:
            out = va.return_and_align(s, detect, st, T_tool_cam, a.pre_back, a.pre_up, fwd_tool, up_tool,
                                      log=lambda *m: None)
            s.hold(0.4)
            res = out["result"]
            post_mm, post_deg = cam_error(detect, st, T_tool_cam)
            corr_mm, corr_deg = pose_delta(s, st)
            row = dict(trial=k, perturb_mm=float(np.linalg.norm(dp)) * 1e3, perturb_deg=math.degrees(np.linalg.norm(rv)),
                       pre_cam_mm=out["pre_cam_mm"], pre_cam_deg=out["pre_cam_deg"],
                       tag=None if out["anchor"] is None else out["anchor"].tag_id,
                       align_ok=res.ok, align_iters=res.iters, align_reason=res.reason,
                       final_cam_mm=post_mm, final_cam_deg=post_deg, tcp_vs_taught_mm=corr_mm,
                       tcp_vs_taught_deg=corr_deg, t_total_s=time.perf_counter() - t0)
            print(f"[repeat] trial {k}: perturb {row['perturb_mm']:.0f} mm/{row['perturb_deg']:.1f}° → pre-pose sees "
                  f"{out['pre_cam_mm']:.1f} mm/{out['pre_cam_deg']:.1f}° (tag {row['tag']}) → align {res.iters} it → "
                  f"{post_mm:.2f} mm/{post_deg:.2f}°  (TCP {corr_mm:.2f} mm from taught pose, {row['t_total_s']:.1f} s) "
                  f"{'OK' if res.ok else 'FAIL ' + res.reason}")
        rows.append(row)

    s.goto_joints(st.q_np, qdot=0.5)
    s.hold(0.3)
    s.ramp_down()

    # ---- summary ----------------------------------------------------------------------
    def stat(key):
        v = np.array([r[key] for r in rows if key in r and np.isfinite(r[key])], float)
        return (float(v.mean()), float(v.max()), len(v)) if v.size else (float("nan"), float("nan"), 0)

    print("\n[repeat] ===== summary over", len(rows), "trials =====")
    m, mx, n = stat("pre_cam_mm"); print(f"  seen from the pre-pose:      mean {m:.1f} mm, max {mx:.1f} mm  (n={n}; ≈ pre-pose offset)")
    if not a.no_align:
        m, mx, n = stat("final_cam_mm"); print(f"  after align (camera):        mean {m:.2f} mm, max {mx:.2f} mm  (n={n})")
        m, mx, n = stat("final_cam_deg"); print(f"                               mean {m:.2f}°,  max {mx:.2f}°")
        m, mx, n = stat("align_iters"); print(f"  align iterations:            mean {m:.1f}, max {mx:.0f};  "
                                              f"ok {sum(1 for r in rows if r.get('align_ok'))}/{n}")
        m, mx, n = stat("tcp_vs_taught_mm"); print(f"  TCP vs taught pose (FK):     mean {m:.2f} mm, max {mx:.2f} mm  "
                                                  "(= how far the tag moved + arm repeatability)")
        m, mx, n = stat("t_total_s"); print(f"  time per return:             mean {m:.1f} s, max {mx:.1f} s")
    os.makedirs(REPORT_DIR, exist_ok=True)
    out = os.path.join(REPORT_DIR, f"station_repeat_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(station=st.name, tags=[x.tag_id for x in st.all_anchors], dry_run=a.dry_run,
                       offset_mm=a.offset_mm, offset_deg=a.offset_deg, pre_back=a.pre_back, pre_up=a.pre_up,
                       align=not a.no_align, trials=rows), f, indent=2)
    print(f"[repeat] report → {out}")
    if not a.dry_run:
        cam.close()


if __name__ == "__main__":
    main()
