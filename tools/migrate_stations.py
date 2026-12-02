#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-express saved stations' tag snapshots after the camera was re-mounted
(e.g. flipped 180° for the cabling) and the `c` wizard was run again.

    python tools/migrate_stations.py               # uses T_tool_cam_prev -> T_tool_cam from the setup file
    python tools/migrate_stations.py --dry-run     # show what would change
    python tools/migrate_stations.py --old old_T_tool_cam.json   # explicit previous extrinsic (4x4 JSON)

A station stores how the tag looked FROM THE CAMERA when the TCP was at the
taught pose (T_cam_tag). The TCP pose and the tag did not move, only the camera
on the tool did, so  T_cam'_tag = inv(T_tool_cam') @ T_tool_cam @ T_cam_tag.
Originals are backed up as <name>.json.bak-<timestamp>. Already-migrated
stations (note contains the new extrinsic's history stamp) are skipped.
"""
import argparse
import datetime as _dt
import json
import os
import shutil
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
for d in ("teleop", "demo"):
    sys.path.insert(0, os.path.join(_SRC, d))
import stations as stn  # noqa: E402
from nero_stream import inv_T  # noqa: E402
from setup_store import Setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="nero")
    ap.add_argument("--setup", default=None, help="setup JSON (default src/data/<arm>_setup.json)")
    ap.add_argument("--old", default=None, help="JSON file with the previous T_tool_cam (4x4); default: setup T_tool_cam_prev")
    ap.add_argument("--stations-dir", default=stn.STATIONS_DIR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    setup = Setup(a.setup, arm=a.arm)
    T_new = np.asarray(setup.d["T_tool_cam"], float)
    if a.old:
        with open(a.old, encoding="utf-8") as f:
            T_old = np.asarray(json.load(f), float)
    elif setup.d.get("T_tool_cam_prev") is not None:
        T_old = np.asarray(setup.d["T_tool_cam_prev"], float)
    else:
        sys.exit("no previous extrinsic: the setup has no T_tool_cam_prev (run the c wizard first, "
                 "or pass --old file.json)")
    stamp = next((h["t"] for h in reversed(setup.d.get("history", [])) if h.get("key") == "T_tool_cam"), "?")
    M = inv_T(T_new) @ T_old                      # camera_new <- camera_old
    ang = np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))
    print(f"camera re-mount: rotated {ang:.1f} deg, shifted {np.linalg.norm(M[:3, 3])*1e3:.1f} mm "
          f"(new extrinsic from {stamp})")
    if ang < 0.5 and np.linalg.norm(M[:3, 3]) < 2e-3:
        print("old and new extrinsics are the same — nothing to migrate")
        return
    tag = f"migrated->{stamp}"
    names = stn.list_stations(a.stations_dir)
    if not names:
        sys.exit(f"no stations in {a.stations_dir}")
    for n in names:
        try:
            st = stn.Station.load(n, a.stations_dir)
        except TypeError:
            print(f"  {n}: not a station file — skip")
            continue
        if tag in (st.note or ""):
            print(f"  {n}: already migrated — skip")
            continue
        anchors = st.all_anchors
        if not anchors:
            print(f"  {n}: no tag snapshot — skip")
            continue
        for anc in anchors:
            anc.T_cam_tag = (M @ np.asarray(anc.T_cam_tag, float)).tolist()
        st.anchor = anchors[0]
        st.anchors = anchors
        st.note = ((st.note + " | ") if st.note else "") + tag
        print(f"  {n}: tags {[x.tag_id for x in anchors]} re-expressed" + (" (dry run)" if a.dry_run else ""))
        if not a.dry_run:
            path = os.path.join(a.stations_dir, f"{n}.json")
            shutil.copy(path, path + ".bak-" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
            st.save(a.stations_dir)
    print("done" + (" (nothing written)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
