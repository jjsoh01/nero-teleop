#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distributed camera, PC side: connect to the Jetson, and for every frame it sends
align the raw depth to the colour image, detect the AprilTags and (when the Jetson
asks, at a plate hover) the plate rim with FastSAM — all on that ONE frame — and
send the result back with the Jetson's frame id and grab time untouched.

No calibration lives here: intrinsics, extrinsics, depth scale and tag sizes
come from the Jetson (its nero_setup.json + the D405) in the config message.
CLI: tools/vision_pc.py.
"""
from __future__ import annotations

import os
import socket
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _d in (_HERE, os.path.join(_SRC, "teleop")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import vision_link as vl  # noqa: E402


class VisionNode:
    def __init__(self, jetson, plate_detector=None, plate_model_name=None, plate_device=None, view=False,
                 rotate=180, save_dir=None, debug_delay=0.0, link_timeout=6.0, log=print):
        self.addr = vl.parse_hostport(jetson)
        self.plate, self.plate_model_name, self.plate_device = plate_detector, plate_model_name, plate_device
        self.view, self.rotate, self.save_dir = view, rotate, save_dir
        self.debug_delay, self.link_timeout, self.log = float(debug_delay), float(link_timeout), log
        self.stop = False
        self.n_frames = 0
        self.last = {}
        self._fps_t = []
        self._window = "D405 tags (PC)"

    # ------------------------------------------------------------------ main loop
    def run(self, once=False):
        warned = False
        while not self.stop:
            try:
                sock = socket.create_connection(self.addr, timeout=2.0)
            except OSError as e:
                if not warned:
                    self.log(f"[vision-pc] waiting for the Jetson at {self.addr[0]}:{self.addr[1]} ({e}) — retrying every 1 s")
                    warned = True
                time.sleep(1.0)
                continue
            warned = False
            vl.tune(sock)
            sock.settimeout(self.link_timeout)
            self.log(f"[vision-pc] connected to {self.addr[0]}:{self.addr[1]}")
            try:
                self._session(sock)
            except (OSError, ValueError, vl.LinkClosed) as e:
                self.log(f"[vision-pc] link lost: {e or e.__class__.__name__} — reconnecting")
            finally:
                sock.close()
            if once:
                return

    def _session(self, sock):
        from vision_d405 import TagDetector  # noqa: WPS433
        hdr, _ = vl.recv_msg(sock)
        if hdr.get("type") != "config" or hdr.get("proto") != vl.PROTO:
            raise ValueError(f"unexpected first message {hdr.get('type')} / protocol {hdr.get('proto')}")
        self.c_intr = vl.intr_from_dict(hdr["color_intr"])
        self.d_intr = vl.intr_from_dict(hdr["depth_intr"])
        self.depth_scale = float(hdr["depth_scale"])
        self.T_cd = np.asarray(hdr["T_color_depth"], float)
        self.det = TagDetector(self.c_intr, hdr["tag_sizes"])
        self.det.seed_resolved(hdr.get("resolved"))
        ident = vl.is_identity_alignment(self.d_intr, self.c_intr, self.T_cd)
        self.log(f"[vision-pc] {hdr.get('source')}: colour {self.c_intr.width}x{self.c_intr.height} "
                 f"({hdr.get('color_enc')}), depth {self.d_intr.width}x{self.d_intr.height} x {self.depth_scale:g} m, "
                 f"alignment {'identity' if ident else 'reprojected'}; tags: {self.det.describe()}")
        vl.send_msg(sock, dict(type="hello", host=socket.gethostname(), plate=self.plate is not None,
                               plate_model=self.plate_model_name, plate_device=self.plate_device))
        vl.send_msg(sock, dict(type="ready"))
        while not self.stop:
            hdr, payload = vl.recv_msg(sock)
            if hdr.get("type") != "frame":
                continue
            result, color, tags, quad = self.process(hdr, payload)
            vl.send_msg(sock, result)
            vl.send_msg(sock, dict(type="ready"))           # credit for the NEXT (newest) frame
            self.n_frames += 1
            if self.view:
                self._show(color, tags, quad, hdr, result)

    # ------------------------------------------------------------------ one frame
    def process(self, hdr, payload):
        t0 = time.perf_counter()
        n_c = int(hdr["color_len"])
        color = vl.decode_color(hdr, memoryview(payload)[:n_c])
        depth_raw = np.frombuffer(memoryview(payload)[n_c:], np.uint16).reshape(tuple(hdr["depth_shape"]))
        t1 = time.perf_counter()
        depth = vl.align_depth_to_color(depth_raw, self.depth_scale, self.d_intr, self.c_intr, self.T_cd)
        t2 = time.perf_counter()
        tags = self.det.detect(color, depth)
        t3 = time.perf_counter()
        plate_out, quad = None, None
        if hdr.get("plate"):
            req = hdr["plate"]
            try:
                if self.plate is None:
                    raise RuntimeError("this vision PC has no --plate-model")
                quad = self.plate.outline(color, tuple(req["roi"]))
                plate_out = dict(req=req["req"], quad=np.asarray(quad, float).tolist())
            except Exception as e:  # noqa: BLE001  (PlateError and anything from the model)
                plate_out = dict(req=req["req"], error=f"{e}")
        t4 = time.perf_counter()
        if self.debug_delay:
            time.sleep(self.debug_delay)
        ms = dict(decode=1e3 * (t1 - t0), align=1e3 * (t2 - t1), tags=1e3 * (t3 - t2), plate=1e3 * (t4 - t3),
                  total=1e3 * (time.perf_counter() - t0))
        self.last = ms
        result = dict(type="result", id=hdr["id"], t_grab=hdr["t_grab"],
                      tags=vl.detections_to_wire(tags, self.det.size_for),
                      resolved={str(k): v for k, v in self.det.resolved.items()}, plate=plate_out, ms=ms)
        return result, color, tags, quad

    # ------------------------------------------------------------------ window
    def _show(self, color, tags, quad, hdr, result):
        import cv2  # noqa: WPS433
        from vision_d405 import draw_tags  # noqa: WPS433
        now = time.monotonic()
        self._fps_t = [t for t in self._fps_t if now - t < 2.0] + [now]
        fps = (len(self._fps_t) - 1) / (self._fps_t[-1] - self._fps_t[0]) if len(self._fps_t) > 1 else 0.0
        img = color.copy()
        if quad is not None:
            cv2.polylines(img, [np.rint(np.asarray(quad)).astype(int)], True, (255, 0, 255), 2)
        if hdr.get("plate") and result.get("plate", {}).get("error"):
            hdr.setdefault("overlay", []).append(f"plate: {result['plate']['error']}")
        ms = result["ms"]
        lines = [f"PC {fps:.0f} fps  frame {hdr['id']}  align {ms['align']:.0f} ms  tags {ms['tags']:.0f} ms"
                 + (f"  plate {ms['plate']:.0f} ms" if hdr.get("plate") else "")
                 + f"  tags: {', '.join(str(k) for k in sorted(tags)) or 'none'}"] + list(hdr.get("overlay") or [])
        cv2.imshow(self._window, draw_tags(img, tags, self.c_intr, self.det.size_for, self.rotate, lines, cv2=cv2))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"):
            d = self.save_dir or os.path.join(_SRC, "data", "logs")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, time.strftime("pc_frame_%Y%m%d_%H%M%S.png"))
            print(f"[vision-pc] {path}" if cv2.imwrite(path, color) else "[vision-pc] save failed")
        elif k == ord("q"):
            self.stop = True
