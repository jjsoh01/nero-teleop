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
                 rotate=180, save_dir=None, debug_delay=0.0, link_timeout=6.0, log=print, stream=None,
                 stream_depth=True):
        self.addr = vl.parse_hostport(jetson)
        self.plate, self.plate_model_name, self.plate_device = plate_detector, plate_model_name, plate_device
        self.view, self.rotate, self.save_dir = view, rotate, save_dir
        self.debug_delay, self.link_timeout, self.log = float(debug_delay), float(link_timeout), log
        self.stop = False
        self.n_frames = 0
        self.last = {}
        self._fps_t = []
        self._window = "D405 tags (PC)"
        self.stream = None
        if stream:
            self.stream = MjpegStream(vl.parse_hostport(stream, 8766),
                                      self._annotate_with_depth if stream_depth else self._annotate,
                                      log=log, width=1280 if stream_depth else 960)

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
            result, color, tags, quad, depth = self.process(hdr, payload)
            vl.send_msg(sock, result)
            vl.send_msg(sock, dict(type="ready"))           # credit for the NEXT (newest) frame
            self.n_frames += 1
            now = time.monotonic()
            self._fps_t = [t for t in self._fps_t if now - t < 2.0] + [now]
            if self.stream is not None:
                self.stream.offer(color, tags, quad, hdr, result, depth)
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
        return result, color, tags, quad, depth

    # ------------------------------------------------------------------ window
    def _show(self, color, tags, quad, hdr, result):
        import cv2  # noqa: WPS433
        cv2.imshow(self._window, self._annotate(color, tags, quad, hdr, result))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"):
            d = self.save_dir or os.path.join(_SRC, "data", "logs")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, time.strftime("pc_frame_%Y%m%d_%H%M%S.png"))
            print(f"[vision-pc] {path}" if cv2.imwrite(path, color) else "[vision-pc] save failed")
        elif k == ord("q"):
            self.stop = True

    def _annotate_with_depth(self, color, tags, quad, hdr, result, depth=None):
        """Stream view: annotated colour | aligned depth side by side (panel, 2026-12-09)."""
        import cv2  # noqa: WPS433
        left = self._annotate(color, tags, quad, hdr, result)
        if depth is None:
            return left
        right = depth_view(depth, self.rotate, cv2=cv2)
        if right.shape[:2] != left.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
        return np.hstack([left, right])

    def _annotate(self, color, tags, quad, hdr, result, depth=None):
        """Colour frame with tags, plate outline and the teleop's overlay lines (window and stream)."""
        import cv2  # noqa: WPS433
        from vision_d405 import draw_tags  # noqa: WPS433
        ft = list(self._fps_t)                           # result fps, counted in the vision loop
        fps = (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 1 else 0.0
        img = color.copy()
        if quad is not None:
            cv2.polylines(img, [np.rint(np.asarray(quad)).astype(int)], True, (255, 0, 255), 2)
        extra = [f"plate: {result['plate']['error']}"] if hdr.get("plate") and (result.get("plate") or {}).get("error") else []
        ms = result["ms"]
        lines = [f"PC {fps:.0f} fps  frame {hdr['id']}  align {ms['align']:.0f} ms  tags {ms['tags']:.0f} ms"
                 + (f"  plate {ms['plate']:.0f} ms" if hdr.get("plate") else "")
                 + f"  tags: {', '.join(str(k) for k in sorted(tags)) or 'none'}"] + list(hdr.get("overlay") or []) + extra
        return draw_tags(img, tags, self.c_intr, self.det.size_for, self.rotate, lines, cv2=cv2)


DEPTH_RANGE_M = (0.07, 0.50)          # D405 working range: colour scale of the depth view


def depth_view(depth_m, rotate=0, rng=DEPTH_RANGE_M, cv2=None):
    """Aligned depth [m] → BGR colour image (near = red, far = blue, no data = black), rotated like the
    colour view, with the scale written on it."""
    if cv2 is None:
        import cv2  # noqa: WPS433
    d = np.nan_to_num(np.asarray(depth_m, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    valid = d > 0
    t = np.clip((d - rng[0]) / (rng[1] - rng[0]), 0.0, 1.0)
    img = cv2.applyColorMap((255 * (1.0 - t)).astype(np.uint8), cv2.COLORMAP_JET)
    img[~valid] = 0
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(rotate) % 360)
    if rot is not None:
        img = cv2.rotate(img, rot)
    cov = 100.0 * float(valid.mean()) if valid.size else 0.0
    mid = d[d.shape[0] // 2 - 2:d.shape[0] // 2 + 3, d.shape[1] // 2 - 2:d.shape[1] // 2 + 3]
    mid = mid[mid > 0]
    txt = (f"depth {rng[0]*100:.0f}-{rng[1]*100:.0f} cm (red near, blue far)  valid {cov:.0f}%"
           + (f"  centre {float(np.median(mid))*1e3:.0f} mm" if mid.size else "  centre -"))
    s = max(0.5, img.shape[1] / 1280.0)
    th = max(1, int(round(1.5 * s)))
    (tw, tht), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, th)
    cv2.rectangle(img, (4, 4), (16 + tw, 14 + tht + base), (0, 0, 0), -1)
    cv2.putText(img, txt, (10, 8 + tht), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), th, cv2.LINE_AA)
    c = (img.shape[1] // 2, img.shape[0] // 2)
    cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, int(20 * s), 1)
    return img


class MjpegStream:
    """The annotated camera view as MJPEG on http://HOST:PORT/stream (the button panel shows it).
    Drawing and JPEG encoding run on their own thread, only while someone watches, at most max_fps,
    newest frame only — the vision loop just drops a reference in a slot."""

    def __init__(self, addr, annotate, log=print, max_fps=12.0, width=960, quality=80):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: WPS433
        import threading  # noqa: WPS433
        self.annotate, self.log, self.period, self.width, self.quality = annotate, log, 1.0 / max_fps, width, quality
        self._slot, self._jpeg, self._seq, self.viewers = None, None, 0, 0
        self._cv = threading.Condition()
        stream = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.split("?")[0] != "/stream":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                seq = -1
                with stream._cv:
                    stream.viewers += 1
                    stream._cv.notify_all()
                try:
                    while True:
                        with stream._cv:
                            stream._cv.wait_for(lambda: stream._seq != seq, timeout=5.0)
                            jpg, seq = stream._jpeg, stream._seq
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    with stream._cv:
                        stream.viewers -= 1

        self.srv = ThreadingHTTPServer(addr, H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True, name="mjpeg-http").start()
        threading.Thread(target=self._encode, daemon=True, name="mjpeg-enc").start()
        log(f"[vision-pc] camera stream on http://{addr[0]}:{self.srv.server_address[1]}/stream")

    def offer(self, *frame):
        if self.viewers:
            with self._cv:
                self._slot = frame
                self._cv.notify_all()

    def _encode(self):
        import cv2  # noqa: WPS433
        t_last = 0.0
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._slot is not None, timeout=1.0)
                frame, self._slot = self._slot, None
            if frame is None:
                continue
            wait = self.period - (time.monotonic() - t_last)
            if wait > 0:
                time.sleep(wait)
            t_last = time.monotonic()
            try:
                img = self.annotate(*frame)
                if img.shape[1] > self.width:
                    img = cv2.resize(img, (self.width, round(img.shape[0] * self.width / img.shape[1])), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            except Exception as e:  # noqa: BLE001
                self.log(f"[vision-pc] stream frame failed: {e}")
                continue
            if ok:
                with self._cv:
                    self._jpeg, self._seq = buf.tobytes(), self._seq + 1
                    self._cv.notify_all()
