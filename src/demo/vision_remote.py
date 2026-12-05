#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distributed camera, Jetson side: grab here, detect on the PC.

    src = D405RawSource()                                   # no rs.align, no aruco on the Jetson
    cam = RemoteCameraWorker(src, TagSizes(tag_size_map), listen=("192.168.50.2", 5810))
    tags = cam.detect()                                     # waits for a PC result of a frame grabbed AFTER the call
    cam.close()

Same consumer interface as vision_d405.CameraWorker (detect / latest / latest_frame /
intrinsics / overlay / health / stats_line), plus
    latest_cloud_cam(stride)  depth points of the NEWEST raw frame, in the colour-camera
                              frame, computed HERE — the depth guard does not depend on the link
    plate_snapshot(roi, after) tags + plate rim outline of ONE frame grabbed after `after`

Threads (none of them is the 100 Hz control loop, which only reads cached state):
    grab   D405 → newest (colour, Z16) in a one-slot mailbox (older frames are dropped)
    serve  accept the PC, send config, then one frame per PC credit, at most --vision-fps
    reader results from the PC; stale / out-of-order results are dropped
"""
from __future__ import annotations

import os
import socket
import struct
import sys
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _d in (_HERE, os.path.join(_SRC, "teleop")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import vision_link as vl  # noqa: E402
from vision_d405 import Intrinsics, LatencyStats, NoView, TagSizes  # noqa: E402
from nero_stream import make_T  # noqa: E402


class VisionUnavailable(RuntimeError):
    """The PC (or the camera) cannot give a fresh answer right now. Do not move on vision."""


# ============================================================================ frame sources
class D405RawSource:
    """The D405 without alignment: colour BGR8 + raw Z16 depth, both 1280x720 by default."""

    def __init__(self, width=1280, height=720, fps=30, serial=None):
        from vision_d405 import D405Camera  # noqa: WPS433
        self.cam = D405Camera(width, height, fps, serial, align=False)
        self.color_intr = self.cam.intrinsics()
        self.depth_intr = self.cam.depth_intrinsics()
        self.depth_scale = float(self.cam.depth_scale)
        self.T_color_depth = np.asarray(self.cam.T_color_depth, float)
        self.name = "D405"

    def frames(self):
        return self.cam.frames_raw()

    def close(self):
        self.cam.close()


def render_tag_scene(intr, tags, depth_scale=1e-4, plane_T=None, bg=110):
    """Synthetic colour + Z16 depth: AprilTags 36h11 printed on a white card on a grey
    table plane. tags: {id: (edge_m, T_cam_tag)}. All tags lie in the plane of the first
    one unless plane_T (T_cam_plane) is given. Returns (color uint8 HxWx3, depth uint16)."""
    import cv2  # noqa: WPS433
    W, H = int(intr.width), int(intr.height)
    K = intr.K
    img = np.full((H, W), bg, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tid, (edge, T) in tags.items():
        T = np.asarray(T, float)
        mod = edge / 8.0                                       # 6 data + 2 border modules
        side = 8 * 40
        marker = cv2.aruco.generateImageMarker(dictionary, int(tid), side)
        q = 2 * 40                                             # 2-module white quiet zone
        card = cv2.copyMakeBorder(marker, q, q, q, q, cv2.BORDER_CONSTANT, value=255)
        n = card.shape[0]
        half = edge / 2 + 2 * mod
        obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
        pc = obj @ T[:3, :3].T + T[:3, 3]
        uv = (pc[:, :2] / pc[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(uv))
        warped = cv2.warpPerspective(card, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(card, 255), Hm, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        img[mask > 0] = warped[mask > 0]
    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    T0 = np.asarray(plane_T if plane_T is not None else next(iter(tags.values()))[1], float)
    n_cam, p0 = T0[:3, 2], T0[:3, 3]                        # plane normal + point, camera frame
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones_like(u, float)], -1)
    denom = rays @ n_cam
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.abs(denom) > 1e-6, float(n_cam @ p0) / denom, 0.0)
    z = np.where((z > 0) & np.isfinite(z), z, 0.0)
    depth = np.clip(np.rint(z / depth_scale), 0, 65535).astype(np.uint16)
    return color, depth


class SyntheticSource:
    """Rendered AprilTag scene for tests and dry runs without a D405. set_tags() moves the tags."""

    def __init__(self, tags=None, fps=30, intr=None, depth_scale=1e-4):
        self.color_intr = intr or Intrinsics(640.0, 640.0, 640.0, 360.0, 1280, 720, np.zeros(5))
        self.depth_intr = self.color_intr
        self.depth_scale = float(depth_scale)
        self.T_color_depth = np.eye(4)
        self.fps = float(fps)
        self.name = "synthetic"
        self._lock = threading.Lock()
        self._next = time.monotonic()
        self.set_tags(tags if tags is not None else
                      {7: (0.024, make_T(np.diag([1.0, -1.0, -1.0]), [0.01, -0.005, 0.15]))})

    def set_tags(self, tags):
        frame = render_tag_scene(self.color_intr, tags, self.depth_scale)
        with self._lock:
            self.tags, self._frame = dict(tags), frame

    def frames(self):
        self._next = max(self._next + 1.0 / self.fps, time.monotonic() - 1.0)
        dt = self._next - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        with self._lock:
            c, d = self._frame
        return c.copy(), d.copy()

    def close(self):
        pass


class FileSource:
    """A recorded frame looped at `fps`: colour image (png/jpg) + optional 16-bit depth png
    (same pixels, depth_scale metres per unit). For offline checks of the link + detector."""

    def __init__(self, color_path, depth_path=None, fps=15, intr=None, depth_scale=1e-4):
        import cv2  # noqa: WPS433
        c = cv2.imread(color_path, cv2.IMREAD_COLOR)
        if c is None:
            raise FileNotFoundError(color_path)
        d = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) if depth_path else np.zeros(c.shape[:2], np.uint16)
        if d is None or d.dtype != np.uint16 or d.shape != c.shape[:2]:
            raise ValueError(f"{depth_path}: need a 16-bit depth png of size {c.shape[1]}x{c.shape[0]}")
        h, w = c.shape[:2]
        self.color_intr = intr or Intrinsics(w * 0.5, w * 0.5, w / 2.0, h / 2.0, w, h, np.zeros(5))
        self.depth_intr, self.depth_scale, self.T_color_depth = self.color_intr, float(depth_scale), np.eye(4)
        self._c, self._d, self.fps, self.name = c, d, float(fps), f"file {os.path.basename(color_path)}"
        self._next = time.monotonic()

    def frames(self):
        self._next = max(self._next + 1.0 / self.fps, time.monotonic() - 1.0)
        dt = self._next - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        return self._c.copy(), self._d.copy()

    def close(self):
        pass


class LocalAdapter:
    """A raw source (synthetic / file / D405RawSource) as a D405Camera for the LOCAL CameraWorker:
    frames() aligns here. Lets local and distributed mode run on the same input for comparisons."""

    def __init__(self, source):
        self.src = source

    def intrinsics(self):
        return self.src.color_intr

    def frames(self):
        color, raw = self.src.frames()
        return color, vl.align_depth_to_color(raw, self.src.depth_scale, self.src.depth_intr,
                                              self.src.color_intr, self.src.T_color_depth)

    def close(self):
        self.src.close()


class RemotePlate:
    """Stands in for plate_vision.PlateDetector on the Jetson: FastSAM runs on the PC
    (tools/vision_pc.py --plate-model ...); plate_vision.observe() then calls
    camera.plate_snapshot() instead of outline()."""

    remote = True

    def outline(self, frame, roi):
        raise VisionUnavailable("distributed mode: the plate rim is detected on the PC (plate_snapshot)")


# ============================================================================ the worker
class RemoteCameraWorker:
    mode = "remote"

    def __init__(self, source, sizes: TagSizes, listen=("0.0.0.0", 5810), peer=None, fps=15.0,
                 color_enc="raw", jpeg_quality=95, timeout=1.5, plate_timeout=10.0, link_timeout=4.0,
                 stale_s=1.0, log=print):
        self.src, self.sizes, self.log = source, sizes, log
        self.listen, self.peer = (listen[0], int(listen[1])), peer
        self.send_fps, self.color_enc, self.jpeg_quality = float(fps), color_enc, int(jpeg_quality)
        self.timeout, self.plate_timeout, self.link_timeout, self.stale_s = timeout, plate_timeout, link_timeout, stale_s
        self.fresh_s = max(0.4, timeout)          # V key: a result frame this old is still "now"
        self.overlay = []
        self.sizes.intr = source.color_intr       # teleop reads detector.intr.fx
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._credit = threading.Event()
        # newest grab (one slot)
        self._raw = None                          # (gid, t_grab, color, depth_u16)
        self._gid = 0
        self.error = None
        # link state
        self._conn = None
        self.peer_addr = None
        self.pc_caps = {}
        self._last_rx = 0.0
        self._sent = {}                           # fid -> (t_grab, color, plate_req or None, t_sent)
        self._last_sent_gid = 0
        self._outstanding = None                  # fid sent, result not yet back
        # results
        self._res = None                          # (fid, t_grab, tags, t_recv)
        self._res_seq = 0
        self._plate_req = None                    # dict(req, roi, after)
        self._plate_ans = {}                      # req -> answer dict
        self._req_n = 0
        self.n_sent = self.n_stale = self.n_conn = 0
        self.pc_ms = []
        self._last_complaint = 0.0
        self.last_failure = ""
        self.stats = LatencyStats()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(self.listen)
        self._srv.listen(1)
        self._srv.settimeout(0.5)
        self.port = self._srv.getsockname()[1]
        self.log(f"[vision] distributed: {source.name} frames → PC, listening on {self.listen[0]}:{self.port}"
                 + (f" (only {peer})" if peer else "")
                 + f", ≤{self.send_fps:g} fps, colour {color_enc}" + (f" q{jpeg_quality}" if color_enc == "jpeg" else "")
                 + " + raw Z16 depth")
        self._threads = [threading.Thread(target=self._grab_loop, daemon=True, name="vision-grab"),
                         threading.Thread(target=self._serve_loop, daemon=True, name="vision-serve")]
        for t in self._threads:
            t.start()

    # ---------------------------------------------------------------- consumer side (any thread)
    @property
    def intrinsics(self):
        return self.src.color_intr

    def detect(self, timeout=None):
        """Detections from a frame grabbed AFTER this call, computed on the PC. NoView (empty,
        .reason; also printed) when no such result arrives within `timeout`."""
        timeout = self.timeout if timeout is None else timeout
        t0 = time.monotonic()
        with self._cv:
            ok = self._cv.wait_for(lambda: (self._res is not None and self._res[1] >= t0) or self._stop.is_set(),
                                   timeout)
            if ok and self._res is not None and self._res[1] >= t0:
                return dict(self._res[2])
        msg = f"no PC result for a frame grabbed after the request within {timeout:.1f} s — {self._why()}"
        self._fail(msg)
        return NoView(msg)

    def latest(self):
        with self._lock:
            if self._res is None or time.monotonic() - self._res[1] > self.stale_s:
                return {}
            return dict(self._res[2])

    def latest_frame(self):
        """(colour, None, tags, t_grab) of the newest frame the PC answered: tags and image are ONE frame.
        (No aligned depth here — the depth guard uses latest_cloud_cam().)"""
        with self._lock:
            if self._res is None:
                return None, None, {}, 0.0
            fid, t_grab, tags, _ = self._res
            sent = self._sent.get(fid)
            return (sent[1] if sent else None), None, dict(tags), t_grab

    def latest_cloud_cam(self, stride=6, z_min=0.07, z_max=0.6):
        """Newest RAW depth frame (grabbed here, no network) as Nx3 points in the COLOUR camera frame."""
        with self._lock:
            raw = self._raw
        if raw is None:
            return None, 0.0
        depth_m = raw[3].astype(np.float32) * np.float32(self.src.depth_scale)
        pts, _ = vl.deproject(depth_m, self.src.depth_intr, stride, z_min, z_max)
        return vl.transform(pts, self.src.T_color_depth), raw[1]

    def health(self):
        now = time.monotonic()
        with self._lock:
            raw, res, conn = self._raw, self._res, self._conn
        if raw is None or now - raw[1] > 1.0:
            return False, ("D405: no frame yet" if raw is None else f"D405: no frame for {now - raw[1]:.1f} s") + (
                f" ({self.error})" if self.error else "")
        if conn is None:
            return False, f"vision PC not connected (Jetson waits on {self.listen[0]}:{self.port}; start tools/vision_pc.py)"
        if res is None or now - res[3] > self.stale_s:
            return False, ("no result from the vision PC yet" if res is None else
                           f"vision PC answers stale: last result {now - res[3]:.1f} s ago")
        return True, ""

    def plate_snapshot(self, roi, after=0.0, timeout=None):
        """Tags + plate rim quad from ONE frame grabbed after `after` (Jetson clock).
        Raises VisionUnavailable (link / timeout) or plate_vision.PlateError (PC rejected the rim)."""
        timeout = self.plate_timeout if timeout is None else timeout
        if self._conn is None:
            raise VisionUnavailable(self._why())
        if not self.pc_caps.get("plate"):
            raise VisionUnavailable("the vision PC runs without --plate-model (start tools/vision_pc.py --plate-model ...)")
        with self._cv:
            self._req_n += 1
            req = self._req_n
            self._plate_req = dict(req=req, roi=[int(v) for v in roi], after=float(after))
            ok = self._cv.wait_for(lambda: req in self._plate_ans or self._stop.is_set(), timeout)
            ans = self._plate_ans.pop(req, None)
            if self._plate_req is not None and self._plate_req["req"] == req:
                self._plate_req = None
        if not ok or ans is None:
            raise VisionUnavailable(f"no plate answer within {timeout:.1f} s — {self._why()}")
        if ans["t_grab"] <= after:                # cannot happen by construction; refuse anyway
            raise VisionUnavailable("plate answer is from a frame grabbed before the arm stopped")
        if ans.get("error"):
            from plate_vision import PlateError  # noqa: WPS433
            raise PlateError(ans["error"])
        return ans["tags"], np.asarray(ans["quad"], float), ans["t_grab"], ans["fid"]

    def stats_line(self):
        pc = np.asarray(self.pc_ms[-200:], float)
        return (self.stats.line(f"vision (PC {self.peer_addr or '-'})")
                + f"; {self.n_sent} frames sent, {self.n_stale} stale results dropped, {self.n_conn} connection(s)"
                + (f"; PC processing {pc.mean():.0f} ms mean" if pc.size else ""))

    def close(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._drop("closing")
        try:
            self._srv.close()
        except OSError:
            pass
        for t in self._threads:
            t.join(timeout=2.0)
        try:
            self.src.close()
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------- helpers
    def _why(self):
        ok, why = self.health()
        return why if not ok else "PC busy / slower than the timeout"

    def _fail(self, msg):
        self.last_failure = msg
        now = time.monotonic()
        if now - self._last_complaint > 1.0:
            self._last_complaint = now
            self.log(f"[vision] {msg}")

    def _drop(self, why):
        with self._lock:
            conn, self._conn = self._conn, None
            self._outstanding = None
            self._credit.clear()
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
            if not self._stop.is_set():
                self.log(f"[vision] PC link closed: {why}")
        with self._cv:
            self._cv.notify_all()

    # ---------------------------------------------------------------- threads
    def _grab_loop(self):
        while not self._stop.is_set():
            try:
                color, depth = self.src.frames()
            except Exception as e:  # noqa: BLE001
                self.error = e
                time.sleep(0.05)
                continue
            t = time.monotonic()
            self.stats.grabbed(t)
            with self._cv:
                self._gid += 1
                self._raw = (self._gid, t, color, depth)
                self._cv.notify_all()

    def _config(self):
        s = self.src
        return dict(type="config", proto=vl.PROTO, color_intr=vl.intr_to_dict(s.color_intr),
                    depth_intr=vl.intr_to_dict(s.depth_intr), depth_scale=s.depth_scale,
                    T_color_depth=np.asarray(s.T_color_depth, float).tolist(),
                    tag_sizes=self.sizes.size_map(),
                    resolved={str(k): v for k, v in self.sizes.resolved.items()},
                    source=s.name, color_enc=self.color_enc)

    def _serve_loop(self):
        while not self._stop.is_set():
            try:
                conn, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self.peer and addr[0] != self.peer:
                self.log(f"[vision] refused a connection from {addr[0]} (--vision-peer {self.peer})")
                conn.close()
                continue
            vl.tune(conn, self.link_timeout)
            conn.settimeout(None)
            # a send stuck on a dead link gives up after link_timeout (the reader keeps blocking recv)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO,
                            struct.pack("ll", int(self.link_timeout), int((self.link_timeout % 1) * 1e6)))
            with self._lock:
                self._conn, self.peer_addr, self.pc_caps = conn, addr[0], {}
                self._sent.clear()
                self._outstanding = None
                self._last_rx = time.monotonic()
                self._credit.clear()
            self.n_conn += 1
            self.log(f"[vision] PC connected from {addr[0]}:{addr[1]}")
            try:
                vl.send_msg(conn, self._config())
            except OSError as e:
                self._drop(f"config send failed ({e})")
                continue
            rd = threading.Thread(target=self._read_loop, args=(conn,), daemon=True, name="vision-read")
            rd.start()
            self._send_loop(conn)
            rd.join(timeout=1.0)

    def _send_loop(self, conn):
        t_last_send = 0.0
        while not self._stop.is_set() and self._conn is conn:
            if not self._credit.wait(0.1):
                if self._idle_too_long():
                    self._drop(f"no message from the PC for {time.monotonic() - self._last_rx:.1f} s")
                    return
                continue
            wait = t_last_send + 1.0 / self.send_fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            with self._cv:                        # newest frame not sent yet
                if not self._cv.wait_for(lambda: (self._raw is not None and self._raw[0] > self._last_sent_gid)
                                         or self._stop.is_set(), 0.5):
                    continue
                if self._stop.is_set():
                    return
                gid, t_grab, color, depth = self._raw
                pr = self._plate_req
                plate = dict(req=pr["req"], roi=pr["roi"]) if (pr and t_grab > pr["after"]) else None
                overlay = [str(x) for x in list(self.overlay)[:8]]
            hdr, cbytes = vl.encode_color(color, self.color_enc, self.jpeg_quality)
            depth = np.ascontiguousarray(depth, np.uint16)
            hdr.update(type="frame", id=gid, t_grab=t_grab, color_len=len(memoryview(cbytes).cast("B")),
                       depth_shape=list(depth.shape), overlay=overlay, plate=plate)
            self._credit.clear()
            with self._lock:
                self._sent[gid] = (t_grab, color, plate, time.monotonic())
                for k in [k for k in self._sent if k < gid - 4]:
                    del self._sent[k]
                self._outstanding = gid
                self._last_sent_gid = gid
            try:
                vl.send_msg(conn, hdr, [cbytes, depth])
            except OSError as e:
                self._drop(f"send failed ({e})")
                return
            t_last_send = time.monotonic()
            self.n_sent += 1

    def _idle_too_long(self):
        with self._lock:
            out = self._sent.get(self._outstanding) if self._outstanding else None
        limit = self.link_timeout + (self.plate_timeout if out and out[2] else 0.0)
        return time.monotonic() - self._last_rx > limit

    def _read_loop(self, conn):
        try:
            while not self._stop.is_set() and self._conn is conn:
                hdr, _ = vl.recv_msg(conn)
                self._last_rx = time.monotonic()
                kind = hdr.get("type")
                if kind == "ready":
                    self._credit.set()
                elif kind == "hello":
                    self.pc_caps = dict(hdr)
                    self.log(f"[vision] PC: {hdr.get('host', '?')}, plate model "
                             + (f"{hdr.get('plate_model')} on {hdr.get('plate_device')}" if hdr.get("plate") else "none"))
                elif kind == "result":
                    self._on_result(hdr)
        except (OSError, ValueError, vl.LinkClosed) as e:
            if self._conn is conn:
                self._drop(str(e) or e.__class__.__name__)

    def _on_result(self, hdr):
        now = time.monotonic()
        fid = int(hdr["id"])
        with self._cv:
            sent = self._sent.get(fid)
            if self._outstanding == fid:
                self._outstanding = None
            if sent is None or abs(sent[0] - float(hdr["t_grab"])) > 1e-9 or (self._res and fid <= self._res[0]):
                self.n_stale += 1                 # unknown / reordered / older than what we have
                return
            tags = vl.detections_from_wire(hdr.get("tags", []))
            for k, v in (hdr.get("resolved") or {}).items():
                if int(k) not in self.sizes.sizes:
                    self.sizes.resolved[int(k)] = float(v)
            self._res = (fid, sent[0], tags, now)
            self._res_seq += 1
            pl = hdr.get("plate")
            pending = self._plate_req
            if pl and sent[2] and pending and int(pl.get("req", -1)) == sent[2]["req"] == pending["req"]:
                self._plate_ans[pending["req"]] = dict(fid=fid, t_grab=sent[0], tags=dict(tags),
                                                       quad=pl.get("quad"), error=pl.get("error"))
                self._plate_req = None                # answers to requests that already timed out are dropped
            self._cv.notify_all()
        self.stats.done(sent[0], now)
        if hdr.get("ms"):
            self.pc_ms.append(float(hdr["ms"].get("total", 0.0)))
            if len(self.pc_ms) > 1000:
                del self.pc_ms[:500]


# ============================================================================ factory
def make_source(spec, fps=30, size=(1280, 720)):
    """'d405' | 'synthetic' | path to a colour png[,depth png]"""
    if spec in (None, "", "d405"):
        return D405RawSource(size[0], size[1], fps)
    if spec == "synthetic":
        return SyntheticSource(fps=fps)
    color, _, depth = str(spec).partition(",")
    return FileSource(color, depth or None, fps=fps)


def open_remote_camera(listen, tag_size_map, source="d405", peer=None, fps=15.0, color_enc="raw",
                       jpeg_quality=95, timeout=1.5, plate_timeout=10.0, camera_fps=30, log=print):
    host, port = vl.parse_hostport(listen)
    if host == "0.0.0.0" and not peer:
        log("[vision] WARNING: listening on every interface — the PC's results move the arm. "
            "Bind to the direct-link address (e.g. --vision-listen 192.168.50.2:5810) or set --vision-peer.")
    src = make_source(source, camera_fps)
    sizes = TagSizes(tag_size_map)
    try:
        return RemoteCameraWorker(src, sizes, (host, port), peer=peer, fps=fps, color_enc=color_enc,
                                  jpeg_quality=jpeg_quality, timeout=timeout, plate_timeout=plate_timeout, log=log), sizes
    except OSError as e:
        src.close()
        raise SystemExit(f"[vision] cannot listen on {host}:{port}: {e} — is the direct-link address configured "
                         f"on this Jetson (ip -br addr)? Is another teleop still running?") from e


__all__ = ["RemoteCameraWorker", "RemotePlate", "LocalAdapter", "VisionUnavailable", "D405RawSource", "SyntheticSource",
           "FileSource", "render_tag_scene", "open_remote_camera", "make_source"]
