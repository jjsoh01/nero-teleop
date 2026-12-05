#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Intel RealSense D405 on the tool + AprilTag (36h11) pose detection.

    cam = D405Camera()                      # pyrealsense2
    det = TagDetector(cam.intrinsics(), tag_size_m=0.03)
    color, depth = cam.frames()
    tags = det.detect(color, depth)         # {id: Detection(T_cam_tag, err_px, center_px)}

Camera frame = OpenCV: x right, y down, z forward (out of the lens).
Tag frame    = tag center, x right / y up on the printed tag, z toward the
               camera (solvePnP IPPE_SQUARE with the corner order below).
T_cam_tag    = 4x4 pose of the tag in the camera frame.

The D405 is a short-range stereo camera (≈7-50 cm). Its depth is used only to
refine the tag distance (median depth over the tag centre); pose comes from
the corners. Print tags at 20-40 mm for a working distance of 10-25 cm.

FakeCamera simulates detections from the TRUE tool pose for offline tests.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import time

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_SRC, "teleop") not in sys.path:
    sys.path.insert(0, os.path.join(_SRC, "teleop"))
from nero_stream import make_T, inv_T  # noqa: E402


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray = None

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


class NoView(dict):
    """What detect() returns when there is NO fresh camera data (D405 stalled, PC link down,
    result timed out). Empty like 'no tags in view', so old callers keep working, but
    `unavailable` lets a vision-guided move stop instead of carrying on blind."""
    unavailable = True

    def __init__(self, reason=""):
        super().__init__()
        self.reason = reason


def unavailable(tags):
    """'' if `tags` is real camera data (possibly empty), else the reason there is none."""
    return getattr(tags, "reason", "") or ("no camera data" if getattr(tags, "unavailable", False) else "")


@dataclass
class Detection:
    tag_id: int
    T_cam_tag: np.ndarray
    reproj_err_px: float
    center_px: tuple
    depth_m: float | None = None
    tag_px: float = 0.0                 # mean edge length of the detected square in the image [px]


# ----------------------------------------------------------------------------
class D405Camera:
    """pyrealsense2 wrapper: color at width x height (default 1280x720 @ 30 fps),
    depth at depth_size (default: same as color — the D405 derives color from the
    stereo imager and refuses mixed resolutions, e.g. 1280x720 + 848x480 gives
    "Couldn't resolve requests"), depth aligned to the color frame, so frames()
    returns both at the COLOR resolution and intrinsics() is the color stream's."""

    def __init__(self, width=1280, height=720, fps=30, serial=None, depth_size=None, align=True):
        """align=False (distributed mode, Jetson side): no rs.align on this computer —
        frames_raw() returns the colour image and the RAW Z16 depth, and
        depth_intrinsics() / T_color_depth / depth_scale describe how to align it elsewhere."""
        import pyrealsense2 as rs  # noqa: WPS433
        self.rs = rs
        self.do_align = bool(align)
        self.pipe = rs.pipeline()
        depth_size = (int(width), int(height)) if depth_size is None else (int(depth_size[0]), int(depth_size[1]))
        tries = [depth_size] + ([(int(width), int(height))] if depth_size != (int(width), int(height)) else [])
        last = None
        for dsz in tries:
            cfg = rs.config()
            if serial:
                cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, int(width), int(height), rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, dsz[0], dsz[1], rs.format.z16, fps)
            try:
                self.profile = self.pipe.start(cfg)
                if dsz != depth_size:
                    print(f"[d405] depth {depth_size[0]}x{depth_size[1]} not available with color {width}x{height} — "
                          f"using depth {dsz[0]}x{dsz[1]}")
                break
            except RuntimeError as e:
                last = e
        else:
            hint = ("Another process has the camera open (an earlier teleop, plate_check, tag_check or realsense-viewer) "
                    "— close it first." if "busy" in str(last).lower() else self._usb_hint(rs, serial))
            raise RuntimeError(f"D405: no working color {width}x{height} + depth combination ({last}). {hint}")
        self.depth_size = dsz
        self.align = rs.align(rs.stream.color) if self.do_align else None
        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        cprof = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        dprof = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intr = cprof.get_intrinsics()
        self._intr = Intrinsics(intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height,
                                np.asarray(intr.coeffs, float))
        di = dprof.get_intrinsics()
        self._dintr = Intrinsics(di.fx, di.fy, di.ppx, di.ppy, di.width, di.height, np.asarray(di.coeffs, float))
        self.distortion_models = (str(intr.model), str(di.model))
        ex = dprof.get_extrinsics_to(cprof)        # depth → colour; rs rotation is column-major
        self.T_color_depth = make_T(np.asarray(ex.rotation, float).reshape(3, 3).T, np.asarray(ex.translation, float))
        try:
            for _ in range(10):             # let exposure settle
                self.pipe.wait_for_frames()
        except RuntimeError as e:           # "Frame didn't arrive": the D405 is stuck after an unclean stop
            print(f"[d405] {e} — hardware reset and one retry")
            dev = self.profile.get_device()
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
            dev.hardware_reset()
            time.sleep(4.0)
            self.profile = self.pipe.start(cfg)
            for _ in range(10):
                self.pipe.wait_for_frames()

    @staticmethod
    def _usb_hint(rs, serial=None):
        """Why a stream request can fail: no camera, or a USB 2 link (480 Mbit/s cannot carry 1280x720 colour + depth)."""
        devs = [d for d in rs.context().query_devices()
                if not serial or d.get_info(rs.camera_info.serial_number) == serial]
        if not devs:
            return "No RealSense device on USB at all — cable unplugged?"
        usb = devs[0].get_info(rs.camera_info.usb_type_descriptor)
        if usb.startswith("2"):
            return (f"The D405 is on a USB {usb} link (480 Mbit/s): plug it into a USB 3 port (blue) with the "
                    f"USB 3 cable, then start again.")
        return f"(USB {usb} link — try unplugging/replugging the camera)"

    def intrinsics(self):
        return self._intr

    def depth_intrinsics(self):
        return self._dintr

    def frames(self, timeout_ms=1000):
        if self.align is None:
            raise RuntimeError("D405Camera(align=False): use frames_raw()")
        fs = self.align.process(self.pipe.wait_for_frames(timeout_ms))
        color = np.asanyarray(fs.get_color_frame().get_data())
        depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
        return color, depth

    def frames_raw(self, timeout_ms=1000):
        """(colour BGR8, depth Z16 uint16 in the DEPTH stream's own pixels) — copies, no alignment."""
        fs = self.pipe.wait_for_frames(timeout_ms)
        color = np.array(fs.get_color_frame().get_data(), copy=True)
        depth = np.array(fs.get_depth_frame().get_data(), copy=True)
        return color, depth

    def close(self):
        self.pipe.stop()


# ----------------------------------------------------------------------------
BLACK_MODULES = 8          # 36h11: 6 data + 1 black border cell on each side = the detected square


def black_edge_from_overall(overall_m, quiet_modules=1):
    """Edge of the BLACK square from the overall printed size (white quiet zone included)."""
    return float(overall_m) * BLACK_MODULES / (BLACK_MODULES + 2 * quiet_modules)


def parse_candidates(black_list=None, overall_list=None, quiet_modules=1):
    """'24,32' (black mm) and/or '30,40' (overall mm) → sorted list of metres."""
    out = set()
    for spec, conv in ((black_list, lambda v: v), (overall_list, lambda v: black_edge_from_overall(v, quiet_modules))):
        if spec:
            for item in str(spec).replace(";", ",").split(","):
                if item.strip():
                    out.add(round(conv(float(item)) * 1e-3, 6))
    return sorted(out)


def parse_tag_sizes(black_spec=None, overall_spec=None, quiet_modules=1):
    """'12:24.2,13:30' (black edge, mm) and/or '12:30.2' (overall, mm) → {id: metres}."""
    out = {}
    for spec, conv in ((black_spec, lambda v: v), (overall_spec, lambda v: black_edge_from_overall(v, quiet_modules))):
        if not spec:
            continue
        for item in str(spec).replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            tid, mm = item.split(":")
            out[int(tid)] = conv(float(mm)) * 1e-3
    return out


class TagSizes:
    """Which physical size each tag id has (no OpenCV needed).

    tag_size_m: edge of the black square [m] for every tag, or a dict
    {id: size, "default": size, "candidates": [sizes]}. With "candidates" (e.g.
    [0.024, 0.032] for the 30 mm and 40 mm overall prints) the physical size of
    each tag is identified from the stereo depth (PnP distance scales with the
    assumed size, the stereo distance does not) and remembered per id; explicit
    {id: size} entries always win.
    """

    def __init__(self, tag_size_m, default_m=None):
        self.candidates = []
        if isinstance(tag_size_m, dict):
            self.sizes = {int(k): float(v) for k, v in tag_size_m.items() if str(k).lstrip("-").isdigit()}
            self.size = float(default_m if default_m is not None else tag_size_m.get("default", 0.03))
            self.candidates = sorted(float(c) for c in (tag_size_m.get("candidates") or []))
        else:
            self.sizes = {}
            self.size = float(tag_size_m)
        self.resolved = {}            # id -> size chosen from the candidates
        self._votes = {}              # id -> {size: count}

    def size_map(self):
        """The tag_size_m dict this object was built from (sent to the PC in distributed mode)."""
        return dict({str(k): v for k, v in self.sizes.items()}, default=self.size, candidates=list(self.candidates))

    def seed_resolved(self, resolved, weight=5):
        """Start from sizes identified earlier (e.g. by a previous vision process)."""
        for k, v in (resolved or {}).items():
            tid, v = int(k), float(v)
            if tid not in self.sizes and (not self.candidates or v in self.candidates):
                self.resolved[tid] = v
                self._votes.setdefault(tid, {})[v] = weight

    def size_for(self, tag_id):
        tid = int(tag_id)
        if tid in self.sizes:
            return self.sizes[tid]
        if tid in self.resolved:
            return self.resolved[tid]
        return self.size

    def size_known(self, tag_id):
        """Explicit or identified size, None while a candidates-mode tag is still unidentified."""
        tid = int(tag_id)
        if tid in self.sizes:
            return self.sizes[tid]
        if self.candidates:
            return self.resolved.get(tid)
        return self.size

    def _identify(self, tid, size_assumed, z_pnp, d_stereo):
        """Vote for the candidate size that makes the PnP distance match the stereo distance."""
        if not self.candidates or tid in self.sizes or d_stereo is None or z_pnp <= 1e-3:
            return
        est = size_assumed * d_stereo / z_pnp
        best = min(self.candidates, key=lambda c: abs(c - est))
        if abs(best - est) / best > 0.2:
            return                                       # too far from every candidate: ignore this frame
        v = self._votes.setdefault(tid, {})
        v[best] = v.get(best, 0) + 1
        self.resolved[tid] = max(v, key=v.get)

    def describe(self):
        per = ", ".join(f"id {k}: {v*1e3:.1f} mm" for k, v in sorted(self.sizes.items()))
        res = ", ".join(f"id {k}≈{v*1e3:.0f}" for k, v in sorted(self.resolved.items()))
        out = f"default {self.size*1e3:.1f} mm" + (f"; {per}" if per else "")
        if self.candidates:
            out += f"; auto from depth among {[round(c*1e3) for c in self.candidates]} mm" + (f" ({res})" if res else "")
        return out


class TagDetector(TagSizes):
    """AprilTag 36h11 via OpenCV's aruco module (opencv-contrib-python >= 4.7).
    Tag sizes: see TagSizes."""

    def __init__(self, intr: Intrinsics, tag_size_m, family="DICT_APRILTAG_36h11", default_m=None):
        import cv2  # noqa: WPS433
        super().__init__(tag_size_m, default_m)
        self.cv2 = cv2
        self.intr = intr
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, family))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        # small tags (15 mm → 60-150 px): finer adaptive threshold windows and a low perimeter floor
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 4
        params.minMarkerPerimeterRate = 0.01
        params.polygonalApproxAccuracyRate = 0.05
        self.det = cv2.aruco.ArucoDetector(dictionary, params)
        self._obj_cache = {}

    def _obj(self, size):
        # corner order from detectMarkers: TL, TR, BR, BL (tag x right, y up)
        if size not in self._obj_cache:
            s = size / 2
            self._obj_cache[size] = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
        return self._obj_cache[size]

    @property
    def obj(self):
        return self._obj(self.size)

    def detect(self, color, depth=None):
        cv2 = self.cv2
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY) if color.ndim == 3 else color
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is None:
            return out
        K = self.intr.K
        dist = self.intr.dist if self.intr.dist is not None else np.zeros(5)
        for c, tid in zip(corners, ids.ravel()):
            img = c.reshape(4, 2).astype(np.float32)
            size_assumed = self.size_for(int(tid))
            obj = self._obj(size_assumed)
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img) ** 2, axis=1))))
            R, _ = cv2.Rodrigues(rvec)
            T = make_T(R, tvec.ravel())
            center = img.mean(axis=0)
            d = None
            if depth is not None:
                u, v = int(round(center[0])), int(round(center[1]))
                patch = depth[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4]
                patch = patch[(patch > 0.03) & (patch < 1.0)]
                if patch.size >= 5:
                    d = float(np.median(patch))
                    # which physical size is this tag? (PnP distance ∝ assumed size; stereo distance is not)
                    self._identify(int(tid), size_assumed, float(T[2, 3]), d)
                    size_now = self.size_for(int(tid))
                    if size_now != size_assumed and T[2, 3] > 1e-3:
                        T[:3, 3] *= size_now / size_assumed        # IPPE translation scales with the object size
                    # scale the PnP translation so its z matches the stereo depth
                    if T[2, 3] > 1e-3 and abs(d - T[2, 3]) < 0.03:
                        T[:3, 3] *= d / T[2, 3]
            edge = float(np.mean(np.linalg.norm(img - np.roll(img, -1, axis=0), axis=1)))
            out[int(tid)] = Detection(int(tid), T, err, (float(center[0]), float(center[1])), d, edge)
        return out


# ----------------------------------------------------------------------------
class LatencyStats:
    """Rolling frame statistics, all on ONE computer's monotonic clock:
    grab rate, processed rate, and grab → result latency (ms)."""

    def __init__(self, window=200):
        import collections  # noqa: WPS433
        self.lat = collections.deque(maxlen=window)
        self.t_grab = collections.deque(maxlen=window)
        self.t_done = collections.deque(maxlen=window)
        self.n_grab = self.n_done = 0

    def grabbed(self, t):
        self.t_grab.append(t)
        self.n_grab += 1

    def done(self, t_grab, t_now):
        self.lat.append((t_now - t_grab) * 1e3)
        self.t_done.append(t_now)
        self.n_done += 1

    @staticmethod
    def _rate(ts):
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0

    def summary(self):
        lat = np.asarray(self.lat, float)
        return dict(grab_fps=self._rate(self.t_grab), result_fps=self._rate(self.t_done),
                    lat_ms_mean=float(lat.mean()) if lat.size else float("nan"),
                    lat_ms_p95=float(np.percentile(lat, 95)) if lat.size else float("nan"),
                    lat_ms_max=float(lat.max()) if lat.size else float("nan"),
                    n_grab=self.n_grab, n_done=self.n_done)

    def line(self, label="camera"):
        s = self.summary()
        return (f"{label}: grab {s['grab_fps']:.1f} fps, results {s['result_fps']:.1f} fps, "
                f"grab→result {s['lat_ms_mean']:.0f} ms mean / {s['lat_ms_p95']:.0f} p95 / {s['lat_ms_max']:.0f} max "
                f"({s['n_done']}/{s['n_grab']} frames processed)")


def draw_tags(color, tags, intr, size_for, rotate=0, lines=(), scale=1.0, cv2=None):
    """Colour frame with tag outlines, ids, distance and the text lines (top band)."""
    if cv2 is None:
        import cv2  # noqa: WPS433
    img = color.copy()
    K, dist = intr.K, (intr.dist if intr.dist is not None else np.zeros(5))
    h, w = img.shape[:2]
    rotate = int(rotate) % 360
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate)

    def px(x, y):                               # original pixel -> pixel after the display rotation
        if rotate == 90:
            return h - 1 - y, x
        if rotate == 180:
            return w - 1 - x, h - 1 - y
        if rotate == 270:
            return y, w - 1 - x
        return x, y

    labels = []
    for tid, d in tags.items():
        s = size_for(tid) / 2
        R, t = d.T_cam_tag[:3, :3], d.T_cam_tag[:3, 3]
        rvec, _ = cv2.Rodrigues(R)
        corners = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
        pts, _ = cv2.projectPoints(corners, rvec, t, K, dist)
        pts = pts.reshape(4, 2).astype(int)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        axes = np.array([[0, 0, 0], [s, 0, 0], [0, s, 0], [0, 0, -s]], np.float32)
        ap, _ = cv2.projectPoints(axes, rvec, t, K, dist)
        ap = ap.reshape(4, 2).astype(int)
        for i, col in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
            cv2.line(img, tuple(ap[0]), tuple(ap[i]), col, 2)
        labels.append((px(int(d.center_px[0]), int(d.center_px[1])),
                       f"id {tid}  {np.linalg.norm(t)*1e3:.0f} mm  {d.tag_px:.0f}px  {d.reproj_err_px:.2f}px"))
    if rot is not None:                         # outlines/axes rotate with the picture; text is drawn after
        img = cv2.rotate(img, rot)
    for (cx, cy), label in labels:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x0, y0 = cx + 12, cy - 12
        cv2.rectangle(img, (x0 - 4, y0 - th - 4), (x0 + tw + 4, y0 + 5), (40, 40, 40), -1)
        cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    lines = list(lines)
    band = img[0:8 + 22 * len(lines), :]
    band[:] = (band * 0.35).astype(np.uint8)                     # dark strip behind the text
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    return img


class CameraWorker:
    """Owns the D405 in a background thread: grabs frames, detects tags, and
    (optionally) shows a live window with the detections drawn.

        worker = CameraWorker(cam, detector, view=True)
        tags = worker.detect()          # blocks for the NEXT fresh frame -> {id: Detection}
        worker.overlay = ["st_01: 1.2 mm / 0.3 deg"]   # extra text lines in the window
        worker.close()

    One thread does all camera + GUI work, so pyrealsense2 and cv2.imshow are
    never called from two threads. detect() has the same contract as
    FakeCamera.detect(), so the teleop / align code does not care which it gets.
    vision_remote.RemoteCameraWorker is the distributed (Jetson + PC) twin."""

    mode = "local"
    fresh_s = 0.4                               # a frame older than this is not "the current view"

    def __init__(self, cam, detector, view=False, window="D405 tags", scale=1.0, rotate=0):
        import threading  # noqa: WPS433
        self.cam, self.det, self.view, self.window, self.scale = cam, detector, view, window, scale
        self.rotate = int(rotate) % 360          # display only: 0/90/180/270 (camera mounted upside down etc.)
        self.overlay = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._seq = 0
        self._tags = {}
        self._frame = None
        self._depth = None
        self._t_frame = 0.0
        self.fps = 0.0
        self.error = None
        self.stats = LatencyStats()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    # -- consumer side ---------------------------------------------------------
    def detect(self, timeout=1.0):
        """Detections from the next frame grabbed after this call (fresh, not cached)."""
        with self._cv:
            seq0 = self._seq
            if not self._cv.wait_for(lambda: self._seq != seq0 or self._stop.is_set(), timeout) or self._seq == seq0:
                return NoView(f"no new D405 frame within {timeout:.1f} s" + (f" ({self.error})" if self.error else ""))
            return dict(self._tags)

    def latest(self):
        with self._lock:
            return dict(self._tags)

    def latest_frame(self):
        """(color, depth[m] float32, tags, t_monotonic) of the newest frame — for the depth guard."""
        with self._lock:
            return self._frame, self._depth, dict(self._tags), self._t_frame

    def health(self):
        """(ok, why): is there a recent frame to base an automatic move on?"""
        with self._lock:
            t = self._t_frame
        age = time.monotonic() - t if t else float("inf")
        if age > 1.0:
            return False, (f"no D405 frame for {age:.1f} s" if t else "no D405 frame yet") + (
                f" ({self.error})" if self.error else "")
        return True, ""

    def stats_line(self):
        return self.stats.line("camera (local)")

    @property
    def intrinsics(self):
        return self.det.intr

    def close(self):
        self._stop.set()
        self._th.join(timeout=2.0)
        try:
            self.cam.close()
        except Exception:  # noqa: BLE001
            pass
        if self.view:
            try:
                import cv2  # noqa: WPS433
                cv2.destroyWindow(self.window)
            except Exception:  # noqa: BLE001
                pass

    # -- worker thread -------------------------------------------------------------
    def _run(self):
        import time as _t  # noqa: WPS433
        cv2 = None
        if self.view:
            import cv2  # noqa: WPS433
            cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        t_last, n = _t.monotonic(), 0
        while not self._stop.is_set():
            try:
                color, depth = self.cam.frames()
                t_grab = _t.monotonic()
                self.stats.grabbed(t_grab)
                tags = self.det.detect(color, depth)
            except Exception as e:  # noqa: BLE001
                self.error = e
                _t.sleep(0.05)
                continue
            with self._cv:
                self._tags, self._frame, self._depth, self._seq = tags, color, depth, self._seq + 1
                self._t_frame = t_grab
                self._cv.notify_all()
            self.stats.done(t_grab, _t.monotonic())
            n += 1
            if _t.monotonic() - t_last > 1.0:
                self.fps, n, t_last = n / (_t.monotonic() - t_last), 0, _t.monotonic()
            if self.view:
                try:
                    cv2.imshow(self.window, self.draw(color, tags, cv2))
                    cv2.waitKey(1)
                except Exception as e:  # noqa: BLE001  (no display)
                    self.error = e
                    self.view = False

    def draw(self, color, tags, cv2=None):
        """Colour frame with tag outlines, ids, distance and the overlay text."""
        lines = [f"{self.fps:.0f} fps  tags: {', '.join(str(k) for k in sorted(tags)) or 'none'}"] + list(self.overlay)
        return draw_tags(color, tags, self.det.intr, self.det.size_for, self.rotate, lines, self.scale, cv2)


# ----------------------------------------------------------------------------
class FakeCamera:
    """Synthesises T_cam_tag from the TRUE tool pose for tests. Tags outside a
    cone of `fov_deg` or a range window are 'not seen'."""

    def __init__(self, get_T_base_tool, T_tool_cam, tags: dict, noise_mm=0.3, noise_deg=0.1,
                 fov_deg=60.0, z_range=(0.06, 0.5), seed=0):
        self.get_T_base_tool = get_T_base_tool
        self.T_cam_tool = inv_T(np.asarray(T_tool_cam, float))
        self.tags = {int(k): np.asarray(v, float) for k, v in tags.items()}   # id -> T_base_tag
        self.noise_mm, self.noise_deg, self.fov, self.z_range = noise_mm, noise_deg, fov_deg, z_range
        self.rng = np.random.default_rng(seed)

    def detect(self):
        from nero_stream import exp_rot  # noqa: WPS433
        T_base_tool = self.get_T_base_tool()
        T_cam_base = self.T_cam_tool @ inv_T(T_base_tool)
        out = {}
        for tid, T_base_tag in self.tags.items():
            T = T_cam_base @ T_base_tag
            z = T[2, 3]
            if not (self.z_range[0] < z < self.z_range[1]):
                continue
            ang = math.degrees(math.atan2(math.hypot(T[0, 3], T[1, 3]), z))
            if ang > self.fov / 2:
                continue
            T = T.copy()
            T[:3, 3] += self.rng.normal(0, self.noise_mm * 1e-3, 3)
            T[:3, :3] = exp_rot(self.rng.normal(0, math.radians(self.noise_deg), 3)) @ T[:3, :3]
            out[tid] = Detection(tid, T, 0.2, (0.0, 0.0), float(z))
        return out
