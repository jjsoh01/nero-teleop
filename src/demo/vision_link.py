#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wire format and helpers shared by the Jetson (vision_remote.py) and the PC (vision_node.py).

One TCP connection, Jetson listens, the PC connects. Every message is

    b"NRV1" | uint32 header length | uint32 payload length | JSON header | payload

Jetson → PC
    config  intrinsics (colour + depth), depth→colour extrinsics, depth scale,
            tag sizes from the Jetson's nero_setup.json (single source of truth)
    frame   {id, t_grab, color_enc, ...} + colour bytes + RAW Z16 depth bytes
PC → Jetson
    hello   what the PC can do (plate model yes/no)
    ready   "send me the newest frame" (one credit = at most ONE frame in flight,
            so frames never queue up when the PC is slow)
    result  {id, t_grab echoed, tags, resolved tag sizes, plate, timings}

t_grab is the Jetson's time.monotonic() at grab. The PC never interprets it,
it only echoes it; only durations measured on one machine are compared.
"""
from __future__ import annotations

import json
import socket
import struct

import numpy as np

MAGIC = b"NRV1"
PROTO = 1
_HDR = struct.Struct("!4sII")
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 64 << 20


class LinkClosed(ConnectionError):
    pass


# ---------------------------------------------------------------------------- framing
def send_msg(sock, header: dict, payload=b""):
    h = json.dumps(header, separators=(",", ":")).encode()
    if isinstance(payload, (list, tuple)):
        n = sum(len(memoryview(p).cast("B")) for p in payload)
        sock.sendall(_HDR.pack(MAGIC, len(h), n) + h)
        for p in payload:
            sock.sendall(memoryview(p).cast("B"))
    else:
        sock.sendall(_HDR.pack(MAGIC, len(h), len(payload)) + h)
        if payload:
            sock.sendall(payload)


def _recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise LinkClosed("peer closed the connection")
        got += k
    return buf


def recv_msg(sock):
    magic, nh, np_ = _HDR.unpack(_recv_exact(sock, _HDR.size))
    if magic != MAGIC or nh > MAX_HEADER or np_ > MAX_PAYLOAD:
        raise LinkClosed(f"bad message (magic {magic!r}, {nh}/{np_} bytes) — not a nero vision peer?")
    header = json.loads(bytes(_recv_exact(sock, nh)))
    payload = _recv_exact(sock, np_) if np_ else bytearray()
    return header, payload


def tune(sock, user_timeout_s=5.0):
    """No Nagle; and a pulled cable fails the connection after ~user_timeout_s of unacknowledged
    data (Linux TCP_USER_TIMEOUT) instead of the kernel's many-minute retransmission timeout."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    if hasattr(socket, "TCP_USER_TIMEOUT"):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, int(user_timeout_s * 1000))
    for opt, val in (("TCP_KEEPIDLE", 2), ("TCP_KEEPINTVL", 1), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, opt):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)


def parse_hostport(spec, default_port=5810):
    """'192.168.50.2:5810' / '192.168.50.2' / ':5810' / '5810' → (host, port)."""
    spec = str(spec).strip()
    if spec.isdigit():
        return "0.0.0.0", int(spec)
    host, _, port = spec.rpartition(":") if ":" in spec else (spec, "", "")
    return (host or "0.0.0.0"), int(port or default_port)


# ---------------------------------------------------------------------------- intrinsics
def intr_to_dict(intr):
    return dict(fx=float(intr.fx), fy=float(intr.fy), cx=float(intr.cx), cy=float(intr.cy),
                width=int(intr.width), height=int(intr.height),
                dist=[float(v) for v in (np.zeros(5) if intr.dist is None else intr.dist)])


def intr_from_dict(d):
    from vision_d405 import Intrinsics  # noqa: WPS433
    return Intrinsics(d["fx"], d["fy"], d["cx"], d["cy"], int(d["width"]), int(d["height"]),
                      np.asarray(d.get("dist") or np.zeros(5), float))


# ---------------------------------------------------------------------------- colour coding
def encode_color(color, enc="raw", quality=95):
    """→ (header fields, bytes). 'raw' = BGR8 as is (bit-exact); 'jpeg' = lossy, smaller (scene-dependent)."""
    color = np.ascontiguousarray(color)
    if enc == "raw":
        return dict(color_enc="raw", color_shape=list(color.shape)), color
    if enc == "jpeg":
        import cv2  # noqa: WPS433
        ok, buf = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return dict(color_enc="jpeg", color_shape=list(color.shape), jpeg_quality=int(quality)), buf
    raise ValueError(f"unknown colour encoding {enc!r}")


def decode_color(header, data):
    shape = tuple(header["color_shape"])
    if header["color_enc"] == "raw":
        return np.frombuffer(data, np.uint8).reshape(shape)
    import cv2  # noqa: WPS433
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != shape:
        raise ValueError("JPEG decode failed")
    return img


# ---------------------------------------------------------------------------- depth → colour alignment
def _is_zero(dist):
    return dist is None or not np.any(np.abs(np.asarray(dist, float)) > 1e-9)


def deproject(depth_m, intr, stride=1, z_min=0.0, z_max=np.inf):
    """Depth image (metres, the stream's own pixels) → (Nx3 points in that camera's frame, (v, u) pixel indices)."""
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    m = (d > max(z_min, 0.0)) & (d < z_max) & np.isfinite(d)
    z = d[m].astype(np.float64)
    uu, vv = u[m].astype(np.float64), v[m].astype(np.float64)
    if _is_zero(intr.dist):
        x, y = (uu - intr.cx) / intr.fx, (vv - intr.cy) / intr.fy
    else:
        import cv2  # noqa: WPS433
        n = cv2.undistortPoints(np.column_stack([uu, vv]).reshape(-1, 1, 2), intr.K, np.asarray(intr.dist, float))
        x, y = n[:, 0, 0], n[:, 0, 1]
    return np.column_stack([x * z, y * z, z]), (v[m], u[m])


def project(P, intr):
    """Nx3 camera-frame points → pixel (u, v), OpenCV pinhole + Brown-Conrady (k1, k2, p1, p2, k3);
    vectorised (cv2.projectPoints is ~40x slower on a full 1280x720 frame)."""
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    if not _is_zero(intr.dist):
        k = np.zeros(5)
        k[:min(5, len(intr.dist))] = np.asarray(intr.dist, float)[:5]
        k1, k2, p1, p2, k3 = k
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
    return x * intr.fx + intr.cx, y * intr.fy + intr.cy


def transform(points, T):
    if len(points) == 0:
        return points
    T = np.asarray(T, float)
    return points @ T[:3, :3].T + T[:3, 3]


def is_identity_alignment(d_intr, c_intr, T_color_depth, tol_px=0.01, tol_m=1e-6):
    T = np.asarray(T_color_depth, float)
    same_size = (d_intr.width, d_intr.height) == (c_intr.width, c_intr.height)
    same_k = max(abs(d_intr.fx - c_intr.fx), abs(d_intr.fy - c_intr.fy),
                 abs(d_intr.cx - c_intr.cx), abs(d_intr.cy - c_intr.cy)) < tol_px
    return (same_size and same_k and _is_zero(d_intr.dist) and _is_zero(c_intr.dist)
            and np.allclose(T[:3, :3], np.eye(3), atol=1e-9) and np.linalg.norm(T[:3, 3]) < tol_m)


_RAY_CACHE = {}


def _rays(intr):
    """Per-pixel normalised ray (x/z, y/z) of a stream, float32, cached per intrinsics."""
    key = (intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height, tuple(np.asarray(intr.dist if intr.dist is not None else [], float)))
    if key not in _RAY_CACHE:
        v, u = np.mgrid[0:int(intr.height), 0:int(intr.width)].astype(np.float64)
        if _is_zero(intr.dist):
            x, y = (u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy
        else:
            import cv2  # noqa: WPS433
            n = cv2.undistortPoints(np.column_stack([u.ravel(), v.ravel()]).reshape(-1, 1, 2), intr.K,
                                    np.asarray(intr.dist, float))
            x, y = n[:, 0, 0].reshape(u.shape), n[:, 0, 1].reshape(u.shape)
        _RAY_CACHE.clear()
        _RAY_CACHE[key] = (x.astype(np.float32), y.astype(np.float32))
    return _RAY_CACHE[key]


def align_depth_to_color(depth_raw, depth_scale, d_intr, c_intr, T_color_depth):
    """RAW Z16 depth (depth pixels) → float32 metres in COLOUR pixels, like rs.align(color):
    deproject with the depth intrinsics, move by the depth→colour extrinsics, project
    with the colour intrinsics (+ distortion), keep the nearest surface per pixel.
    Unseen colour pixels are 0 (as in librealsense)."""
    depth_m = np.asarray(depth_raw, np.float32) * np.float32(depth_scale)
    if is_identity_alignment(d_intr, c_intr, T_color_depth):
        return depth_m
    rx, ry = _rays(d_intr)
    m = depth_m > 0
    z = depth_m[m]
    x, y = rx[m] * z, ry[m] * z
    T = np.asarray(T_color_depth, np.float32)
    X = T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + T[0, 3]
    Y = T[1, 0] * x + T[1, 1] * y + T[1, 2] * z + T[1, 3]
    Z = T[2, 0] * x + T[2, 1] * y + T[2, 2] * z + T[2, 3]
    out = np.full((int(c_intr.height), int(c_intr.width)), np.inf, np.float32)
    keep = Z > 1e-6
    if keep.any():
        P = np.column_stack([X[keep], Y[keep], Z[keep]])
        u, v = project(P, c_intr)
        ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        ok = (ui >= 0) & (ui < out.shape[1]) & (vi >= 0) & (vi < out.shape[0])
        np.minimum.at(out.reshape(-1), vi[ok] * out.shape[1] + ui[ok], P[ok, 2])
        # librealsense paints each depth pixel over the colour pixels its footprint covers; with a
        # finer colour grid nearest-pixel splatting leaves pinholes — close them with the nearest
        # surface among the 3x3 neighbours (only holes are written, measured pixels are untouched)
        if c_intr.fx * c_intr.fy > 1.05 * d_intr.fx * d_intr.fy:
            hole = ~np.isfinite(out)
            pad = np.pad(out, 1, constant_values=np.inf)
            nb = np.min([pad[1 + dy:1 + dy + out.shape[0], 1 + dx:1 + dx + out.shape[1]]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
            out[hole] = nb[hole]
    out[~np.isfinite(out)] = 0.0
    return out


# ---------------------------------------------------------------------------- detections
def detections_to_wire(tags, size_for):
    out = []
    for tid, d in tags.items():
        out.append(dict(id=int(tid), T=np.asarray(d.T_cam_tag, float).tolist(), err=float(d.reproj_err_px),
                        center=[float(d.center_px[0]), float(d.center_px[1])],
                        depth=None if d.depth_m is None else float(d.depth_m), px=float(d.tag_px),
                        size=float(size_for(tid))))
    return out


def detections_from_wire(items):
    from vision_d405 import Detection  # noqa: WPS433
    return {int(t["id"]): Detection(int(t["id"]), np.asarray(t["T"], float), float(t["err"]),
                                    (float(t["center"][0]), float(t["center"][1])), t.get("depth"),
                                    float(t.get("px", 0.0)))
            for t in items}
