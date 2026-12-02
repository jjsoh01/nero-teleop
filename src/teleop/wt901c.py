#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WT901C IMU on the Nero tool: reader thread, configuration, mount
calibration and the closed-loop leveling correction.

What the IMU can and cannot fix
    * roll / pitch (gravity-referenced) are good to ~0.1° static — they tell
      us how far the TOOL really is from level, whatever the joints' backlash
      and sag did. We close that loop: the commanded orientation is nudged
      until the IMU says the tool is level.
    * yaw is magnetometer-based and useless next to motors (6-axis mode makes
      it a drifting integral). Yaw and position come from the D405 instead.

Pieces
    WT901C          serial reader thread (0x51 accel, 0x52 gyro, 0x53 angle)
    configure()     unlock → set rate / baud / bandwidth / outputs / 6-axis → save
    ImuLevel        mount calibration (R_tool_imu, level reference) + tilt error
    LevelController integrator that turns the tilt error into an orientation
                    correction for the streamer (bounded, gated to quasi-static)
    FakeIMU         simulated IMU for offline tests

Register map (WitMotion standard protocol; verify against your datasheet):
    unlock FF AA 69 88 B5          save FF AA 00 00 00
    0x02 RSW      output content bits: 0 time,1 accel,2 gyro,3 angle,4 mag,...
    0x03 RRATE    0x06 10Hz 0x07 20 0x08 50 0x09 100 0x0B 200
    0x04 BAUD     0x02 9600 0x06 115200 0x07 230400
    0x1F BANDWIDTH 0x00 256Hz 0x01 188 0x02 98 0x03 42 0x04 20(default) 0x05 10 0x06 5
    0x23 DIRECTION 0 = horizontal install, 1 = vertical install (only changes the
                  Euler-angle output; the accel vector this module uses is unaffected)
    0x24 AXIS6    0 = 9-axis (mag fused into yaw), 1 = 6-axis
Default output is 10 Hz with a 20 Hz filter bandwidth: for a 100 Hz control
loop set rate 100-200 Hz, bandwidth >= 98 Hz and keep 115200 baud (at 9600
the link can carry ~20 packets/s).
"""
from __future__ import annotations

import json
import math
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

HEADER = 0x55
PKT_LEN = 11
RRATE = {10: 0x06, 20: 0x07, 50: 0x08, 100: 0x09, 200: 0x0B}
BAUD = {4800: 0x01, 9600: 0x02, 19200: 0x03, 38400: 0x04, 57600: 0x05,
        115200: 0x06, 230400: 0x07}
BANDWIDTH = {256: 0x00, 188: 0x01, 98: 0x02, 42: 0x03, 20: 0x04, 10: 0x05, 5: 0x06}
RSW_BITS = {"time": 0, "accel": 1, "gyro": 2, "angle": 3, "mag": 4, "port": 5,
            "pressure": 6, "lonlat": 7, "gps": 8, "quat": 9}
G = 9.80665


# ----------------------------------------------------------------------------
# parsing / configuration
# ----------------------------------------------------------------------------
def parse_packets(buf: bytearray):
    """Pull complete, checksum-valid 11-byte packets out of buf (in place)."""
    out = []
    while len(buf) >= PKT_LEN:
        if buf[0] != HEADER:
            del buf[0]
            continue
        pkt = bytes(buf[:PKT_LEN])
        if (sum(pkt[:10]) & 0xFF) != pkt[10]:
            del buf[0]
            continue
        del buf[:PKT_LEN]
        out.append(pkt)
    if len(buf) > 4096:
        del buf[:-PKT_LEN]
    return out


def decode(pkt: bytes):
    t = pkt[1]
    v = struct.unpack("<hhhh", pkt[2:10])
    if t == 0x53:
        return "angle", np.array([v[0], v[1], v[2]]) / 32768.0 * 180.0
    if t == 0x51:
        return "accel", np.array([v[0], v[1], v[2]]) / 32768.0 * 16.0   # g
    if t == 0x52:
        return "gyro", np.array([v[0], v[1], v[2]]) / 32768.0 * 2000.0  # deg/s
    return None, None


def _write_reg(ser, reg, value):
    ser.write(bytes([0xFF, 0xAA, reg & 0xFF, value & 0xFF, (value >> 8) & 0xFF]))
    time.sleep(0.08)


def configure(ser, rate_hz=None, baud=None, bandwidth_hz=None, outputs=None,
              six_axis=None, vertical=None, save=True):
    """Write settings over an open pyserial port. Returns the list of writes.
    Changing the baud takes effect after save — reopen the port at the new rate."""
    done = []
    ser.write(bytes([0xFF, 0xAA, 0x69, 0x88, 0xB5]))        # unlock
    time.sleep(0.15)
    if outputs is not None:
        mask = 0
        for name in outputs:
            mask |= 1 << RSW_BITS[name]
        _write_reg(ser, 0x02, mask)
        done.append(f"outputs={outputs} (RSW=0x{mask:04X})")
    if rate_hz is not None:
        _write_reg(ser, 0x03, RRATE[int(rate_hz)])
        done.append(f"rate={rate_hz} Hz")
    if bandwidth_hz is not None:
        _write_reg(ser, 0x1F, BANDWIDTH[int(bandwidth_hz)])
        done.append(f"bandwidth={bandwidth_hz} Hz")
    if six_axis is not None:
        _write_reg(ser, 0x24, 1 if six_axis else 0)
        done.append("6-axis" if six_axis else "9-axis")
    if vertical is not None:
        _write_reg(ser, 0x23, 1 if vertical else 0)
        done.append("vertical install" if vertical else "horizontal install")
    if baud is not None:
        _write_reg(ser, 0x04, BAUD[int(baud)])
        done.append(f"baud={baud}")
    if save:
        _write_reg(ser, 0x00, 0x0000)
        time.sleep(0.2)
        done.append("saved")
    return done


# ----------------------------------------------------------------------------
# reader thread
# ----------------------------------------------------------------------------
@dataclass
class ImuSample:
    t: float = 0.0
    accel: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # g
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))                 # deg/s
    angle: np.ndarray = field(default_factory=lambda: np.zeros(3))                # deg
    t_accel: float = 0.0
    t_gyro: float = 0.0
    t_angle: float = 0.0


def find_port(baud=115200, seconds=0.7, candidates=None, log=None):
    """First serial port that streams valid WT901C packets at `baud`
    (/dev/ttyUSB*, /dev/ttyACM* by default). None when nothing answers."""
    import glob  # noqa: WPS433
    import serial  # noqa: WPS433
    ports = candidates or sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
    for port in ports:
        try:
            with serial.Serial(port, baud, timeout=0.05) as ser:
                ser.reset_input_buffer()
                buf, n = bytearray(), 0
                t_end = time.monotonic() + seconds
                while time.monotonic() < t_end:
                    buf += ser.read(256)
                    n += len(parse_packets(buf))
        except Exception as e:  # noqa: BLE001  busy / permission / not a tty
            if log:
                log(f"[imu] {port}: {e.__class__.__name__}")
            continue
        if log:
            log(f"[imu] {port}: {n} packets in {seconds:.1f} s")
        if n >= 10:
            return port
    return None


class WT901C:
    """Background reader. latest() returns a copy of the newest sample."""

    def __init__(self, port, baud=115200):
        import serial  # noqa: WPS433
        self.port, self.baud = port, baud
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.ser.reset_input_buffer()
        self.n_reconnects = 0
        self.connected = True
        self._s = ImuSample()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.n_pkts = 0
        self._stamps = []
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _reopen(self):
        """The USB-serial adapter dropped (cable, hub): close and retry the same port, then
        any port that streams WT901C packets, every 0.5 s until it is back."""
        import serial  # noqa: WPS433
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        self.connected = False
        print(f"[imu] lost {self.port} — reconnecting (leveling pauses; LOCK keeps the FK level)")
        while not self._stop.is_set():
            for port in [self.port] + [p for p in (find_port(self.baud, seconds=0.4) or [],) if p]:
                try:
                    self.ser = serial.Serial(port, self.baud, timeout=0.05)
                    self.ser.reset_input_buffer()
                    self.port, self.connected = port, True
                    self.n_reconnects += 1
                    print(f"[imu] back on {port} (reconnect #{self.n_reconnects})")
                    return True
                except Exception:  # noqa: BLE001
                    continue
            time.sleep(0.5)
        return False

    def _run(self):
        buf = bytearray()
        while not self._stop.is_set():
            try:
                data = self.ser.read(256)
            except Exception:  # noqa: BLE001  (device gone)
                if not self._reopen():
                    return
                buf = bytearray()
                continue
            if not data:
                continue
            buf.extend(data)
            for pkt in parse_packets(buf):
                kind, val = decode(pkt)
                now = time.monotonic()
                with self._lock:
                    if kind == "accel":
                        self._s.accel, self._s.t_accel = val, now
                    elif kind == "gyro":
                        self._s.gyro, self._s.t_gyro = val, now
                    elif kind == "angle":
                        self._s.angle, self._s.t_angle = val, now
                        self._stamps.append(now)
                        if len(self._stamps) > 200:
                            del self._stamps[:-200]
                    else:
                        continue
                    self._s.t = now
                    self.n_pkts += 1

    def latest(self) -> ImuSample:
        with self._lock:
            s = self._s
            return ImuSample(s.t, s.accel.copy(), s.gyro.copy(), s.angle.copy(),
                             s.t_accel, s.t_gyro, s.t_angle)

    def rate_hz(self):
        with self._lock:
            st = self._stamps
            if len(st) < 2 or st[-1] == st[0]:
                return 0.0
            return (len(st) - 1) / (st[-1] - st[0])

    def close(self):
        self._stop.set()
        self._th.join(timeout=1.0)
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass


class FakeIMU:
    """Simulated IMU rigidly attached to a tool whose TRUE orientation is given
    by get_R_tool(); reports the gravity direction in the IMU frame + noise."""

    def __init__(self, get_R_tool, R_tool_imu, up_world, noise_deg=0.05):
        self.get_R_tool = get_R_tool
        self.R_imu_tool = np.asarray(R_tool_imu, float).T
        self.up = np.asarray(up_world, float) / np.linalg.norm(up_world)
        self.noise = math.radians(noise_deg)
        self.rng = np.random.default_rng(1)
        self.t0 = time.monotonic()

    def latest(self):
        R_tool = self.get_R_tool()
        up_imu = self.R_imu_tool @ (R_tool.T @ self.up)
        up_imu = up_imu + self.rng.normal(0, self.noise, 3)
        up_imu /= np.linalg.norm(up_imu)
        now = time.monotonic()
        return ImuSample(now, up_imu, np.zeros(3), np.zeros(3), now, now, now)

    def rate_hz(self):
        return 200.0

    def close(self):
        pass


# ----------------------------------------------------------------------------
# mount calibration + tilt error
# ----------------------------------------------------------------------------
def fit_rotation(src, dst):
    """Kabsch: rotation R minimizing sum |dst_i - R src_i|^2 (unit vectors)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    H = src.T @ dst
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


class ImuLevel:
    """Knows how the IMU sits on the tool and what 'level' means.

    R_tool_imu : IMU frame -> tool frame (from fit_mount, identity until then)
    u_ref_imu  : gravity-up direction in the IMU frame when the tool/plate is
                 physically level (set_level_reference). Defaults to the tool
                 up-axis mapped into the IMU frame once R_tool_imu is known.
    """

    def __init__(self, R_tool_imu=None, u_ref_imu=None, a_up_tool=(-1.0, 0.0, 0.0),
                 tau=0.15, g_tol=0.08, gyro_max_dps=8.0):
        self.R_tool_imu = np.eye(3) if R_tool_imu is None else np.asarray(R_tool_imu, float)
        self.a_up_tool = np.asarray(a_up_tool, float) / np.linalg.norm(a_up_tool)
        self.u_ref_imu = (None if u_ref_imu is None else
                          np.asarray(u_ref_imu, float) / np.linalg.norm(u_ref_imu))
        self.tau, self.g_tol, self.gyro_max = tau, g_tol, gyro_max_dps
        self.gyro_bias = np.zeros(3)          # deg/s, subtracted in the static test (zero unless set by a caller)
        self._u_filt = None
        self._t_filt = None
        self.static = False
        self.sample_age = float("inf")

    # -- measurement -------------------------------------------------------
    def up_imu(self, s: ImuSample, now=None):
        """Low-passed gravity-up unit vector in the IMU frame (None until the
        first valid sample). Updates only while quasi-static."""
        now = time.monotonic() if now is None else now
        self.sample_age = now - s.t_accel
        mag = float(np.linalg.norm(s.accel))
        self.static = (abs(mag - 1.0) < self.g_tol
                       and float(np.linalg.norm(np.asarray(s.gyro, float) - self.gyro_bias)) < self.gyro_max)
        if self.static and mag > 1e-6:
            u = s.accel / mag
            if self._u_filt is None:
                self._u_filt = u
            else:
                dt = max(now - (self._t_filt or now), 1e-3)
                a = 1.0 - math.exp(-dt / self.tau)
                self._u_filt = self._u_filt + a * (u - self._u_filt)
                self._u_filt /= np.linalg.norm(self._u_filt)
            self._t_filt = now
        return None if self._u_filt is None else self._u_filt.copy()

    def tilt_error_tool(self, s: ImuSample, now=None):
        """Tilt vector in the TOOL frame: cross(up_measured, up_reference),
        scaled to the tilt angle. Rotating the *vector* up_measured by it gives
        up_reference; the *tool* has to rotate by MINUS this vector (in its own
        frame) to become level. None until a valid measurement exists."""
        u = self.up_imu(s, now)
        if u is None:
            return None
        ref = self.u_ref_imu
        if ref is None:
            ref = self.R_tool_imu.T @ self.a_up_tool
        e_imu = np.cross(u, ref)            # small-angle rotation u -> ref
        ang = math.asin(min(1.0, float(np.linalg.norm(e_imu))))
        if float(u @ ref) < 0:
            ang = math.pi - ang
        n = np.linalg.norm(e_imu)
        e_imu = e_imu / n * ang if n > 1e-12 else np.zeros(3)
        return self.R_tool_imu @ e_imu

    def tilt_deg(self, s: ImuSample, now=None):
        e = self.tilt_error_tool(s, now)
        return None if e is None else math.degrees(float(np.linalg.norm(e)))

    # -- calibration -------------------------------------------------------
    def set_level_reference(self, samples):
        """The tool/plate is physically level NOW: average the up vectors."""
        us = [s.accel / np.linalg.norm(s.accel) for s in samples if np.linalg.norm(s.accel) > 0.5]
        u = np.mean(us, axis=0)
        self.u_ref_imu = u / np.linalg.norm(u)
        spread = math.degrees(max(math.acos(min(1.0, float(x @ self.u_ref_imu))) for x in us))
        return self.u_ref_imu, spread

    def fit_mount(self, pairs):
        """pairs: list of (R_base_tool_fk, up_imu_unit, up_world). Solves
        R_tool_imu with up_tool_i = R_fk_i^T @ up_world ≈ R_tool_imu @ up_imu_i
        (Kabsch). FK sag of 1-2° leaks into R_tool_imu, which is harmless: the
        level reference comes from set_level_reference, R_tool_imu only maps
        the tilt direction onto tool axes. Returns the rms residual [deg]."""
        up_tool = []
        up_imu = []
        for R_fk, u_imu, up_world in pairs:
            up_tool.append(R_fk.T @ (np.asarray(up_world, float) / np.linalg.norm(up_world)))
            up_imu.append(np.asarray(u_imu, float) / np.linalg.norm(u_imu))
        self.R_tool_imu = fit_rotation(up_imu, up_tool)
        res = [math.degrees(math.acos(min(1.0, float(a @ (self.R_tool_imu @ b)))))
               for a, b in zip(up_tool, up_imu)]
        return float(np.sqrt(np.mean(np.square(res))))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(R_tool_imu=self.R_tool_imu.tolist(),
                           u_ref_imu=None if self.u_ref_imu is None else self.u_ref_imu.tolist(),
                           a_up_tool=self.a_up_tool.tolist()), f, indent=2)

    @classmethod
    def load(cls, path, **kw):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(R_tool_imu=np.array(d["R_tool_imu"]),
                   u_ref_imu=None if d.get("u_ref_imu") is None else np.array(d["u_ref_imu"]),
                   a_up_tool=np.array(d.get("a_up_tool", [-1.0, 0, 0])), **kw)


# ----------------------------------------------------------------------------
# leveling correction
# ----------------------------------------------------------------------------
class LevelController:
    """Integrates the IMU tilt error into an orientation correction that is
    applied on top of the commanded (level) target:  R_send = R_corr @ R_target.

    gain [1/s]: 1.0 → the measured tilt decays with a ~1 s time constant.
    max_deg    : hard cap on the accumulated correction (sag is 1-3°; more
                 than ~6° means the IMU calibration or the mount is wrong).
    Only integrates while the IMU reports quasi-static motion and the stream
    is not moving fast, so it never fights dynamics.
    """

    def __init__(self, level: ImuLevel, gain=1.0, max_deg=6.0, v_gate=0.03, w_gate=0.15, rate_max_dps=3.0,
                 deadband_deg=0.0):
        self.level, self.gain = level, gain
        self.deadband_deg = deadband_deg                  # trim mode: ignore tilts below this
        self.max_rad = math.radians(max_deg)
        self.rate_max = math.radians(rate_max_dps)        # the correction may change at most this fast [rad/s]
        self.v_gate, self.w_gate = v_gate, w_gate
        self.R_corr = np.eye(3)
        self.last_tilt_deg = None
        self.active = False
        self.saturated = False

    def reset(self):
        self.R_corr = np.eye(3)

    def update(self, sample: ImuSample, R_target, v_lin=0.0, v_ang=0.0, dt=0.01, now=None):
        """Returns the orientation to command for a level target R_target."""
        e_tool = self.level.tilt_error_tool(sample, now)
        self.active = False
        if e_tool is None or self.level.sample_age > 0.3:
            return self.R_corr @ R_target
        self.last_tilt_deg = math.degrees(float(np.linalg.norm(e_tool)))
        if not self.level.static or v_lin > self.v_gate or v_ang > self.w_gate:
            return self.R_corr @ R_target
        if self.last_tilt_deg < self.deadband_deg:
            return self.R_corr @ R_target
        # The tool must rotate by -e_tool (own frame) to become level; express
        # that in the base frame using the commanded orientation (within a few
        # degrees of the actual one — enough for a direction).
        R_act = self.R_corr @ R_target
        e_base = -(R_act @ e_tool)
        step = self.gain * dt
        from nero_stream import exp_rot, log_rot  # local import: no cycle at module load
        d_rv = step * e_base
        dn = float(np.linalg.norm(d_rv))
        if dn > self.rate_max * dt:                         # rate limit: no sudden jumps of the correction
            d_rv *= self.rate_max * dt / dn
        R_new = exp_rot(d_rv) @ self.R_corr
        rv = log_rot(R_new)
        n = float(np.linalg.norm(rv))
        self.saturated = n > self.max_rad
        if self.saturated:
            R_new = exp_rot(rv / n * self.max_rad)
        self.R_corr = R_new
        self.active = True
        return self.R_corr @ R_target
