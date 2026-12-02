#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XL430-W250-T / XM430 랙앤피니언 평행 그리퍼 제어 드라이버
====================================================
(XM430-W350/W210 도 같은 컨트롤 테이블로 동작: 연결 시 모델을 읽어 부하 단위(전류)와 PWM 출력 스케일을 자동 조정)

구조 전제
---------
  모터(XL430-W250-T) --직결--> 피니언 --맞물림--> 랙 2개(대향 배치) --> 조(jaw) 2개
  피니언 1회전 = 랙 이동 pi*D, 조 간격(gap) 변화 = 2 * 랙 이동  (JAWS_PER_PINION=2)

핵심 설계 포인트
---------------
1) XL430 은 Current(전류) 제어 모드가 **없다**. XM430 과 다르다.
   → 파지력 제어는 Goal PWM(100) 을 "출력 상한"으로 쓰는 방식으로 한다.
     Goal PWM 은 RAM 영역이라 토크를 켠 상태에서 실시간으로 바꿀 수 있다.
     (PWM Limit(36) 은 EEPROM 이라 토크 OFF 가 필요하므로 초기 1회만 설정)

2) 기본 동작 모드는 Extended Position(4).
   Position(3) 은 0~4095 한 바퀴로 제한되어 스트로크가 0/4095 경계를 넘으면
   그리퍼가 반대로 돌아버린다. Extended 는 그 함정이 없다.
   대신 Min/Max Position Limit(EEPROM)이 동작하지 않으므로 소프트웨어로 제한한다.

3) Present Position 은 전원 재인가/REBOOT 시 1회전 이내 절대값으로 리셋된다.
   → 전원을 켤 때마다 home() 을 1회 실행하는 것을 전제로 설계했다.

사용 예
-------
  pip install dynamixel-sdk

  python xl430_gripper.py scan                 # 포트/보레이트/ID 찾기
  python xl430_gripper.py home                 # 아래 기본값(ID 12 / 1 Mbps / 포트 자동)으로 호밍
  python xl430_gripper.py demo  --module 1 --teeth 20
  python xl430_gripper.py monitor

  from xl430_gripper import XL430Gripper, GripperConfig
  g = XL430Gripper(port="/dev/cu.usbmodem3101", baudrate=1000000, dxl_id=12)
  g.connect(); g.setup(); g.home()
  g.open()
  g.grip(object_mm=22.0, force_pct=20)
  print(g.is_grasped(), g.get_gap_mm())
  g.shutdown()
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass

try:
    from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS
except ImportError:  # pragma: no cover
    print("dynamixel-sdk 가 없습니다.  pip install dynamixel-sdk", file=sys.stderr)
    raise


# ---------------------------------------------------------------------------
# XL430-W250-T 컨트롤 테이블 (Protocol 2.0)
# (주소, 바이트수) — ROBOTIS e-Manual 기준
# ---------------------------------------------------------------------------
ADDR = {
    # EEPROM  (쓰려면 Torque Enable = 0 이어야 함)
    "MODEL_NUMBER":        (0,   2),
    "ID":                  (7,   1),
    "BAUD_RATE":           (8,   1),
    "DRIVE_MODE":          (10,  1),
    "OPERATING_MODE":      (11,  1),
    "HOMING_OFFSET":       (20,  4),
    "MOVING_THRESHOLD":    (24,  4),
    "TEMPERATURE_LIMIT":   (31,  1),
    "MAX_VOLTAGE_LIMIT":   (32,  2),
    "MIN_VOLTAGE_LIMIT":   (34,  2),
    "PWM_LIMIT":           (36,  2),
    "VELOCITY_LIMIT":      (44,  4),
    "MAX_POSITION_LIMIT":  (48,  4),
    "MIN_POSITION_LIMIT":  (52,  4),
    "SHUTDOWN":            (63,  1),
    # RAM
    "TORQUE_ENABLE":       (64,  1),
    "LED":                 (65,  1),
    "HARDWARE_ERROR":      (70,  1),
    "POSITION_D_GAIN":     (80,  2),
    "POSITION_I_GAIN":     (82,  2),
    "POSITION_P_GAIN":     (84,  2),
    "BUS_WATCHDOG":        (98,  1),
    "GOAL_PWM":            (100, 2),   # signed
    "GOAL_VELOCITY":       (104, 4),   # signed
    "PROFILE_ACCEL":       (108, 4),
    "PROFILE_VELOCITY":    (112, 4),
    "GOAL_POSITION":       (116, 4),   # signed (Extended 모드에서 음수 가능)
    "MOVING":              (122, 1),
    "MOVING_STATUS":       (123, 1),
    "PRESENT_PWM":         (124, 2),   # signed
    "PRESENT_LOAD":        (126, 2),   # signed, 0.1 [%]
    "PRESENT_VELOCITY":    (128, 4),   # signed, 0.229 [rev/min]
    "PRESENT_POSITION":    (132, 4),   # signed, 1 [pulse]
    "PRESENT_INPUT_VOLT":  (144, 2),   # 0.1 [V]
    "PRESENT_TEMPERATURE": (146, 1),   # 1 [degC]
    # Indirect Address 28 — RAM(222, 2byte, 기본 251, 유효 64~661).
    # Indirect Data 28 을 쓰지 않는 한 모터 동작에 영향이 없다.
    # RAM 이라 전원을 끄면 기본값으로 돌아가므로 '전원 세션 표식' 으로 쓴다.
    "SESSION_MARK":        (222, 2),
}

SESSION_MAGIC = 661        # 기본값 251 과 다른, 유효 범위(64~661) 안의 값

SIGNED_FIELDS = {
    "GOAL_PWM", "GOAL_VELOCITY", "GOAL_POSITION", "HOMING_OFFSET",
    "PRESENT_PWM", "PRESENT_LOAD", "PRESENT_VELOCITY", "PRESENT_POSITION",
}

# 동작 모드
MODE_VELOCITY = 1
MODE_POSITION = 3
MODE_EXTENDED_POSITION = 4
MODE_PWM = 16

# 단위 환산 상수
TICKS_PER_REV = 4096          # 12bit 엔코더
DEG_PER_TICK = 360.0 / 4096   # 약 0.088 deg
PWM_FULL_SCALE = 885          # 885 = 100 %
LOAD_UNIT_PCT = 0.1           # Present Load 1 LSB = 0.1 %
VEL_UNIT_RPM = 0.229          # 속도계 레지스터 1 LSB = 0.229 rev/min
ACCEL_UNIT = 214.577          # Profile Acceleration 1 LSB = 214.577 rev/min^2

MODEL_NUMBER_XL430 = 1060
MODEL_NUMBERS = {1060: "XL430-W250", 1020: "XM430-W350", 1030: "XM430-W210"}
# XM430: address 126 is Present CURRENT (2.69 mA/LSB, max = Current Limit 1193) instead of Present Load (0.1 %),
# and the motor is 2-2.7x stronger than the XL430 -> PWM percentages are scaled down so the rack/pinion sees
# about the same force as the XL430 defaults were tuned for.
MODEL_LOAD_UNIT_PCT = {1060: 0.1, 1020: 100.0 / 1193.0, 1030: 100.0 / 1193.0}
MODEL_PWM_SCALE = {1060: 1.0, 1020: 1.5 / 4.1, 1030: 1.5 / 3.0}

# --- 실제 장비 기본값 (Dynamixel Wizard 2.0 으로 확인한 값) ---
DEFAULT_ID = 1                 # XM430-W350 (공장값 ID 1 / 57600). 예전 XL430 은 ID 12 / 1 Mbps 였음
DEFAULT_BAUDRATE = 57600       # OpenRB-150 usb_to_dynamixel 은 1 Mbps 까지 지원

HW_ERROR_BITS = {
    0x01: "Input Voltage Error (입력 전압 범위 이탈)",
    0x04: "Overheating Error (과열)",
    0x08: "Motor Encoder Error (엔코더 이상)",
    0x10: "Electrical Shock Error (전기적 쇼크 / 전원 부족)",
    0x20: "Overload Error (지속 과부하)",
}


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
@dataclass
class GripperConfig:
    """실제 제작한 기구 치수에 맞춰 여기만 고치면 된다."""

    # --- 기구 ---
    # 모듈/잇수는 '참고용' 이다. 제어에는 쓰지 않는다.
    # 백래시·랙 물림 깊이·프린팅 공차 때문에 이론값이 실제와 안 맞기 때문에,
    # mm 환산은 오직 '실측 스트로크 ÷ 실측 틱 범위' 로만 구한다.
    pinion_module: float | None = None   # 참고용
    pinion_teeth: int | None = None      # 참고용
    jaws_per_pinion: int = 2             # 참고용
    invert_direction: bool = False       # 닫는 방향이 반대로 나오면 True

    # --- 스트로크 ---
    gap_closed_mm: float = 0.0      # 닫힘 하드스톱에서의 조 간격 (캘리퍼 실측)
    gap_open_mm: float | None = None  # 열림 하드스톱에서의 조 간격 (캘리퍼 실측)
    soft_margin_mm: float = 1.0     # 양 끝단 소프트 리밋 여유

    # --- 힘 / 속도 ---
    pwm_limit_pct: float = 40.0     # EEPROM 절대 상한 (기구 보호용 천장)
    move_pwm_pct: float = 35.0      # 물체 없이 이동할 때 출력 상한
    grip_pwm_pct: float = 18.0      # 파지 순간 출력 상한 (= 파지력 손잡이). 파지 판정 임계(grasp_load_pct)는 이 값의 60 % 를 넘지 못한다
    hold_pwm_pct: float = 8.0       # 파지 유지 중 출력 상한 (발열 저감)
    home_pwm_pct: float = 26.0      # 호밍 때 하드스톱에 밀어붙이는 출력 (stop_load_pct 의 1.3 배 이상이어야 함)
    profile_velocity_rpm: float = 25.0   # 이동 속도 (0 이면 무한대라 위험)
    profile_accel_rpm2: float = 2000.0

    # --- 하드스톱 판정 (부하 기준) ---
    # 끝까지 가면 마운트에 막히므로, '부하가 이 값에 도달한 지점' 을 끝으로 본다.
    # 위치가 멈췄는지 보는 것보다 확실하고, 백래시 구간에서도 오판이 없다.
    stop_load_pct: float = 20.0     # 이 부하에 도달하면 하드스톱 (10 → 20: 살짝 걸리는 정도로는 "끝"으로 보지 않음)
    stop_load_hold_s: float = 0.4   # 이 시간 연속 유지되어야 인정 (가속 스파이크·순간 걸림 제외)
    stop_min_push_s: float = 0.3    # 최소 이만큼 민 뒤부터 판정 시작

    # --- 판정 임계값 ---
    grasp_load_pct: float = 10.0    # 이 이상 부하가 걸리면 "물렸다"로 본다 (파지 순간; grip_pwm_pct*0.6 이 상한)
    hold_load_pct: float | None = None  # 파지 유지 중 판정 임계. None 이면 hold_pwm_pct*0.6
    grasp_pos_tol_ticks: int = 25   # 목표에 이만큼 못 가면 막힌 것
    stall_velocity_rpm: float = 1.0 # 이보다 느리면 정지로 본다
    squeeze_mm: float = 3.0         # 목표 간격보다 더 좁게 밀어 넣는 양

    # --- 안전 ---
    temperature_limit_c: int = 65   # 이 온도 넘으면 소프트웨어가 먼저 토크를 끈다
    max_grip_seconds: float = 20.0  # 이 시간 넘게 스톨 유지하면 경고

    # --- 모드 ---
    use_extended_position: bool = True

    # --- 연속 운전 중 자동 재보정 ---
    # 완전히 열거나 닫을 때는 어차피 하드스톱에 닿는다. 그 지점이 곧 기준이므로
    # 추가 동작 없이 기준을 다시 잡을 수 있다 (드리프트 보정).
    auto_recal: bool = True         # 전개/전폐 시 하드스톱으로 기준 재보정
    recal_every: int = 1            # N 번의 전개·전폐마다 한 번 (1=매번, 0=끔)
    # 접근/오버슈트는 '틱 범위의 비율' 로 쓴다. mm 환산비를 몰라도 동작해야 하므로.
    approach_frac: float = 0.06     # 스톱 앞 이 비율까지는 정상 속도로
    overshoot_frac: float = 0.04    # 스톱을 이 비율만큼 지나서 명령 (확실히 닿게)
    touch_pwm_pct: float = 26.0     # 하드스톱에 누를 때 출력 (stop_load 의 1.3 배 이상)
    drift_warn_mm: float = 1.0      # 한 번에 이만큼 넘게 틀어지면 경고
    span_warn_mm: float = 1.5       # 양 끝 간격(스트로크)이 이만큼 변하면 경고

    # --- 실측 캘리브레이션 (mm 환산의 유일한 근거) ---
    # 호밍으로 잰 틱 범위 ÷ 캘리퍼로 잰 스트로크(mm). 이론값은 쓰지 않는다.
    ticks_per_mm_measured: float | None = None

    # ---- 파생값 ----
    def __post_init__(self):
        # Goal PWM(100) 은 PWM Limit(36) 을 넘을 수 없다. 넘기면 모터가 Data Range Error 를 낸다.
        ceiling = self.pwm_limit_pct
        for name in ("move_pwm_pct", "grip_pwm_pct", "hold_pwm_pct",
                     "home_pwm_pct", "touch_pwm_pct"):
            if getattr(self, name) > ceiling:
                print(f"[config] {name}={getattr(self, name)} % 가 PWM 상한 {ceiling} % 보다 큽니다 "
                      f"→ {ceiling} % 로 제한합니다")
                setattr(self, name, ceiling)

        # 부하는 출력 상한을 넘을 수 없다. 미는 출력이 판정 임계보다 낮으면
        # 하드스톱에 닿아도 부하가 임계에 영원히 도달하지 못한다.
        need = self.stop_load_pct * 1.3
        for name in ("home_pwm_pct", "touch_pwm_pct"):
            if getattr(self, name) < need:
                new = min(round(need, 1), ceiling)
                print(f"[config] {name}={getattr(self, name)} % 로는 부하 "
                      f"{self.stop_load_pct} % 에 도달할 수 없습니다 → {new} % 로 올립니다")
                setattr(self, name, new)
        if self.stop_load_pct >= ceiling:
            print(f"[config] stop_load_pct({self.stop_load_pct} %)가 PWM 상한"
                  f"({ceiling} %) 이상이라 하드스톱을 감지할 수 없습니다")

    @property
    def effective_hold_load_pct(self) -> float:
        """
        파지 유지 중에는 출력이 hold_pwm_pct 로 제한되므로 부하도 그 이상 올라갈 수 없다.
        유지 중 판정 임계를 grasp_load_pct 그대로 쓰면 is_grasped() 가 떨린다.
        """
        if self.hold_load_pct is not None:
            return self.hold_load_pct
        return round(self.hold_pwm_pct * 0.6, 1)

    def is_calibrated(self) -> bool:
        """mm 환산이 가능한 상태인가."""
        return bool(self.ticks_per_mm_measured)

    @property
    def stroke_mm(self) -> float | None:
        """캘리퍼로 잰 전체 스트로크. 모르면 None."""
        if self.gap_open_mm is None:
            return None
        return self.gap_open_mm - self.gap_closed_mm

    @property
    def ticks_per_mm(self) -> float:
        """
        조 간격 1 mm 당 엔코더 틱 수.
        오직 실측값만 쓴다. 모듈×잇수 이론값은 실제와 안 맞아 제어에 쓰지 않는다.
        """
        if self.ticks_per_mm_measured:
            return self.ticks_per_mm_measured
        raise DynamixelError(
            "mm 환산비가 없습니다. 제어는 틱으로 되지만 mm 명령은 쓸 수 없습니다.\n"
            "  1) python xl430_gripper.py home        ← 양끝을 재서 틱 범위를 잡습니다\n"
            "  2) 조가 완전히 열렸을 때 간격을 캘리퍼로 재세요\n"
            "  3) python xl430_gripper.py setcal --open-mm <실측값>")

    def describe(self) -> str:
        if not self.is_calibrated():
            return "mm 환산비 없음 — home 후 setcal 필요 (지금은 틱 단위로만 동작)"
        s = f"{self.ticks_per_mm:.3f} tick/mm [실측]"
        if self.stroke_mm:
            t = self.stroke_mm * self.ticks_per_mm
            s += (f" | 스트로크 {self.stroke_mm:.2f} mm = {t:.0f} tick "
                  f"({t / TICKS_PER_REV:.2f} rev)")
        return s


# ---------------------------------------------------------------------------
# 캘리브레이션 저장 — 매번 --tick-per-mm 같은 옵션을 다시 치지 않도록
# ---------------------------------------------------------------------------
CAL_FILE = "gripper_cal.json"     # 스크립트와 같은 폴더에 생긴다

# GripperConfig 로 넘길 항목 (나머지는 상태값이라 따로 보관)
CAL_CONFIG_FIELDS = ("ticks_per_mm_measured", "gap_closed_mm", "gap_open_mm",
                     "invert_direction", "stop_load_pct", "grasp_load_pct", "grip_pwm_pct")


def _cal_path() -> str:
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CAL_FILE)


def load_cal() -> dict:
    """저장된 내용 전부 (설정값 + 상태값). 없으면 빈 dict."""
    import json, os
    p = _cal_path()
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return {k: v for k, v in json.load(f).items() if v is not None}
    except Exception as e:
        print(f"[cal] {CAL_FILE} 를 읽지 못했습니다 ({e}) — 무시합니다")
        return {}


def cal_config(cal: dict | None = None) -> dict:
    """GripperConfig 생성자에 넘길 수 있는 항목만."""
    cal = load_cal() if cal is None else cal
    return {k: v for k, v in cal.items() if k in CAL_CONFIG_FIELDS}


def save_cal(quiet: bool = False, **values) -> None:
    """기존 내용에 병합 저장."""
    import json
    d = load_cal()
    d.update({k: v for k, v in values.items() if v is not None})
    with open(_cal_path(), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    if quiet:
        return
    print(f"[cal] 저장했습니다 → {_cal_path()}")
    for k, v in d.items():
        print(f"       {k} = {v}")


class DynamixelError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 드라이버
# ---------------------------------------------------------------------------
class XL430Gripper:
    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE,
                 dxl_id: int = DEFAULT_ID,
                 config: GripperConfig | None = None, verbose: bool = True):
        self.port_name = port
        self.baudrate = baudrate
        self.dxl_id = dxl_id
        self.model, self.model_name, self.load_unit_pct = None, "?", LOAD_UNIT_PCT
        self.cfg = config or GripperConfig()
        self.verbose = verbose

        self.port: PortHandler | None = None
        self.packet: PacketHandler | None = None

        self._closed_tick: int | None = None   # 호밍으로 찾은 "완전히 닫힘" 위치
        self._open_tick: int | None = None     # 열림 하드스톱 (양끝 호밍 시)
        self._full_ops = 0                     # 전개/전폐 횟수 (재보정 주기용)
        self.drift_log: list[dict] = []        # 재보정 이력
        self._holding = False                  # 파지 유지 중인가 (판정 임계가 달라진다)
        self._grip_load_threshold = self.cfg.grasp_load_pct  # grip() 이 force 에 맞춰 조정
        self._sign = -1 if self.cfg.invert_direction else 1

    # ------------------------------------------------------------------ 연결
    def connect(self) -> None:
        self.port = PortHandler(self.port_name)
        self.packet = PacketHandler(2.0)
        if not self.port.openPort():
            raise DynamixelError(f"포트를 열 수 없습니다: {self.port_name}")
        if not self.port.setBaudRate(self.baudrate):
            raise DynamixelError(f"보레이트 설정 실패: {self.baudrate}")

        model, comm, err = self.packet.ping(self.port, self.dxl_id)
        if comm != COMM_SUCCESS or model is None:
            raise DynamixelError(f"ID {self.dxl_id} 응답 없음 ({self.packet.getTxRxResult(comm)}) — "
                                 "모터 전원(12 V)·케이블, ID/보레이트 확인: python src/xl430_gripper.py scan --port "
                                 f"{self.port_name}")
        self.model = int(model)
        self.model_name = MODEL_NUMBERS.get(self.model, f"model {self.model}")
        self.load_unit_pct = MODEL_LOAD_UNIT_PCT.get(self.model, LOAD_UNIT_PCT)
        if self.model not in MODEL_NUMBERS:
            self._log(f"주의: 모델 번호 {model} — 알려진 모델: {MODEL_NUMBERS}")
        scale = MODEL_PWM_SCALE.get(self.model, 1.0)
        if scale != 1.0 and not getattr(self.cfg, "_pwm_scaled", False):
            # the defaults were tuned on the XL430 (output % and load % ~ torque %). On the stronger XM430
            # the same force needs a smaller PWM %, and load is read as % of max current, so both the
            # output % and the load thresholds are scaled by the torque ratio. Values given explicitly
            # (CLI / gripper_cal.json) are left alone — they are taken as meant for THIS motor.
            explicit = getattr(self.cfg, "_explicit", set())
            for name in ("pwm_limit_pct", "move_pwm_pct", "grip_pwm_pct", "hold_pwm_pct", "home_pwm_pct",
                         "touch_pwm_pct", "stop_load_pct", "grasp_load_pct", "hold_load_pct"):
                v = getattr(self.cfg, name)
                if name in explicit or v is None:
                    continue
                setattr(self.cfg, name, round(v * scale, 1))
            self.cfg._pwm_scaled = True
            self.cfg.__post_init__()                     # re-apply the consistency rules (push pwm >= 1.3 x stop load)
            print(f"[config] {self.model_name}: XL430 기준 기본값을 x{scale:.2f} 로 맞췄습니다 — 출력 move {self.cfg.move_pwm_pct}% "
                  f"grip {self.cfg.grip_pwm_pct}% hold {self.cfg.hold_pwm_pct}% home/touch {self.cfg.home_pwm_pct}%, "
                  f"하드스톱 부하 {self.cfg.stop_load_pct}%, 파지 부하 {self.cfg.grasp_load_pct}% "
                  f"(명시한 값은 그대로)")
        self._log(f"연결 완료 — {self.model_name}, {self.port_name} @ {self.baudrate} bps, ID {self.dxl_id}")

    def disconnect(self) -> None:
        if self.port is not None:
            self.port.closePort()
            self.port = None

    # -------------------------------------------------------- 저수준 읽기/쓰기
    def _check(self, comm: int, err: int, what: str) -> None:
        if comm != COMM_SUCCESS:
            raise DynamixelError(f"{what}: 통신 실패 — {self.packet.getTxRxResult(comm)}")
        if err != 0:
            raise DynamixelError(f"{what}: 패킷 에러 — {self.packet.getRxPacketError(err)}")

    @staticmethod
    def _to_signed(value: int, nbytes: int) -> int:
        bits = nbytes * 8
        return value - (1 << bits) if value >= (1 << (bits - 1)) else value

    @staticmethod
    def _to_unsigned(value: int, nbytes: int) -> int:
        bits = nbytes * 8
        return value + (1 << bits) if value < 0 else value

    def read(self, name: str) -> int:
        addr, size = ADDR[name]
        if size == 1:
            value, comm, err = self.packet.read1ByteTxRx(self.port, self.dxl_id, addr)
        elif size == 2:
            value, comm, err = self.packet.read2ByteTxRx(self.port, self.dxl_id, addr)
        else:
            value, comm, err = self.packet.read4ByteTxRx(self.port, self.dxl_id, addr)
        self._check(comm, err, f"read {name}")
        return self._to_signed(value, size) if name in SIGNED_FIELDS else value

    def write(self, name: str, value: int) -> None:
        addr, size = ADDR[name]
        raw = self._to_unsigned(int(value), size) if name in SIGNED_FIELDS else int(value)
        if size == 1:
            comm, err = self.packet.write1ByteTxRx(self.port, self.dxl_id, addr, raw)
        elif size == 2:
            comm, err = self.packet.write2ByteTxRx(self.port, self.dxl_id, addr, raw)
        else:
            comm, err = self.packet.write4ByteTxRx(self.port, self.dxl_id, addr, raw)
        self._check(comm, err, f"write {name}={value}")

    def feedback(self) -> dict:
        """
        124~135 (Present PWM / Load / Velocity / Position) 를 한 패킷으로 읽는다.
        네 번 따로 읽으면 읽는 사이에 모터가 움직여 서로 다른 시점의 값이 섞이고,
        "위치는 멀리 있는데 속도는 0" 같은 모순으로 오판이 생긴다.
        연속 주소라 12바이트를 한 번에 읽어 일관된 스냅샷을 만든다.
        """
        data, comm, err = self.packet.readTxRx(self.port, self.dxl_id, 124, 12)
        self._check(comm, err, "feedback")
        b = bytes(data)
        i16 = lambda o: int.from_bytes(b[o:o + 2], "little", signed=True)
        i32 = lambda o: int.from_bytes(b[o:o + 4], "little", signed=True)
        return {
            "pwm_pct":  i16(0) / PWM_FULL_SCALE * 100,   # 124
            "load_pct": i16(2) * self.load_unit_pct,     # 126 (XL430: Present Load, XM430: Present Current)
            "vel_rpm":  i32(4) * VEL_UNIT_RPM,           # 128
            "pos_tick": i32(8),                          # 132
        }

    def reboot(self) -> None:
        """Shutdown 걸린 뒤 토크를 되살리는 유일한 방법."""
        comm, err = self.packet.reboot(self.port, self.dxl_id)
        self._check(comm, err, "reboot")
        time.sleep(0.5)
        self._closed_tick = None   # 위치 기준이 날아갔으므로 재호밍 필요

    # ------------------------------------------------------------ 토크 / 설정
    def torque(self, on: bool) -> None:
        self.write("TORQUE_ENABLE", 1 if on else 0)

    def _pct_to_pwm(self, pct: float) -> int:
        ceiling = round(self.cfg.pwm_limit_pct / 100.0 * PWM_FULL_SCALE)
        return max(0, min(ceiling, round(pct / 100.0 * PWM_FULL_SCALE)))

    def set_output_limit(self, pct: float) -> None:
        """
        Goal PWM(100) = 출력 상한. 위치 모드에서는 '토크 리미터' 로 동작한다.
        RAM 이라 토크를 켠 채로 실시간 변경 가능 → 파지력 손잡이는 이것을 쓴다.
        """
        self.write("GOAL_PWM", self._pct_to_pwm(pct))

    def setup(self) -> None:
        """EEPROM 초기 설정. 토크 OFF 상태에서만 쓸 수 있다."""
        self.torque(False)
        time.sleep(0.05)

        mode = MODE_EXTENDED_POSITION if self.cfg.use_extended_position else MODE_POSITION
        self.write("OPERATING_MODE", mode)
        self.write("PWM_LIMIT", self._pct_to_pwm(self.cfg.pwm_limit_pct))
        self.write("TEMPERATURE_LIMIT", min(72, self.cfg.temperature_limit_c + 5))
        # Shutdown: 입력전압/과열/엔코더/쇼크/과부하 전부 감시 (기본 0x34 + 전압/엔코더)
        self.write("SHUTDOWN", 0x01 | 0x04 | 0x08 | 0x10 | 0x20)

        self.torque(True)
        time.sleep(0.05)
        self.write("PROFILE_VELOCITY", max(1, round(self.cfg.profile_velocity_rpm / VEL_UNIT_RPM)))
        self.write("PROFILE_ACCEL", max(1, round(self.cfg.profile_accel_rpm2 / ACCEL_UNIT)))
        self.set_output_limit(self.cfg.move_pwm_pct)

        self._log(f"설정 완료 — 모드 {mode}, PWM 상한 {self.cfg.pwm_limit_pct:.0f} %")
        self._log(self.cfg.describe())

    # ------------------------------------------------------------------ 호밍
    def _push_to_stop(self, direction: int, timeout_s: float, label: str) -> int:
        """
        PWM 모드로 약하게 밀어 하드스톱을 찾는다. 멈춘 위치의 틱을 돌려준다.
        direction: +1 / -1 (모터 회전 부호)

        판정 기준은 '부하(Present Load)가 stop_load_pct 에 도달' 이다.
        끝까지 가면 마운트에 막히므로 그 지점의 부하 상승이 가장 확실한 신호다.
        가속 구간의 순간 스파이크를 거르려고 stop_load_hold_s 동안 유지되어야 하고,
        최소 stop_min_push_s 가 지난 뒤부터 본다.
        부하 신호가 이상할 때를 대비해 '위치 정지' 조건도 보조로 남겨 둔다.
        """
        self.torque(False)
        time.sleep(0.05)
        self.write("OPERATING_MODE", MODE_PWM)
        self.torque(True)
        time.sleep(0.05)
        self.write("GOAL_PWM", direction * self._pct_to_pwm(self.cfg.home_pwm_pct))

        t0 = time.time()
        start_pos = self.read("PRESENT_POSITION")
        last_pos = start_pos
        still_since = None
        load_since = None
        last_print = 0.0
        hit_by = None
        try:
            while True:
                time.sleep(0.05)
                fb = self.feedback()
                pos = fb["pos_tick"]
                vel_rpm = abs(fb["vel_rpm"])
                load = abs(fb["load_pct"])
                now = time.time()
                elapsed = now - t0

                # 진행 상황 표시 — 스트로크가 길면 몇십 초가 걸리므로
                # 멈춘 건지 가는 중인지 눈으로 보여야 한다.
                if self.verbose and now - last_print > 0.25:
                    last_print = now
                    moved = pos - start_pos
                    mm = (f"{abs(moved) / self.cfg.ticks_per_mm:6.1f} mm"
                          if self.cfg.is_calibrated() else "   -- mm")
                    sys.stdout.write(
                        f"\r    {label} 방향 탐색 … {moved:+7d} tick "
                        f"({moved / TICKS_PER_REV:+5.2f} rev,{mm})  "
                        f"부하 {load:5.1f}/{self.cfg.stop_load_pct:.0f}%  "
                        f"{vel_rpm:4.1f} RPM  [{elapsed:4.1f}/{timeout_s:.0f}s]  ")
                    sys.stdout.flush()

                # --- 주 판정: 부하가 임계에 도달 ---
                if elapsed >= self.cfg.stop_min_push_s and load >= self.cfg.stop_load_pct:
                    load_since = load_since or now
                    if now - load_since >= self.cfg.stop_load_hold_s:
                        hit_by = f"부하 {load:.1f}%"
                        break
                else:
                    load_since = None

                # --- 보조 판정: 위치가 멈춤 (부하 신호가 약한 경우 대비) ---
                if abs(pos - last_pos) <= 2 and vel_rpm < self.cfg.stall_velocity_rpm:
                    still_since = still_since or now
                    if now - still_since > 0.6:
                        hit_by = f"정지(부하 {load:.1f}%)"
                        break
                else:
                    still_since = None
                last_pos = pos

                if now - t0 > timeout_s:
                    if self.verbose:
                        sys.stdout.write("\n")
                    travel = pos - start_pos
                    rev = travel / TICKS_PER_REV
                    sign = "+" if travel > 0 else "-"
                    if abs(travel) < 20:
                        why = ("거의 안 움직였습니다. 토크가 안 걸렸거나 이미 그 끝에\n"
                               "     닿아 있습니다 → 반대 방향일 수 있으니 "
                               f"{'--no-invert' if self.cfg.invert_direction else '--invert'} 로 뒤집어 보세요")
                    elif vel_rpm >= self.cfg.stall_velocity_rpm:
                        why = (f"{abs(rev):.2f} 바퀴를 돌았고 '아직도 움직이는 중' 입니다\n"
                               f"     → 시간이 모자랐을 뿐입니다. "
                               f"--timeout {timeout_s * 3:.0f} 처럼 늘려서 다시 하세요")
                    else:
                        why = (f"{abs(rev):.2f} 바퀴를 계속 돌기만 했습니다. 하드스톱에 안 닿았습니다\n"
                               "     → 기구가 아직 안 붙었거나, 랙이 피니언에서 빠졌거나,\n"
                               "        이 방향으로는 막는 것이 없습니다")
                    raise DynamixelError(
                        f"{label} 방향 하드스톱을 못 찾았습니다 ({timeout_s:.0f}초 초과).\n"
                        f"  · 이동량 {sign}{abs(travel)} tick ({rev:+.2f} rev), "
                        f"현재 속도 {vel_rpm:.1f} RPM — {why}\n"
                        f"  · 현재 방향 설정: invert_direction={self.cfg.invert_direction}")
        finally:
            self.write("GOAL_PWM", 0)
            time.sleep(0.1)

        if self.verbose:
            sys.stdout.write("\n")
        tick = self.read("PRESENT_POSITION")
        self._log(f"  {label} 하드스톱 — {tick} tick ({hit_by} 로 판정)")
        return tick

    def _enter_position_mode(self) -> None:
        """
        위치 모드로 복귀하고 프로파일/출력 상한을 다시 건다.
        모드 전환 시 Present Position 이 1회전 절대값으로 리셋되므로
        기준점은 반드시 이 호출 '이후' 에 읽어야 한다.
        """
        self.torque(False)
        time.sleep(0.05)
        mode = MODE_EXTENDED_POSITION if self.cfg.use_extended_position else MODE_POSITION
        self.write("OPERATING_MODE", mode)
        self.torque(True)
        time.sleep(0.1)
        self.write("PROFILE_VELOCITY", max(1, round(self.cfg.profile_velocity_rpm / VEL_UNIT_RPM)))
        self.write("PROFILE_ACCEL", max(1, round(self.cfg.profile_accel_rpm2 / ACCEL_UNIT)))
        self.set_output_limit(self.cfg.move_pwm_pct)

    def calibrate(self, timeout_s: float = 45.0) -> dict:
        """
        양쪽 하드스톱을 모두 찾아 실제 가동 범위를 틱으로 잰다.
        피니언 모듈/잇수를 몰라도, 또는 알아도 공차가 있을 때
        이 값과 캘리퍼 실측 간격을 조합하면 정확한 tick/mm 가 나온다.

        반환: {closed_tick, open_tick, span_ticks, span_rev}
        """
        self._log("캘리브레이션 — 조 사이를 비우고 시작합니다")
        self._holding = False

        closed = self._push_to_stop(-self._sign, timeout_s, "닫는")
        self._log(f"  닫힘 하드스톱: {closed} tick")
        time.sleep(0.3)

        opened = self._push_to_stop(self._sign, timeout_s, "여는")
        self._log(f"  열림 하드스톱: {opened} tick")

        self._enter_position_mode()
        self._closed_tick = None        # 기준점이 흐트러졌으므로 재호밍 필요

        span = abs(opened - closed)
        return {
            "closed_tick": closed,
            "open_tick": opened,
            "span_ticks": span,
            "span_rev": span / TICKS_PER_REV,
        }

    # ------------------------------------------------- 전원 세션 / 호밍 생략
    def _mark_session(self) -> None:
        """호밍 직후 RAM 에 표식을 남긴다. 전원을 끄면 사라진다."""
        try:
            self.write("SESSION_MARK", SESSION_MAGIC)
        except Exception:
            pass          # 표식 실패해도 치명적이지 않다 (매번 호밍할 뿐)

    def _same_power_session(self) -> bool:
        """전원이 유지된 채인가. RAM 표식이 살아 있으면 True."""
        try:
            return self.read("SESSION_MARK") == SESSION_MAGIC
        except Exception:
            return False

    def ensure_homed(self, force: bool = False, allow_skip: bool = True,
                     timeout_s: float = 30.0, verify_open: bool = True) -> int:
        """
        필요할 때만 호밍한다.

        확장 위치 모드(4)에서는 토크를 꺼도 Present Position 이 유지되고,
        전원 재인가/REBOOT 에서만 1회전 이내 값으로 리셋된다.
        그래서 '전원이 그대로' 라면 지난번 호밍 기준을 그대로 써도 된다.
        전원이 끊겼는지는 RAM 표식(SESSION_MARK)으로 판별한다.
        """
        cal = load_cal()
        saved = cal.get("closed_tick")

        if not force and allow_skip and saved is not None and self._same_power_session():
            self._closed_tick = int(saved)
            if cal.get("open_tick") is not None:
                self._open_tick = int(cal["open_tick"])
            span = cal.get("span_ticks_measured")
            off = self._sign * (self.read("PRESENT_POSITION") - self._closed_tick)
            limit = (span * 1.05 + 50) if span else 1e9
            if -50 <= off <= limit:
                where = (f"{self.get_gap_mm():.2f} mm" if self.cfg.is_calibrated()
                         else f"{off:+d} tick")
                self._log(f"호밍 생략 — 저장된 기준 {saved} tick 재사용 (현재 {where})")
                return self._closed_tick
            self._log(f"현재 위치가 기준에서 {off:+d} tick 으로 가동 범위를 "
                      f"벗어납니다 → 다시 호밍합니다")
            self._closed_tick = None
            self._open_tick = None

        self.home(timeout_s, verify_open=verify_open)
        save_cal(quiet=True, closed_tick=self._closed_tick,
                 open_tick=self._open_tick)
        self._mark_session()
        return self._closed_tick

    # ------------------------------------------------- 하드스톱 터치 / 재보정
    def _span_ticks(self) -> int | None:
        """양 끝 사이 틱 수. 둘 중 하나라도 모르면 None."""
        if self._closed_tick is None or self._open_tick is None:
            return None
        return abs(self._open_tick - self._closed_tick)

    def _margin_ticks(self) -> int:
        """끝단에서 떼어 둘 여유. mm 환산비가 없으면 범위의 2 % 로 대신한다."""
        if self.cfg.is_calibrated():
            return int(round(self.cfg.soft_margin_mm * self.cfg.ticks_per_mm))
        span = self._span_ticks()
        return int(span * 0.02) if span else 20

    def _require_mm(self) -> None:
        """mm 명령을 쓰려면 환산비와 열림 간격이 둘 다 있어야 한다."""
        if not self.cfg.is_calibrated() or self.cfg.gap_open_mm is None:
            raise DynamixelError(
                "mm 환산이 아직 안 됩니다. home 으로 양 끝을 잰 뒤\n"
                "  python xl430_gripper.py setcal --open-mm <캘리퍼로 잰 열림 간격>\n"
                "  을 한 번 하세요. (열기/닫기/파지 자체는 mm 없이도 됩니다)")

    def touch_stop(self, which: str = "closed", timeout_s: float = 8.0) -> dict:
        """
        하드스톱까지 가볍게 눌러 그 지점의 틱을 다시 읽고 기준을 보정한다.

        위치 모드 그대로 '스톱을 지나서' 목표를 주고 출력을 낮춰 둔다.
        조는 스톱에서 멈추고 PWM 만 포화되므로, 멈춘 위치가 곧 하드스톱이다.
        PWM 모드로 전환하지 않으니 전개/전폐 동작 중에 그대로 섞어 쓸 수 있다.

        which: "closed" | "open"
        반환: {which, tick, prev_tick, drift_tick, drift_mm, span_ticks, ok}
        """
        if which not in ("closed", "open"):
            raise ValueError("which 는 'closed' 또는 'open'")
        self._require_home()
        if self._span_ticks() is None:
            raise DynamixelError("양 끝을 모르면 터치할 수 없습니다. 먼저 home() 을 하세요")

        span = self._span_ticks()
        prev = self._closed_tick if which == "closed" else self._open_tick
        # 닫힘 쪽은 -sign, 열림 쪽은 +sign 방향
        d = -self._sign if which == "closed" else self._sign
        approach = prev - d * int(span * self.cfg.approach_frac)
        beyond = prev + d * int(span * self.cfg.overshoot_frac)

        self._holding = False

        # 1단계: 스톱 조금 앞까지 정상 속도로. 느린 구간을 짧게 줄인다.
        self.set_output_limit(self.cfg.move_pwm_pct)
        self.write("GOAL_POSITION", approach)
        self.wait_until_settled(timeout_s)

        # 2단계: 출력을 낮추고 스톱 너머를 명령해 가볍게 누른다.
        # 부하가 stop_load_pct 에 도달하면 거기가 끝이다.
        self.set_output_limit(self.cfg.touch_pwm_pct)
        self.write("GOAL_POSITION", beyond)

        t0 = time.time()
        last = self.read("PRESENT_POSITION")
        still_since = None
        load_since = None
        while time.time() - t0 < timeout_s:
            time.sleep(0.05)
            fb = self.feedback()
            pos, vel, load = fb["pos_tick"], abs(fb["vel_rpm"]), abs(fb["load_pct"])
            now = time.time()
            if now - t0 >= self.cfg.stop_min_push_s and load >= self.cfg.stop_load_pct:
                load_since = load_since or now
                if now - load_since >= self.cfg.stop_load_hold_s:
                    break
            else:
                load_since = None
            if abs(pos - last) <= 2 and vel < self.cfg.stall_velocity_rpm:
                still_since = still_since or now
                if now - still_since > 0.5:
                    break
            else:
                still_since = None
            last = pos

        tick = self.read("PRESENT_POSITION")
        self.set_output_limit(self.cfg.move_pwm_pct)

        # 기준 갱신
        drift = 0 if prev is None else (tick - prev)
        if which == "closed":
            self._closed_tick = tick
            if self._open_tick is not None:
                self._open_tick += drift          # 전체가 같이 밀린 것으로 본다
        else:
            self._open_tick = tick

        drift_mm = (abs(drift) / self.cfg.ticks_per_mm
                    if self.cfg.is_calibrated() else None)
        warn_tick = (self.cfg.drift_warn_mm * self.cfg.ticks_per_mm
                     if self.cfg.is_calibrated() else span * 0.03)
        unit = f"{drift_mm:.3f} mm" if drift_mm is not None else "mm 미환산"

        r = {"which": which, "tick": tick, "prev_tick": prev,
             "drift_tick": drift, "drift_mm": drift_mm,
             "span_ticks": self._span_ticks(), "ok": True}

        if prev is not None and abs(drift) > warn_tick:
            r["ok"] = False
            self._log(f"[재보정] {which} 기준이 {drift:+d} tick ({unit}) "
                      f"틀어졌습니다 — 한 번에 바뀌기엔 큽니다. "
                      f"랙 이탈/피니언 미끄러짐을 확인하세요")
        elif prev is not None and drift != 0:
            self._log(f"[재보정] {which} {drift:+d} tick ({unit}) 보정")

        self.drift_log.append(r)
        save_cal(quiet=True, closed_tick=self._closed_tick,
                 open_tick=self._open_tick)
        return r

    def refresh_span(self) -> dict | None:
        """
        양 끝 틱을 모두 알고 있을 때 스트로크를 검산한다.
        스트로크(mm)는 캘리퍼로 잰 값이라 고정이므로, 틱 범위가 변했다면
        그건 tick/mm 가 변한 게 아니라 '기구가 변한' 신호다. 그래서 경고만 한다.
        """
        span = self._span_ticks()
        if span is None:
            return None
        stroke = self.cfg.stroke_mm
        ref = load_cal().get("span_ticks_measured")
        out = {"span_ticks": span, "ref_span_ticks": ref,
               "stroke_mm": stroke, "ticks_per_mm": None, "delta_mm": None}

        if stroke and stroke > 0:
            # mm 환산비는 '실측 틱 범위 ÷ 캘리퍼 스트로크' 로만 구한다.
            # 호밍할 때마다 새 측정값으로 갱신되므로 저절로 정확해진다.
            tpm = span / stroke
            old = self.cfg.ticks_per_mm_measured
            out["ticks_per_mm"] = tpm
            self.cfg.ticks_per_mm_measured = tpm
            save_cal(quiet=True, ticks_per_mm_measured=round(tpm, 4))
            if old and abs(tpm - old) / old > 0.02:
                self._log(f"[환산] {old:.3f} → {tpm:.3f} tick/mm 로 갱신 "
                          f"(2 % 넘게 변함 — 기구를 확인해 보세요)")
            else:
                self._log(f"[환산] {tpm:.3f} tick/mm "
                          f"(스트로크 {stroke:.2f} mm = {span} tick)")
        else:
            self._log(f"[환산] 스트로크 {span} tick. "
                      f"캘리퍼로 잰 열림 간격을 setcal --open-mm 으로 주면 "
                      f"mm 명령을 쓸 수 있습니다")

        if ref:
            dt = abs(span - ref)
            out["delta_mm"] = (dt / self.cfg.ticks_per_mm
                               if self.cfg.is_calibrated() else None)
            warn = (self.cfg.span_warn_mm * self.cfg.ticks_per_mm
                    if self.cfg.is_calibrated() else ref * 0.03)
            if dt > warn:
                shown = (f"{out['delta_mm']:.2f} mm" if out["delta_mm"] is not None
                         else f"{dt} tick")
                self._log(f"[검산] 스트로크가 기준보다 {shown} 다릅니다 "
                          f"({ref} → {span} tick). 랙/피니언 상태를 확인하세요")
        save_cal(quiet=True, span_ticks_measured=span)
        return out

    def _should_recal(self) -> bool:
        """전개/전폐 횟수를 세어 재보정할 차례인지."""
        if not self.cfg.auto_recal or self.cfg.recal_every <= 0:
            return False
        return (self._full_ops % self.cfg.recal_every) == 0

    def home(self, timeout_s: float = 30.0, verify_open: bool = True) -> int:
        """
        하드스톱을 찾아 원점을 잡는다.
        전원을 켤 때마다 한 번 실행해야 한다 (Present Position 이 리셋되므로).

        verify_open=True 이면 열림 쪽 하드스톱까지 확인해서
          · 실제 스트로크가 저장값과 맞는지 검산하고
          · 열림 기준 틱도 잡아 둔다 (이후 전개 시 재보정에 쓰임)

        ※ 반드시 조 사이를 비운 상태에서 실행할 것.
          물체가 끼어 있으면 그 물체 표면을 '완전히 닫힘'으로 기억해 버려서
          이후 모든 간격 계산이 물체 두께만큼 어긋난다.
        """
        self._log("호밍 시작 — 조 사이를 비웠는지 확인하세요")
        self._holding = False
        self._open_tick = None

        self._push_to_stop(-self._sign, timeout_s, "닫는")
        self._enter_position_mode()
        self._closed_tick = self.read("PRESENT_POSITION")
        self._log(f"  닫힘 기준 {self._closed_tick} tick "
                  f"(= 간격 {self.cfg.gap_closed_mm:.1f} mm)")

        if verify_open:
            # 열림 쪽도 부하 기준으로 끝까지 찾는다. 양 끝을 알아야
            # 틱 범위가 나오고, 그래야 mm 환산비를 실측으로 구할 수 있다.
            self._open_tick = self._push_to_stop(self._sign, timeout_s, "여는")
            self._enter_position_mode()
            self._open_tick = self.read("PRESENT_POSITION")
            self.refresh_span()

        self._log(f"호밍 완료 — 닫힘 {self._closed_tick} tick"
                  + (f", 열림 {self._open_tick} tick, 범위 {self._span_ticks()} tick"
                     if self._open_tick is not None else ""))

        # 하드스톱에 물린 상태이므로 살짝 떼어 둔다 (틱 기준)
        self.set_output_limit(self.cfg.move_pwm_pct)
        self.write("GOAL_POSITION",
                   self._closed_tick + self._sign * self._margin_ticks())
        self.wait_until_settled()
        return self._closed_tick

    # ------------------------------------------------------- 위치 <-> 간격 환산
    def _require_home(self) -> int:
        if self._closed_tick is None:
            raise DynamixelError("home() 을 먼저 실행하세요 (위치 기준점 없음)")
        return self._closed_tick

    def gap_to_tick(self, gap_mm: float) -> int:
        self._require_mm()
        base = self._require_home()
        gap_mm = max(self.cfg.gap_closed_mm,
                     min(self.cfg.gap_open_mm, gap_mm))
        delta = (gap_mm - self.cfg.gap_closed_mm) * self.cfg.ticks_per_mm
        return int(round(base + self._sign * delta))

    def tick_to_gap(self, tick: int) -> float:
        self._require_mm()
        base = self._require_home()
        return self.cfg.gap_closed_mm + self._sign * (tick - base) / self.cfg.ticks_per_mm

    def get_gap_mm(self) -> float:
        return self.tick_to_gap(self.read("PRESENT_POSITION"))

    def set_gap_mm(self, gap_mm: float) -> int:
        """소프트 리밋을 적용해 목표 간격으로 이동 명령."""
        target = self.gap_to_tick(gap_mm)
        lo = self.gap_to_tick(self.cfg.gap_closed_mm)
        hi = self.gap_to_tick(self.cfg.gap_open_mm - self.cfg.soft_margin_mm)
        target = max(min(lo, hi), min(max(lo, hi), target))
        self.write("GOAL_POSITION", target)
        return target

    # ------------------------------------------------------------ 동작 명령
    def open(self, gap_mm: float | None = None, wait: bool = True,
             touch: bool | None = None) -> dict | None:
        """
        전개. gap_mm 을 주면 그 간격까지만, 생략하면 최대로.

        최대로 여는 경우 touch=True 면 열림 하드스톱까지 눌러 기준을 재보정한다.
        어차피 끝까지 가는 동작이라 추가 시간이 거의 들지 않는다.
        """
        self._holding = False
        full = gap_mm is None
        if touch is None:
            touch = full and self._should_recal()

        if full:
            self._full_ops += 1

        r = None
        if full and touch:
            r = self.touch_stop("open")

        self.set_output_limit(self.cfg.move_pwm_pct)
        if full:
            # 끝단 기준에서 여유만큼 떼어 둔다. 전부 틱이라 mm 환산비가 없어도 된다.
            if self._open_tick is None:
                raise DynamixelError("열림 기준이 없습니다. home() 을 먼저 하세요")
            self.write("GOAL_POSITION",
                       self._open_tick - self._sign * self._margin_ticks())
        else:
            self._require_mm()
            self.set_gap_mm(gap_mm)
        if wait:
            self.wait_until_settled()
        return r

    def close(self, wait: bool = True, touch: bool | None = None) -> dict | None:
        """
        완전히 닫기 (파지가 아님).
        touch=True 면 닫힘 하드스톱까지 눌러 기준을 재보정한다.
        """
        self._holding = False
        self._full_ops += 1
        if touch is None:
            touch = self._should_recal()

        r = self.touch_stop("closed") if touch else None

        self.set_output_limit(self.cfg.move_pwm_pct)
        self.write("GOAL_POSITION",
                   self._require_home() + self._sign * self._margin_ticks())
        if wait:
            self.wait_until_settled()
        return r

    def grip(self, object_mm: float = 0.0, force_pct: float | None = None,
             timeout_s: float = 4.0) -> bool:
        """
        물체를 잡는다.
          object_mm : 물체의 대략적인 폭. 모르면 0 (완전히 닫는 방향으로 밀어붙임)
          force_pct : 파지 출력 상한 %. None 이면 cfg.grip_pwm_pct

        원리: 목표 위치를 물체보다 squeeze_mm 만큼 더 좁게 주고,
             Goal PWM 으로 출력을 제한한다. 위치 오차가 남은 채 PWM 이 포화되어
             일정한 힘으로 눌러주는 상태가 된다.
        반환: 물체를 잡았으면 True, 끝까지 닫혀버렸으면 False
        """
        force = self.cfg.grip_pwm_pct if force_pct is None else force_pct
        # 부하는 출력 상한을 넘을 수 없다. 파지 판정 임계가 force 보다 높으면
        # 영원히 발동하지 않으므로, 그 경우 임계를 force 에 맞춰 낮춘다.
        self._grip_load_threshold = min(self.cfg.grasp_load_pct, round(force * 0.6, 1))
        self._holding = False
        self.set_output_limit(force)
        target_gap = max(self.cfg.gap_closed_mm, object_mm - self.cfg.squeeze_mm)
        self.set_gap_mm(target_gap)

        t0 = time.time()
        while time.time() - t0 < timeout_s:
            time.sleep(0.05)
            if self.is_grasped():
                self._holding = True
                self.set_output_limit(self.cfg.hold_pwm_pct)   # 유지 출력으로 낮춰 발열 억제
                self._log(f"파지 — 간격 {self.get_gap_mm():.1f} mm, "
                          f"부하 {self.read('PRESENT_LOAD') * self.load_unit_pct:+.1f} %")
                return True
            if self._settled():
                break

        self.set_output_limit(self.cfg.hold_pwm_pct)
        self._log("물체를 감지하지 못했습니다 (끝까지 닫힘)")
        return False

    def release(self, gap_mm: float | None = None) -> None:
        self.open(gap_mm)

    def goto_mm(self, gap_mm: float, wait: bool = True, timeout_s: float = 5.0) -> dict:
        """
        조 간격을 지정한 mm 로 맞춘다. (물체를 무는 게 아니라 '그 폭으로 벌리기')
        반환: 결과 요약 dict
        """
        self._holding = False
        self.set_output_limit(self.cfg.move_pwm_pct)
        target_tick = self.set_gap_mm(gap_mm)
        requested = gap_mm
        clamped = self.tick_to_gap(target_tick)

        if wait:
            self.wait_until_settled(timeout_s)

        pos = self.read("PRESENT_POSITION")
        load = self.read("PRESENT_LOAD") * self.load_unit_pct
        actual = self.tick_to_gap(pos)
        err_tick = target_tick - pos
        blocked = (abs(err_tick) > self.cfg.grasp_pos_tol_ticks)
        return {
            "requested_mm": requested,
            "target_mm": clamped,
            "actual_mm": actual,
            "error_mm": abs(err_tick) / self.cfg.ticks_per_mm,
            "load_pct": load,
            "blocked": blocked,
            "clamped": abs(clamped - requested) > 0.05,
        }

    def move_mm(self, delta_mm: float, **kw) -> dict:
        """현재 간격에서 상대 이동."""
        return self.goto_mm(self.get_gap_mm() + delta_mm, **kw)

    # -------------------------------------------------------------- 상태 판정
    def _settled(self) -> bool:
        goal = self.read("GOAL_POSITION")
        pos = self.read("PRESENT_POSITION")
        vel = abs(self.read("PRESENT_VELOCITY") * VEL_UNIT_RPM)
        return abs(goal - pos) <= self.cfg.grasp_pos_tol_ticks and vel < self.cfg.stall_velocity_rpm

    def is_grasped(self) -> bool:
        """
        '물렸다' = 목표까지 못 갔는데(위치 오차 큼) 더는 안 움직이고(속도 0)
                   부하가 임계값 이상.
        파지 유지 중에는 출력이 hold_pwm_pct 로 묶여 부하 상한도 함께 내려가므로
        판정 임계도 effective_hold_load_pct 로 낮춰서 본다.
        """
        goal = self.read("GOAL_POSITION")
        pos = self.read("PRESENT_POSITION")
        vel = abs(self.read("PRESENT_VELOCITY") * VEL_UNIT_RPM)
        load = abs(self.read("PRESENT_LOAD") * self.load_unit_pct)
        threshold = (self.cfg.effective_hold_load_pct if self._holding
                     else self._grip_load_threshold)
        return (abs(goal - pos) > self.cfg.grasp_pos_tol_ticks
                and vel < self.cfg.stall_velocity_rpm
                and load >= threshold)

    def wait_until_settled(self, timeout_s: float = 5.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self._settled():
                return True
            self.check_safety()
            time.sleep(0.05)
        return False

    # ------------------------------------------------------------------ 안전
    def hardware_error(self) -> list[str]:
        bits = self.read("HARDWARE_ERROR")
        return [msg for mask, msg in HW_ERROR_BITS.items() if bits & mask]

    def check_safety(self, auto_off: bool = True) -> bool:
        """과열/하드웨어 에러를 확인. 문제가 있으면 토크를 끄고 False 반환."""
        temp = self.read("PRESENT_TEMPERATURE")
        errs = self.hardware_error()
        if errs:
            self._log(f"하드웨어 에러: {', '.join(errs)} — reboot() 필요")
            return False
        if temp >= self.cfg.temperature_limit_c:
            self._log(f"과열 {temp} C — 토크 차단")
            if auto_off:
                self.torque(False)
            return False
        return True

    def status(self) -> dict:
        return {
            "position_tick": self.read("PRESENT_POSITION"),
            "gap_mm": round(self.get_gap_mm(), 2) if self._closed_tick is not None else None,
            "load_pct": round(self.read("PRESENT_LOAD") * self.load_unit_pct, 1),
            "pwm_pct": round(self.read("PRESENT_PWM") / PWM_FULL_SCALE * 100, 1),
            "velocity_rpm": round(self.read("PRESENT_VELOCITY") * VEL_UNIT_RPM, 1),
            "voltage_v": round(self.read("PRESENT_INPUT_VOLT") * 0.1, 1),
            "temp_c": self.read("PRESENT_TEMPERATURE"),
            "moving": self.read("MOVING"),
            "hw_error": self.hardware_error(),
        }

    def shutdown(self) -> None:
        try:
            self.torque(False)
        except Exception:
            pass
        self.disconnect()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[gripper] {msg}")


# ---------------------------------------------------------------------------
# 유틸: 포트 자동 탐색 (Windows / macOS / Linux 공용)
# ---------------------------------------------------------------------------
import unicodedata

def _disp_width(s: str) -> int:
    """한글/한자는 터미널에서 두 칸을 차지한다."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, n: int) -> str:
    return s + " " * max(0, n - _disp_width(s))

# 블루투스 식별자 (한국어/영어 윈도우, macOS 모두 커버)
_BT = ("bluetooth", "bthenum", "블루투스", "rfcomm")
# 레거시 내장 시리얼 (장치가 물려 있지 않은 경우가 대부분)
_LEGACY = ("pnp0501", "통신 포트", "communications port", "/dev/ttys")


def list_serial_ports() -> list[dict]:
    """pyserial 이 보는 포트 전부를 정보와 함께."""
    try:
        import serial.tools.list_ports
    except ImportError:
        return []
    out = []
    for p in serial.tools.list_ports.comports():
        out.append({
            "device": p.device,
            "desc": (getattr(p, "description", "") or "").strip(),
            "hwid": (getattr(p, "hwid", "") or "").strip(),
            "vid": getattr(p, "vid", None),
            "pid": getattr(p, "pid", None),
        })
    return out


def _blob(p: dict) -> str:
    return f"{p['device']} {p['desc']} {p['hwid']}".lower()


def classify(p: dict) -> tuple[int, str]:
    """(순위, 사유). 순위 99 = 후보 아님. 낮을수록 먼저 시도."""
    blob = _blob(p)

    if any(x in blob for x in _BT):
        return 99, "블루투스 가상 포트"

    name = p["device"].lower()
    has_vid = p["vid"] is not None

    if not has_vid and any(x in blob for x in _LEGACY):
        return 99, "레거시/내장 시리얼"

    # CDC-ACM 계열 (OpenRB-150) 을 최우선
    if ("usbmodem" in name or "ttyacm" in name
            or "usb 직렬 장치" in blob or "usb serial device" in blob):
        return 0, "USB CDC (OpenRB-150 유력)"

    # FTDI/CH340 등 USB-시리얼 변환 칩 (U2D2 포함)
    if ("usbserial" in name or "ttyusb" in name
            or "wchusbserial" in name or "slab_usbuart" in name
            or "ftdi" in blob or "ch340" in blob or "cp210" in blob):
        return 1, "USB-시리얼 변환 (U2D2 등)"

    if has_vid:
        return 2, f"USB 장치 (VID:PID={p['vid']:04X}:{p['pid'] or 0:04X})"

    return 99, "USB 장치로 보이지 않음"


def candidate_ports() -> list[str]:
    """열어볼 만한 포트만 우선순위대로."""
    ports = list_serial_ports()

    # macOS 는 같은 장치가 tty.* / cu.* 로 둘 다 보인다.
    # 반드시 cu.*(call-out) 를 써야 한다. tty.* 는 캐리어 감지를 기다리며 멈출 수 있다.
    seen, ranked = set(), []
    for p in ports:
        dev = p["device"]
        if "/tty." in dev:
            dev = dev.replace("/tty.", "/cu.")
        if dev in seen:
            continue
        seen.add(dev)
        rank, _ = classify(p)
        if rank < 99:
            ranked.append((rank, dev))

    ranked.sort(key=lambda x: x[0])
    return [d for _, d in ranked]


def known_port() -> str:
    """자동 탐색이 실패했을 때 마지막으로 시도할 이름."""
    if sys.platform.startswith("win"):
        return "COM5"
    if sys.platform == "darwin":
        return "/dev/cu.usbmodem3101"
    return "/dev/ttyACM0"


def print_port_report() -> None:
    """포트를 못 찾았을 때 보여줄 진단. 제외된 것도 이유와 함께 보여준다."""
    ports = list_serial_ports()
    osname = ("윈도우" if sys.platform.startswith("win")
              else "맥" if sys.platform == "darwin" else "리눅스")
    print(f"\n  [{osname}에 보이는 시리얼 포트]")
    if not ports:
        print("    (하나도 없음)")
    for p in ports:
        rank, why = classify(p)
        mark = f"← 후보 {rank}순위" if rank < 99 else f"(제외: {why})"
        print(f"    {_pad(p['device'], 8)} {_pad(p['desc'][:40], 44)}{mark}")

    if sys.platform.startswith("win"):
        how = ("    4) 장치 관리자 → '포트(COM & LPT)' 에서 COM 번호 확인\n"
               "       USB 를 뽑았다 꽂으면서 새로 생기는 항목을 찾으세요\n"
               "    5) 'USB 직렬 장치' 로 보이면 정상입니다. 느낌표가 떠 있으면\n"
               "       OpenRB-150 이 CDC 로 안 잡힌 것입니다")
    elif sys.platform == "darwin":
        how = ("    4) 터미널에서 직접:  ls /dev/cu.*\n"
               "       USB 를 뽑고 한 번, 꽂고 한 번 찍어서 새로 생기는 이름을 찾으세요\n"
               "    5) 다른 USB 구멍에 꽂으면 이름이 바뀝니다 (usbmodem101 → usbmodem3101 등)")
    else:
        how = ("    4) 터미널에서 직접:  ls /dev/ttyACM* /dev/ttyUSB*\n"
               "    5) 권한 문제일 수 있습니다:  sudo usermod -aG dialout $USER  (재로그인 필요)")
    print(f"""
  확인 순서:
    1) 보드 초록 PWR LED 가 켜져 있는가  (꺼져 있으면 전원 문제)
    2) USB-C 케이블이 데이터용인가       (충전 전용 케이블이 흔한 원인)
    3) Dynamixel Wizard 가 떠 있는가     (포트를 잡고 있으면 파이썬이 못 엶)
{how}""")

def auto_port() -> str:
    """가장 그럴듯한 포트 하나. 못 찾으면 OS 별 마지막 확인값."""
    found = candidate_ports()
    return found[0] if found else known_port()


# ---------------------------------------------------------------------------
# 유틸: 포트/보레이트/ID 스캔
# ---------------------------------------------------------------------------
def scan(ports: list[str] | None = None,
         baudrates=(57600, 1000000, 115200, 2000000, 3000000),
         id_range=range(0, 254)) -> list[tuple]:
    """
    OMX 세트에서 떼어온 모터는 공장 기본값(ID 1 / 57600)이 아니라
    ID 11~13 / 1 Mbps 로 설정되어 있을 가능성이 높다. 그래서 전수 스캔이 필요하다.
    """
    if ports is None:
        ports = candidate_ports()
        print(f"검사할 포트: {ports or '없음'}")
        if not ports:
            print_port_report()
            return []

    found = []
    packet = PacketHandler(2.0)
    for port_name in ports:
        handler = PortHandler(port_name)
        try:
            opened = handler.openPort()
        except Exception as e:          # 다른 프로그램이 잡고 있는 포트(Arduino 시리얼 모니터 등)는 건너뛴다
            opened, e_msg = False, e
        if not opened:
            print(f"  {port_name}: 열기 실패 (권한? 사용중?)")
            continue
        for baud in baudrates:
            if not handler.setBaudRate(baud):
                continue
            for dxl_id in id_range:
                model, comm, err = packet.ping(handler, dxl_id)
                if comm == COMM_SUCCESS:
                    name = MODEL_NUMBERS.get(model, f"model {model}")
                    print(f"  발견: {port_name} @ {baud} bps, ID {dxl_id} ({name})")
                    found.append((port_name, baud, dxl_id, model))
        handler.closePort()
    if not found:
        print("찾지 못했습니다. 전원(12V), 케이블, OpenRB-150 의 usb_to_dynamixel 펌웨어를 확인하세요.")
    return found


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_move(r: dict) -> None:
    """goto_mm / move_mm 결과를 한 줄로."""
    tag = "!" if r["blocked"] else "✓"
    line = (f"  {tag} 목표 {r['target_mm']:6.2f} mm → 실제 {r['actual_mm']:6.2f} mm  "
            f"(오차 {r['error_mm']:.2f} mm, 부하 {r['load_pct']:+.1f} %)")
    if r["clamped"]:
        line += f"\n    ※ 요청 {r['requested_mm']:.2f} mm 는 가동 범위 밖이라 잘렸습니다"
    if r["blocked"]:
        line += "\n    ※ 목표까지 못 갔습니다 — 뭔가에 막혔거나 스트로크 끝입니다"
    print(line)


JOG_MM_HELP = """
  <숫자>      그 간격으로 벌리기        예)  10    → 조 간격 10 mm
  +<숫자>     현재에서 더 벌리기        예)  +2
  -<숫자>     현재에서 더 좁히기        예)  -2
  g <폭>      그 폭의 물체를 잡기       예)  g 22
  f <퍼센트>  파지력(출력 상한) 변경    예)  f 15
  o / c       완전히 열기 / 닫기
  s           현재 상태
  h           도움말
  q           종료
"""


def jog_mm(g: XL430Gripper, args, TMO: float = 30.0,
           HOME_FORCE: bool = False, HOME_SKIP: bool = True) -> int:
    """mm 단위 대화형 모드. 터미널에서 간격을 입력하면 그만큼 벌어진다."""
    if not g.cfg.ticks_per_mm_measured:
        print("[주의] 실측 tick/mm 가 없습니다. 지금은 모듈/잇수 이론값으로 환산합니다.\n"
              "       calibrate → setcal 을 먼저 하면 mm 가 실제와 맞습니다.\n")
    g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)
    lo = g.cfg.gap_closed_mm
    hi = g.cfg.gap_open_mm - g.cfg.soft_margin_mm
    print(f"\n  가동 범위 {lo:.1f} ~ {hi:.1f} mm   "
          f"({g.cfg.ticks_per_mm:.2f} tick/mm, "
          f"{'실측' if g.cfg.ticks_per_mm_measured else '이론'})")
    print(JOG_MM_HELP)

    force = g.cfg.grip_pwm_pct
    while True:
        try:
            raw = input(f"[{g.get_gap_mm():6.2f} mm | 파지력 {force:.0f}%] 간격> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            continue
        low = raw.lower()

        if low in ("q", "quit", "exit"):
            return 0
        if low in ("h", "help", "?"):
            print(JOG_MM_HELP); continue
        if low == "s":
            st = g.status()
            print("  " + "  ".join(f"{k}={v}" for k, v in st.items())); continue
        if low == "o":
            g.open(); _print_move(g.goto_mm(hi, wait=False)); continue
        if low == "c":
            g.close(); print(f"  닫음 — 현재 {g.get_gap_mm():.2f} mm"); continue
        if low.startswith("f"):
            try:
                force = max(0.0, min(g.cfg.pwm_limit_pct, float(low[1:].strip())))
            except ValueError:
                print("  사용법: f 15"); continue
            print(f"  파지력 → {force:.0f} %  "
                  f"(스톨 토크 약 {1.4 * force / 100:.2f} N·m)"); continue
        if low.startswith("g"):
            try:
                w = float(low[1:].strip())
            except ValueError:
                print("  사용법: g 22   (폭 22 mm 물체 잡기)"); continue
            ok = g.grip(object_mm=w, force_pct=force)
            print(f"  파지 {'성공' if ok else '실패(물체 없음)'} — "
                  f"현재 {g.get_gap_mm():.2f} mm"); continue

        try:
            val = float(raw)
        except ValueError:
            print(f"  '{raw}' 를 못 읽었습니다. h 로 도움말."); continue

        r = g.move_mm(val) if raw[0] in "+-" else g.goto_mm(val)
        _print_move(r)


def run_cycles(g: XL430Gripper, count: int, object_mm: float | None,
               dwell: float = 0.3) -> int:
    """
    전개·전폐를 반복하면서 하드스톱으로 기준을 계속 재보정한다.
    연속 운전 중 드리프트가 쌓이는지 확인하는 용도.
    """
    print(f"\n  {count} 사이클 시작 "
          f"(재보정: {'매 ' + str(g.cfg.recal_every) + ' 사이클' if g.cfg.auto_recal else '꺼짐'})")
    print(f"  {'회차':>4} {'동작':<6} {'간격[mm]':>9} {'보정[tick]':>11} "
          f"{'누적[mm]':>9} {'부하[%]':>8}")
    print("  " + "─" * 56)

    cumulative = 0
    t0 = time.time()
    worst = 0.0
    try:
        for i in range(1, count + 1):
            r = g.open()
            gap = g.get_gap_mm()
            d = r["drift_tick"] if r else 0
            cumulative += d
            worst = max(worst, abs(r["drift_mm"]) if r else 0.0)
            print(f"  {i:>4} {'열기':<6} {gap:>9.2f} {d:>+11d} "
                  f"{cumulative / g.cfg.ticks_per_mm:>+9.3f} "
                  f"{g.read('PRESENT_LOAD') * g.load_unit_pct:>8.1f}")
            time.sleep(dwell)

            if object_mm:
                ok = g.grip(object_mm=object_mm)
                print(f"  {'':>4} {'파지':<6} {g.get_gap_mm():>9.2f} "
                      f"{'':>11} {'':>9} {'성공' if ok else '실패':>8}")
                time.sleep(dwell)

            r = g.close()
            gap = g.get_gap_mm()
            d = r["drift_tick"] if r else 0
            cumulative += d
            worst = max(worst, abs(r["drift_mm"]) if r else 0.0)
            print(f"  {i:>4} {'닫기':<6} {gap:>9.2f} {d:>+11d} "
                  f"{cumulative / g.cfg.ticks_per_mm:>+9.3f} "
                  f"{g.read('PRESENT_LOAD') * g.load_unit_pct:>8.1f}")
            time.sleep(dwell)

            if not g.check_safety():
                print("\n  안전 점검에서 중단되었습니다.")
                return 1
    except KeyboardInterrupt:
        print("\n  사용자 중단")

    el = time.time() - t0
    drifts = [abs(x["drift_mm"]) for x in g.drift_log if x["prev_tick"] is not None]
    print("  " + "─" * 56)
    print(f"  소요 {el:.1f} 초, 재보정 {len(drifts)} 회")
    if drifts:
        print(f"  보정량  평균 {sum(drifts)/len(drifts):.3f} mm  "
              f"최대 {max(drifts):.3f} mm")
        print(f"  누적 이동 기준점 {cumulative:+d} tick "
              f"({cumulative / g.cfg.ticks_per_mm:+.3f} mm)")
        if max(drifts) > g.cfg.drift_warn_mm:
            print("  ※ 한 번에 크게 튄 적이 있습니다 — 기구를 점검하세요")
        else:
            print("  ※ 보정량이 작습니다 — 기구가 안정적입니다")
    g.refresh_span()
    return 0


def _build_gripper(args) -> XL430Gripper:
    """
    CLI 에서 '실제로 준' 값만 반영한다.
    예전에는 argparse 기본값을 무조건 넘겨서, 파일 안의 GripperConfig 기본값을
    직접 고쳐도 CLI 기본값이 그걸 덮어써 버렸다 (invert_direction 이 대표적).
    이제 생략한 옵션은 GripperConfig 의 기본값이 그대로 쓰인다.

    우선순위:  파일 안 GripperConfig 기본값  <  gripper_cal.json  <  CLI 옵션
    """
    kw = cal_config()              # 저장된 캘리브레이션 중 설정 항목만
    if kw:
        print(f"[cal] {CAL_FILE} 적용: "
              + ", ".join(f"{k.replace('_mm_measured','').replace('_direction','')}={v}"
                          for k, v in kw.items()))

    for arg_name, field in (("closed_mm", "gap_closed_mm"),
                            ("open_mm", "gap_open_mm"),
                            ("stop_load", "stop_load_pct"),
                            ("auto_recal", "auto_recal"),
                            ("recal_every", "recal_every"),
                            ("invert", "invert_direction"),
                            ("tick_per_mm", "ticks_per_mm_measured")):
        val = getattr(args, arg_name, None)
        if val is not None:
            kw[field] = val        # CLI 가 최우선

    cfg = GripperConfig(**kw)
    cfg._explicit = set(kw)
    if cfg.invert_direction:
        print("[config] 방향 반전 적용 (invert_direction=True)")
    g = XL430Gripper(args.port, args.baud, args.id, cfg)
    g.connect()
    g.setup()
    return g


def main() -> int:
    p = argparse.ArgumentParser(description="XL430-W250-T 랙앤피니언 그리퍼 제어")
    p.add_argument("command",
                   choices=["scan", "calibrate", "setcal", "home", "gap", "jog",
                            "open", "close", "grip", "cycle", "monitor", "demo"])
    p.add_argument("--port", default=None,
                   help="생략하면 자동 탐색. macOS: /dev/cu.usbmodem*, "
                        "Linux: /dev/ttyACM0(OpenRB-150) 또는 /dev/ttyUSB0(U2D2), Windows: COMx")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUDRATE)
    p.add_argument("--id", type=int, default=DEFAULT_ID)
    # 아래 옵션들은 기본값이 None 이다. 생략하면 파일 안 GripperConfig 의 값을 쓴다.
    p.add_argument("--stop-load", type=float, default=None,
                   help="하드스톱 판정 부하 [%%] (기본 10)")
    p.add_argument("--open-mm", type=float, default=None,
                   help="열림 하드스톱에서의 조 간격 [mm] (캘리퍼 실측)")
    p.add_argument("--closed-mm", type=float, default=None,
                   help="닫힘 하드스톱에서의 조 간격 [mm] (캘리퍼 실측, 보통 0)")
    p.add_argument("--mm", type=float, default=None, help="gap 명령의 목표 간격 [mm]")
    p.add_argument("--rel", action="store_true",
                   help="--mm 을 절대값이 아니라 현재에서의 상대 이동으로 해석")
    p.add_argument("--count", type=int, default=10, help="cycle 명령의 반복 횟수")
    p.add_argument("--no-recal", dest="auto_recal", action="store_false", default=None,
                   help="전개/전폐 시 하드스톱 재보정을 끕니다")
    p.add_argument("--recal-every", type=int, default=None,
                   help="N 번의 전개·전폐마다 재보정 (1=매번, 기본 1)")
    p.add_argument("--no-verify-open", dest="verify_open", action="store_false",
                   default=True, help="호밍할 때 열림 쪽 하드스톱 확인을 건너뜁니다")
    p.add_argument("--rehome", action="store_true",
                   help="저장된 기준을 무시하고 하드스톱을 다시 찾습니다")
    p.add_argument("--timeout", type=float, default=None,
                   help="하드스톱 탐색 제한시간 [초]. 스트로크가 길면 늘리세요 "
                        "(home 기본 30, calibrate 기본 45)")
    p.add_argument("--object-mm", type=float, default=0.0, help="잡을 물체 폭 [mm]")
    p.add_argument("--force", type=float, default=None, help="파지 출력 상한 [%%]")
    p.add_argument("--invert", dest="invert", action="store_true", default=None,
                   help="닫는 방향 반전 (호밍이 반대로 가면 이것)")
    p.add_argument("--no-invert", dest="invert", action="store_false",
                   help="파일에서 True 로 바꿔둔 반전을 이번 실행만 끄기")
    p.add_argument("--tick-per-mm", type=float, default=None,
                   help="calibrate 로 구한 실측값. 주면 모듈/잇수 계산 대신 이걸 씁니다")
    args = p.parse_args()

    if args.command == "scan":
        scan([args.port] if args.port else None)
        return 0

    if args.command == "setcal":
        # 모터를 건드리지 않는다. calibrate 가 저장한 틱 범위 + 캘리퍼 실측값으로
        # tick/mm 를 계산해 저장한다.
        saved = {}
        try:
            import json, os
            p = _cal_path()
            if os.path.exists(p):
                saved = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
        span = saved.get("span_ticks_measured")
        if span is None:
            print("먼저 home 을 실행하세요. 양쪽 하드스톱 사이 틱 수가 필요합니다.")
            print("  python xl430_gripper.py home"
                  + (" --invert" if args.invert else ""))
            return 1
        if args.open_mm is None:
            print("열림 하드스톱에서의 조 간격을 캘리퍼로 재서 넘기세요.")
            print("  python xl430_gripper.py setcal --open-mm 52")
            print("  (조가 완전히 닫혔을 때 0 이 아니면 --closed-mm 도 함께)")
            print(f"  현재 저장된 틱 범위: {span} tick")
            return 1
        closed_mm = (args.closed_mm if args.closed_mm is not None
                     else saved.get("gap_closed_mm", 0.0))
        stroke = args.open_mm - closed_mm
        if stroke <= 0:
            print(f"열림({args.open_mm})이 닫힘({closed_mm})보다 커야 합니다.")
            return 1
        tpm = span / stroke
        print(f"\n  틱 범위 {span} tick ÷ 스트로크 {stroke:.2f} mm = "
              f"{tpm:.3f} tick/mm")
        print(f"  분해능: 1 tick = {1/tpm:.4f} mm")
        print("  ※ 이후 home 을 할 때마다 실측 틱 범위로 자동 갱신됩니다\n")
        save_cal(ticks_per_mm_measured=round(tpm, 4),
                 gap_closed_mm=closed_mm,
                 gap_open_mm=args.open_mm,
                 invert_direction=args.invert if args.invert is not None
                 else saved.get("invert_direction"))
        print("\n이제 mm 로 명령할 수 있습니다:")
        print("  python xl430_gripper.py gap --mm 10")
        print("  python xl430_gripper.py jog")
        return 0

    if args.port is None:
        args.port = auto_port()
        print(f"[port] 자동 선택: {args.port}  (다르면 --port 로 지정)")

    # 하드스톱 탐색 제한시간. calibrate 는 양쪽을 다 찾으므로 더 넉넉하게.
    TMO = args.timeout if args.timeout is not None else (
        45.0 if args.command == "calibrate" else 30.0)

    # 호밍 정책. 'home' 명령은 호밍이 목적이므로 항상 새로 잡는다.
    HOME_FORCE = bool(args.rehome) or args.command == "home"
    HOME_SKIP = not args.rehome

    g = _build_gripper(args)
    try:
        if args.command == "calibrate":
            r = g.calibrate(timeout_s=TMO)
            span, rev = r["span_ticks"], r["span_rev"]
            print(f"""
┌─ 캘리브레이션 결과 ─────────────────────────────────
│  닫힘 하드스톱   {r['closed_tick']:>8d} tick
│  열림 하드스톱   {r['open_tick']:>8d} tick
│  전체 가동 범위  {span:>8d} tick  ({rev:.3f} 회전)
└──────────────────────────────────────────────────

다음 단계 — 조가 완전히 열렸을 때의 간격을 캘리퍼로 재서 넘기세요:

  python xl430_gripper.py setcal --open-mm <실측값>{" --invert" if g.cfg.invert_direction else ""}

  (완전히 닫혔을 때 0 이 아니면 --closed-mm 도 함께)

mm 환산비는 '이 틱 범위 ÷ 캘리퍼 스트로크' 로만 정해집니다.
모듈·잇수 이론값은 쓰지 않습니다. 이후 home 할 때마다 자동 갱신됩니다.""")
            save_cal(span_ticks_measured=span, invert_direction=g.cfg.invert_direction)

        elif args.command == "gap":
            if args.mm is None:
                print("사용법:  gap --mm 10          (조 간격을 10 mm 로)")
                print("         gap --mm 2 --rel    (현재에서 2 mm 더 벌리기)")
                return 1
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)
            r = g.move_mm(args.mm) if args.rel else g.goto_mm(args.mm)
            _print_move(r)

        elif args.command == "cycle":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)
            return run_cycles(g, args.count, args.object_mm or None)

        elif args.command == "jog":
            return jog_mm(g, args, TMO, HOME_FORCE, HOME_SKIP)

        elif args.command == "home":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)

        elif args.command == "monitor":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)
            print("Ctrl+C 로 종료")
            while True:
                print("  ".join(f"{k}={v}" for k, v in g.status().items()))
                time.sleep(0.3)

        elif args.command == "open":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open); g.open()

        elif args.command == "close":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open); g.close()

        elif args.command == "grip":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open); g.open()
            time.sleep(0.3)
            ok = g.grip(object_mm=args.object_mm, force_pct=args.force)
            print(f"파지 결과: {ok}")
            print(g.status())

        elif args.command == "demo":
            g.ensure_homed(force=HOME_FORCE, allow_skip=HOME_SKIP, timeout_s=TMO,
                           verify_open=args.verify_open)
            for i in range(3):
                print(f"--- 사이클 {i + 1} ---")
                g.open()
                time.sleep(0.5)
                grasped = g.grip(object_mm=args.object_mm, force_pct=args.force)
                print(f"  잡음={grasped}  상태={g.status()}")
                time.sleep(1.0)
            g.open()

    except KeyboardInterrupt:
        print("\n중단")
    except DynamixelError as e:
        # 사용 방법 문제(미보정 등)는 traceback 대신 안내문으로 보여준다
        print(f"\n{e}")
        return 1
    finally:
        g.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
