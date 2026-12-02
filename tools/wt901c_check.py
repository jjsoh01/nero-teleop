#!/usr/bin/env python3
"""
WT901C 연결 확인 / 실시간 각도 모니터 / 영점 캘리브레이션

사용법:
    python wt901c_check.py --list          # 연결된 시리얼 포트 목록
    python wt901c_check.py                 # 자동 탐지 후 실시간 모니터
    python wt901c_check.py -p COM5         # 포트 직접 지정
    python wt901c_check.py -p /dev/ttyUSB0 -b 115200
    python wt901c_check.py --raw           # 원시 바이트 덤프 (파싱 안 될 때 진단용)
    python wt901c_check.py --zero          # 영점(마운팅 오프셋) 측정
    python wt901c_check.py --settle        # 정지 후 평균 측정 (실전용)
    python wt901c_check.py --set-rate 200 --set-bandwidth 98      # 출력 200 Hz (제어 루프용)
    python wt901c_check.py --set-baud 115200                       # 9600이면 200 Hz 불가
    python wt901c_check.py --outputs accel gyro angle              # 패킷 종류 제한 (대역폭 절약)
    python wt901c_check.py --six-axis                              # 지자기 미사용 (모터 옆에서 권장)
    python wt901c_check.py --vertical                              # 센서를 세워 달았을 때 (Euler 표시용)

출력 레이트 메모:
    기본값은 10 Hz / 필터 대역폭 20 Hz. 100 Hz 제어 루프에서 쓰려면 rate 100~200,
    bandwidth 98 이상(20 Hz면 샘플이 반복됨), 보드레이트 115200 이상이어야 한다.
    설정은 unlock → 레지스터 쓰기 → save 순서로 플래시에 저장된다.

필요 패키지:
    pip install pyserial
"""

import sys
import time
import struct
import argparse
from collections import deque

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial이 설치되어 있지 않습니다.  ->  pip install pyserial")


HEADER = 0x55
PKT_LEN = 11

# WitMotion이 쓰는 보드레이트 후보 (기본값 115200이 맨 앞)
BAUD_CANDIDATES = [115200, 9600, 230400, 57600, 38400, 19200]

PKT_TYPES = {
    0x50: "time", 0x51: "accel", 0x52: "gyro", 0x53: "angle",
    0x54: "mag", 0x56: "pressure", 0x59: "quaternion",
}

# ---- 설정 레지스터 (WitMotion 표준 프로토콜; 데이터시트와 대조할 것) ----
REG_SAVE, REG_RSW, REG_RRATE, REG_BAUD, REG_BANDWIDTH, REG_DIRECTION, REG_AXIS6 = 0x00, 0x02, 0x03, 0x04, 0x1F, 0x23, 0x24
RRATE_CODES = {10: 0x06, 20: 0x07, 50: 0x08, 100: 0x09, 200: 0x0B}
BAUD_CODES = {4800: 0x01, 9600: 0x02, 19200: 0x03, 38400: 0x04, 57600: 0x05,
              115200: 0x06, 230400: 0x07}
BANDWIDTH_CODES = {256: 0x00, 188: 0x01, 98: 0x02, 42: 0x03, 20: 0x04, 10: 0x05, 5: 0x06}
RSW_BITS = {"time": 0, "accel": 1, "gyro": 2, "angle": 3, "mag": 4, "port": 5,
            "pressure": 6, "lonlat": 7, "gps": 8, "quat": 9}


# ---------------------------------------------------------------- 파서

class WitParser:
    """시리얼 스트림에서 11바이트 패킷을 뽑아내는 버퍼 파서.

    바이트 단위로 read() 하지 않고 덩어리로 받아 버퍼에서 처리한다.
    (바이트 단위 read는 느리고 타임아웃 처리가 까다로움)
    """

    def __init__(self):
        self.buf = bytearray()
        self.good = 0
        self.bad = 0

    def feed(self, data: bytes):
        """새 바이트를 넣고, 완성된 패킷 리스트를 반환."""
        self.buf.extend(data)
        packets = []

        while len(self.buf) >= PKT_LEN:
            if self.buf[0] != HEADER:
                del self.buf[0]          # 헤더 찾을 때까지 한 바이트씩 전진
                continue

            pkt = bytes(self.buf[:PKT_LEN])
            if (sum(pkt[:10]) & 0xFF) != pkt[10]:
                self.bad += 1
                del self.buf[0]          # 체크섬 실패 -> 재동기화
                continue

            del self.buf[:PKT_LEN]
            self.good += 1
            packets.append(pkt)

        # 버퍼가 비정상적으로 커지면(= 동기화 실패) 잘라낸다
        if len(self.buf) > 4096:
            del self.buf[:-PKT_LEN]

        return packets


def decode(pkt: bytes):
    """패킷 -> (종류, 값 튜플)"""
    ptype = pkt[1]
    v = struct.unpack("<hhhh", pkt[2:10])

    if ptype == 0x53:   # 각도
        return "angle", (v[0] / 32768 * 180,    # roll  (X)
                         v[1] / 32768 * 180,    # pitch (Y)
                         v[2] / 32768 * 180)    # yaw   (Z)

    if ptype == 0x51:   # 가속도 (g) + 온도
        return "accel", (v[0] / 32768 * 16,
                         v[1] / 32768 * 16,
                         v[2] / 32768 * 16,
                         v[3] / 100.0)

    if ptype == 0x52:   # 각속도 (deg/s)
        return "gyro", (v[0] / 32768 * 2000,
                        v[1] / 32768 * 2000,
                        v[2] / 32768 * 2000)

    return PKT_TYPES.get(ptype, f"0x{ptype:02X}"), v


# ---------------------------------------------------------------- 포트 탐색

IS_MAC = sys.platform == "darwin"


def usable_ports():
    """플랫폼별로 못 쓰는 포트를 걸러낸 [(장치경로, 설명)] 목록.

    macOS 주의: 같은 장치가 /dev/tty.xxx 와 /dev/cu.xxx 두 개로 보인다.
    tty.* 는 캐리어 신호(DCD)를 기다리며 open()에서 멈춰버릴 수 있으므로
    반드시 cu.* (callout) 쪽을 써야 한다. 여기서 자동으로 변환한다.
    """
    seen = set()
    out = []

    for p in list_ports.comports():
        dev = p.device
        desc = f"{p.description or ''} {p.manufacturer or ''}".strip()

        if "bluetooth" in dev.lower() or "bluetooth" in desc.lower():
            continue

        if IS_MAC and dev.startswith("/dev/tty."):
            dev = "/dev/cu." + dev[len("/dev/tty."):]

        if dev in seen:
            continue
        seen.add(dev)
        out.append((dev, desc))

    return out


def show_ports():
    ports = usable_ports()
    if not ports:
        print("쓸 만한 시리얼 포트를 찾지 못했습니다.")
        print("  - 케이블이 꽂혀 있는지 확인")
        print("  - CH340 / CP2102 / FTDI 드라이버 확인")
        if IS_MAC:
            print("  - 터미널에서 직접 확인:  ls /dev/cu.*")
        return

    print(f"발견된 포트 {len(ports)}개:\n")
    for dev, desc in ports:
        print(f"  {dev:<28} {desc}")

    print("\nCH340 / CP210x / FTDI / usbserial 이 붙은 게 보통 USB 변환 케이블입니다.")
    if IS_MAC:
        print("macOS에서는 tty.* 가 아니라 cu.* 를 써야 합니다 (자동 처리됨).")


def guess_port():
    """USB-시리얼 변환칩으로 보이는 포트를 추측."""
    keywords = ("ch340", "ch341", "ch910", "cp210", "ft232", "ftdi",
                "usb serial", "usb-serial", "usb2.0-serial", "silicon labs",
                "prolific", "pl2303", "usbserial", "usbmodem", "wchusbserial")

    ports = usable_ports()

    for dev, desc in ports:
        text = f"{dev} {desc}".lower()
        if any(k in text for k in keywords):
            return dev

    return ports[0][0] if ports else None


def try_baud(port, baud, seconds=1.2):
    """해당 보드레이트로 유효 패킷이 들어오는지 확인. 패킷 수 반환."""
    try:
        with serial.Serial(port, baud, timeout=0.1) as ser:
            time.sleep(0.2)
            ser.reset_input_buffer()
            parser = WitParser()
            deadline = time.time() + seconds
            while time.time() < deadline:
                data = ser.read(512)
                if data:
                    parser.feed(data)
            return parser.good
    except serial.SerialException:
        return -1        # 포트 열기 실패


def autodetect(port):
    """보드레이트 자동 탐지."""
    print(f"[{port}] 보드레이트 탐지 중", end="", flush=True)
    for baud in BAUD_CANDIDATES:
        n = try_baud(port, baud)
        if n < 0:
            print(f"\n포트를 열 수 없습니다: {port}")
            print("  - 다른 프로그램이 포트를 잡고 있지 않은지 확인")
            if IS_MAC:
                print("  - tty.* 가 아니라 cu.* 인지 확인 (ls /dev/cu.*)")
                print("  - 드라이버 확인: 시스템 정보 > USB 에 장치가 보이는지")
            else:
                print("  - Linux라면:  sudo usermod -aG dialout $USER  후 재로그인")
            return None
        print(".", end="", flush=True)
        if n > 5:
            print(f"  -> {baud} bps ({n}개 패킷 수신)")
            return baud
    print("  -> 실패")
    return None


# ---------------------------------------------------------------- 동작 모드

def mode_raw(port, baud):
    """원시 바이트 덤프. 파싱이 안 될 때 뭐가 오는지 직접 보는 용도."""
    print(f"{port} @ {baud} bps  원시 데이터 (Ctrl+C 종료)\n")
    with serial.Serial(port, baud, timeout=0.5) as ser:
        ser.reset_input_buffer()
        try:
            while True:
                data = ser.read(33)      # 11바이트 * 3
                if data:
                    print(" ".join(f"{b:02X}" for b in data))
                else:
                    print("(수신 없음)")
        except KeyboardInterrupt:
            print("\n종료")


def mode_monitor(port, baud):
    """실시간 각도 모니터."""
    print(f"{port} @ {baud} bps  실시간 모니터 (Ctrl+C 종료)\n")
    print("  ※ yaw는 지자기 기반이라 로봇암 근처에서는 신뢰할 수 없습니다.")
    print("     6축 모드로 설정했다면 yaw는 자유 드리프트합니다. 정상입니다.\n")

    angle = (0.0, 0.0, 0.0)
    accel = (0.0, 0.0, 0.0, 0.0)
    stamps = deque(maxlen=100)

    with serial.Serial(port, baud, timeout=0.1) as ser:
        ser.reset_input_buffer()
        parser = WitParser()
        last_draw = 0.0

        try:
            while True:
                data = ser.read(512)
                if data:
                    for pkt in parser.feed(data):
                        kind, val = decode(pkt)
                        if kind == "angle":
                            angle = val
                            stamps.append(time.time())
                        elif kind == "accel":
                            accel = val

                now = time.time()
                if now - last_draw < 0.1:
                    continue
                last_draw = now

                # 각도 패킷 수신율
                hz = 0.0
                if len(stamps) > 1:
                    span = stamps[-1] - stamps[0]
                    if span > 0:
                        hz = (len(stamps) - 1) / span

                total = parser.good + parser.bad
                err = 100.0 * parser.bad / total if total else 0.0
                mag = (accel[0] ** 2 + accel[1] ** 2 + accel[2] ** 2) ** 0.5

                sys.stdout.write(
                    f"\rroll {angle[0]:+8.3f}°  pitch {angle[1]:+8.3f}°  "
                    f"yaw {angle[2]:+8.3f}°  |  |a| {mag:5.3f}g  "
                    f"{accel[3]:4.1f}°C  |  {hz:5.1f}Hz  체크섬오류 {err:4.1f}%   "
                )
                sys.stdout.flush()

        except KeyboardInterrupt:
            print("\n\n종료")
            print(f"수신 패킷 {parser.good}개, 체크섬 실패 {parser.bad}개")


def collect(port, baud, n=100, timeout=5.0):
    """각도 패킷 n개를 모아서 리스트로 반환."""
    samples = []
    with serial.Serial(port, baud, timeout=0.1) as ser:
        time.sleep(0.05)
        ser.reset_input_buffer()          # 낡은 데이터 버리기 (중요)
        parser = WitParser()
        deadline = time.time() + timeout
        while len(samples) < n and time.time() < deadline:
            data = ser.read(512)
            if not data:
                continue
            for pkt in parser.feed(data):
                kind, val = decode(pkt)
                if kind == "angle":
                    samples.append(val)
    return samples


def stats(samples, idx):
    col = [s[idx] for s in samples]
    mean = sum(col) / len(col)
    var = sum((x - mean) ** 2 for x in col) / len(col)
    return mean, var ** 0.5, min(col), max(col)


def mode_zero(port, baud):
    """마운팅 오프셋 측정.

    팔을 최대한 접어서 처짐이 거의 없는 자세에 둔 상태로 실행하세요.
    여기서 나온 값이 '센서를 비뚤게 붙인 만큼'이고, 실제 처짐을 계산할 때
    이 값을 빼야 합니다.
    """
    print("팔을 베이스 가까이 접은 자세(처짐 ≈ 0)로 고정하세요.")
    input("준비되면 Enter를 누르세요... ")
    print("측정 중...")

    samples = collect(port, baud, n=200, timeout=10.0)
    if len(samples) < 20:
        print(f"샘플이 부족합니다 ({len(samples)}개). 연결을 확인하세요.")
        return

    print(f"\n샘플 {len(samples)}개\n")
    for i, name in enumerate(("roll ", "pitch", "yaw  ")):
        mean, sd, lo, hi = stats(samples, i)
        print(f"  {name}  평균 {mean:+8.4f}°   표준편차 {sd:.4f}°   "
              f"범위 {hi - lo:.4f}°")

    r_mean = stats(samples, 0)[0]
    p_mean = stats(samples, 1)[0]
    print(f"\n마운팅 오프셋으로 저장할 값:")
    print(f"    ROLL_OFFSET  = {r_mean:+.4f}")
    print(f"    PITCH_OFFSET = {p_mean:+.4f}")

    sd_p = stats(samples, 1)[1]
    print(f"\n  pitch 표준편차가 {sd_p:.4f}° 입니다.", end=" ")
    if sd_p < 0.05:
        print("아주 좋습니다. 1~3° 처짐 측정에 충분합니다.")
    elif sd_p < 0.2:
        print("쓸 만합니다. 평균을 내면 더 좋아집니다.")
    else:
        print("노이즈가 큽니다 — 진동이 남아있거나 모터가 켜져 있는지 확인하세요.")


def mode_settle(port, baud, wait=0.4, n=50):
    """정지 후 평균 측정. 실제 보상 루프에서 쓸 형태."""
    print(f"정지 대기 {wait}초 → 샘플 {n}개 평균\n")
    try:
        while True:
            input("측정하려면 Enter (Ctrl+C 종료)... ")
            time.sleep(wait)
            samples = collect(port, baud, n=n, timeout=5.0)
            if len(samples) < 5:
                print("  샘플 부족. 연결 확인 필요.\n")
                continue
            r_mean, r_sd, _, _ = stats(samples, 0)
            p_mean, p_sd, _, _ = stats(samples, 1)
            print(f"  roll  {r_mean:+8.4f}° (σ {r_sd:.4f})")
            print(f"  pitch {p_mean:+8.4f}° (σ {p_sd:.4f})\n")
    except KeyboardInterrupt:
        print("\n종료")


# ---------------------------------------------------------------- 설정 쓰기

def _write_reg(ser, reg, value):
    ser.write(bytes([0xFF, 0xAA, reg & 0xFF, value & 0xFF, (value >> 8) & 0xFF]))
    time.sleep(0.08)


def mode_config(port, baud, rate=None, new_baud=None, bandwidth=None,
                outputs=None, six_axis=None, vertical=None):
    """unlock → 레지스터 쓰기 → save. 쓰고 나서 실제 각도 패킷 수신율을 재측정한다."""
    with serial.Serial(port, baud, timeout=0.1) as ser:
        ser.write(bytes([0xFF, 0xAA, 0x69, 0x88, 0xB5]))        # unlock
        time.sleep(0.15)
        if outputs is not None:
            mask = 0
            for name in outputs:
                mask |= 1 << RSW_BITS[name]
            _write_reg(ser, REG_RSW, mask)
            print(f"  출력 패킷 = {outputs}  (RSW=0x{mask:04X})")
        if rate is not None:
            _write_reg(ser, REG_RRATE, RRATE_CODES[rate])
            print(f"  출력 레이트 = {rate} Hz")
        if bandwidth is not None:
            _write_reg(ser, REG_BANDWIDTH, BANDWIDTH_CODES[bandwidth])
            print(f"  필터 대역폭 = {bandwidth} Hz")
        if six_axis is not None:
            _write_reg(ser, REG_AXIS6, 1 if six_axis else 0)
            print("  알고리즘 = " + ("6축 (지자기 미사용, yaw 자유 드리프트)" if six_axis else "9축"))
        if vertical is not None:
            _write_reg(ser, REG_DIRECTION, 1 if vertical else 0)
            print("  설치 방향 = " + ("수직 (Euler 각 출력 기준 변경; 가속도 벡터는 무관)" if vertical else "수평"))
        if new_baud is not None:
            _write_reg(ser, REG_BAUD, BAUD_CODES[new_baud])
            print(f"  보드레이트 = {new_baud} (save 후 적용, 재접속 필요)")
        _write_reg(ser, REG_SAVE, 0x0000)                       # save
        time.sleep(0.3)
        print("  저장 완료")

    check_baud = new_baud or baud
    time.sleep(0.3)
    n = try_baud(port, check_baud, seconds=2.0)
    if n > 0:
        print(f"  확인: {check_baud} bps 에서 2초간 패킷 {n}개 수신 "
              f"(각도 패킷 기준 약 {n / 2 / max(1, len(outputs) if outputs else 3):.0f} Hz)")
    else:
        print("  확인 실패: 새 설정으로 패킷이 안 들어옵니다. 보드레이트를 바꿨다면 -b 로 재지정하세요.")


# ---------------------------------------------------------------- 진입점

def main():
    ap = argparse.ArgumentParser(description="WT901C 연결 확인 도구")
    ap.add_argument("-p", "--port", help="시리얼 포트 (예: COM5, /dev/ttyUSB0)")
    ap.add_argument("-b", "--baud", type=int, help="보드레이트 (생략 시 자동 탐지)")
    ap.add_argument("--list", action="store_true", help="포트 목록만 출력")
    ap.add_argument("--raw", action="store_true", help="원시 바이트 덤프")
    ap.add_argument("--zero", action="store_true", help="마운팅 오프셋 측정")
    ap.add_argument("--settle", action="store_true", help="정지 후 평균 측정")
    ap.add_argument("--set-rate", type=int, choices=sorted(RRATE_CODES),
                    help="출력 레이트 설정 [Hz] (플래시 저장)")
    ap.add_argument("--set-baud", type=int, choices=sorted(BAUD_CODES),
                    help="보드레이트 설정 (플래시 저장, 이후 -b 로 재접속)")
    ap.add_argument("--set-bandwidth", type=int, choices=sorted(BANDWIDTH_CODES),
                    help="필터 대역폭 설정 [Hz]; 100 Hz 이상 출력이면 98 이상 권장")
    ap.add_argument("--outputs", nargs="+", choices=sorted(RSW_BITS),
                    help="출력할 패킷 종류 (예: accel gyro angle)")
    ap.add_argument("--six-axis", dest="six_axis", action="store_true", default=None,
                    help="6축 알고리즘 (지자기 끔)")
    ap.add_argument("--nine-axis", dest="six_axis", action="store_false",
                    help="9축 알고리즘 (지자기 사용)")
    ap.add_argument("--vertical", dest="vertical", action="store_true", default=None,
                    help="수직 설치 모드 (센서를 세워 달았을 때 roll/pitch 표시가 정상이 되게)")
    ap.add_argument("--horizontal", dest="vertical", action="store_false",
                    help="수평 설치 모드 (기본)")
    args = ap.parse_args()

    if args.list:
        show_ports()
        return

    port = args.port or guess_port()
    if not port:
        print("포트를 못 찾았습니다.  python wt901c_check.py --list  로 확인하세요.")
        return
    if not args.port:
        print(f"포트 자동 선택: {port}  (틀렸으면 -p 로 지정하세요)")

    baud = args.baud
    if not baud:
        baud = autodetect(port)
        if not baud:
            print("\n유효한 데이터를 받지 못했습니다. 확인할 것:")
            print("  1. 포트가 맞는지            --list 로 확인")
            print("  2. TX/RX가 교차 연결됐는지   센서 TX -> 케이블 RX")
            print("  3. 전원(VCC/GND)이 제대로    WT901C는 5V")
            print("  4. 뭐라도 들어오긴 하는지     --raw 로 확인")
            return

    if any(v is not None for v in (args.set_rate, args.set_baud, args.set_bandwidth,
                                   args.outputs, args.six_axis, args.vertical)):
        print("설정 쓰기:")
        mode_config(port, baud, rate=args.set_rate, new_baud=args.set_baud,
                    bandwidth=args.set_bandwidth, outputs=args.outputs,
                    six_axis=args.six_axis, vertical=args.vertical)
        return

    if args.raw:
        mode_raw(port, baud)
    elif args.zero:
        mode_zero(port, baud)
    elif args.settle:
        mode_settle(port, baud)
    else:
        mode_monitor(port, baud)


if __name__ == "__main__":
    main()
