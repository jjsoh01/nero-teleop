#!/usr/bin/env bash
# Bring can0 up (asks for sudo once if needed) and launch the Nero SpaceMouse teleop.
#   bash tools/start.sh                       # default: --free --liquid --speed 40 --imu auto --imu-checkpoint
#   bash tools/start.sh --calib-mouse         # extra args are passed to spacemouse_teleop.py
#   bash tools/start.sh --no-imu              # without the IMU
#   bash tools/start.sh --no-imu-loop         # IMU only monitors / calibrates (no real-time leveling)
#   bash tools/start.sh --imu-loop            # continuous real-time leveling instead of the checkpoints
set -e
cd "$(dirname "$0")/.."
CAN=${CAN:-can0}
BITRATE=${BITRATE:-1000000}
PY=${PY:-$HOME/venv/bin/python}
#   distributed vision (Jetson):  bash tools/start.sh --camera --xl430 --vision-listen 192.168.50.2:5810
#   other CAN name:               CAN=can1 bash tools/start.sh ...   (bash tools/env_check.sh lists them)

[ -x "$PY" ] || { echo "[start] $PY not found — create the venv first (README: 분산 실행 / Jetson)"; exit 1; }
command -v candump >/dev/null || { echo "[start] candump missing: sudo apt install can-utils"; exit 1; }

if ! ip link show "$CAN" >/dev/null 2>&1; then
  echo "[start] $CAN not present — CAN adapter plugged in? (lsusb: Geschwister Schneider / gs_usb)"; exit 1
fi
if ! ip -br link show "$CAN" | grep -q " UP "; then
  echo "[start] bringing $CAN up at $BITRATE bit/s (sudo)"
  sudo ip link set "$CAN" down 2>/dev/null || true
  sudo ip link set "$CAN" type can bitrate "$BITRATE"
  sudo ip link set "$CAN" up
fi
if ! timeout 2 candump "$CAN" -n 1 >/dev/null 2>&1; then
  echo "[start] $CAN is up but silent — arm powered? cable?"; exit 1
fi
echo "[start] $CAN up, arm talking"

IMU="--imu auto"
LOOP="--imu-checkpoint"                  # default since 2026-12-06 (was --imu-loop)
ARGS=()
for a in "$@"; do
  case "$a" in
    --no-imu) IMU=""; LOOP="" ;;
    --no-imu-loop) LOOP="" ;;
    --imu-checkpoint) LOOP="--imu-checkpoint" ;;
    --imu-loop) LOOP="--imu-loop" ;;
    *) ARGS+=("$a") ;;
  esac
done
exec "$PY" src/teleop/spacemouse_teleop.py --arm nero --can "$CAN" $IMU $LOOP --free --liquid --speed 40 "${ARGS[@]}"
