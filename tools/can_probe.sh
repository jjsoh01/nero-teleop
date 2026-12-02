#!/usr/bin/env bash
# CAN link diagnosis for the Nero adapter (needs sudo):
#   1) loopback self-test of the USB-CAN adapter (no bus needed)
#   2) listen at several bitrates for ~2 s each and report received frames
#   3) leave can0 up at 1 Mbps
#   sudo bash tools/can_probe.sh [can0]
CAN=${1:-can0}
set -u
up() { ip link set "$CAN" down 2>/dev/null; ip link set "$CAN" type can bitrate "$1" $2 && ip link set "$CAN" up; }
frames() { timeout "$1" candump "$CAN" 2>/dev/null | wc -l; }

echo "== 1. adapter self-test (loopback, 1 Mbps) =="
if up 1000000 "loopback on"; then
  cansend "$CAN" 7FF#00; sleep 0.3
  n=$(timeout 1 candump "$CAN" -n 1 2>/dev/null | wc -l)
  cansend "$CAN" 7FF#00 & n=$(frames 1)
  echo "   loopback frames seen: $n  -> $([ "$n" -ge 1 ] && echo 'adapter OK (controller+driver work)' || echo 'adapter FAILS even in loopback: bad adapter / USB')"
else
  echo "   could not set loopback mode (older gs_usb firmware?) — skipping"
fi

echo "== 2. listening for the arm at each bitrate (2 s each) =="
for br in 1000000 500000 250000 125000; do
  up $br "" || { echo "   $br: cannot set"; continue; }
  n=$(frames 2)
  st=$(ip -d link show "$CAN" | grep -o "can state [A-Z-]*")
  echo "   $br bit/s: $n frames  ($st)"
done

echo "== 3. back to 1 Mbps =="
up 1000000 ""
ip -br link show "$CAN"
echo
echo "0 frames at every bitrate + loopback OK  => nothing on the bus: arm controller power, CAN cable at the ARM end,"
echo "CAN_H/CAN_L swapped or loose at the adapter's screw terminal/DB9."
