#!/usr/bin/env bash
# Read-only check of the Python env, devices and permissions. Changes nothing, moves nothing.
#   bash tools/env_check.sh            # on the Jetson: CAN, D405, SpaceMouse, gripper, IMU, packages
#   bash tools/env_check.sh --pc       # on the desktop: only what tools/vision_pc.py needs
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venv/bin/python}
PC=0; [ "$1" = "--pc" ] && PC=1

echo "== system"
echo "arch $(uname -m), $(. /etc/os-release; echo "$PRETTY_NAME")"
[ -f /etc/nv_tegra_release ] && echo "L4T: $(head -1 /etc/nv_tegra_release)"
dpkg-query -W -f='nvidia-jetpack ${Version}\n' nvidia-jetpack 2>/dev/null
if [ -x "$PY" ]; then echo "python: $PY ($("$PY" --version 2>&1))"; else echo "python: $PY MISSING — create the venv (README, distributed setup)"; exit 1; fi
echo "groups: $(id -nG)  (need dialout for serial, plugdev for SpaceMouse/D405 rules)"

if [ $PC = 0 ]; then
  echo; echo "== CAN interfaces (the USB adapter is driver gs_usb; mttcan = the Jetson's own controller)"
  found=0
  for n in /sys/class/net/*; do
    [ "$(cat "$n/type" 2>/dev/null)" = 280 ] || continue
    found=1; i=$(basename "$n")
    drv=$(basename "$(readlink -f "$n/device/driver" 2>/dev/null)" 2>/dev/null)
    echo "  $i  driver=${drv:-?}  $(ip -br link show "$i" | awk '{print $2}')  $(ip -details link show "$i" | grep -o 'bitrate [0-9]*')"
  done
  [ $found = 0 ] && echo "  no CAN interface — adapter plugged in? lsusb | grep -i -e 1d50 -e geschwister"
  modinfo gs_usb >/dev/null 2>&1 && echo "  gs_usb kernel module: available" || echo "  gs_usb kernel module: NOT FOUND in this kernel"
  command -v candump >/dev/null || echo "  candump missing (tools/start.sh needs it): sudo apt install can-utils"

  echo; echo "== serial ports (IMU WT901C = ttyUSB*, gripper OpenRB-150 = ROBOTIS by-id, rail Uno = ttyACM0)"
  ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | awk '{print "  "$1, $3, $4, $NF}'
  ls -l /dev/serial/by-id/ 2>/dev/null | awk 'NR>1{print "  "$9, $10, $11}'
  for p in /dev/ttyUSB* /dev/ttyACM*; do [ -e "$p" ] && { [ -r "$p" ] && [ -w "$p" ] && echo "  $p rw OK" || echo "  $p NOT rw for $(id -un) (add to dialout, log in again)"; }; done

  echo; echo "== SpaceMouse (3Dconnexion, USB vendor 256f)"
  for h in /sys/class/hidraw/hidraw*; do
    [ -e "$h" ] || continue
    name=$(grep HID_NAME "$h/device/uevent" 2>/dev/null | cut -d= -f2)
    dev=/dev/$(basename "$h")
    case "$name" in *3Dconnexion*|*SpaceMouse*|*Space*Mouse*)
      if [ -r "$dev" ] && [ -w "$dev" ]; then echo "  $dev $name: rw OK"; else echo "  $dev $name: NOT rw (tools/udev/99-hidraw-permissions.rules + plugdev)"; fi ;;
    esac
  done
fi

echo; echo "== python packages"
"$PY" - "$PC" <<'EOF'
import sys
pc = sys.argv[1] == "1"
def check(name, fn):
    try:
        print(f"  {name}: {fn()}")
    except Exception as e:  # noqa: BLE001
        print(f"  {name}: MISSING / FAILED ({e.__class__.__name__}: {e})")

def cv():
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    return f"OpenCV {cv2.__version__}, cv2.aruco.ArucoDetector OK (AprilTag 36h11)"

def rs():
    import pyrealsense2 as rs
    out = []
    for dv in rs.context().query_devices():
        g = lambda k: dv.get_info(k) if dv.supports(k) else "?"
        out.append(f"{g(rs.camera_info.name)} sn {g(rs.camera_info.serial_number)} fw {g(rs.camera_info.firmware_version)} "
                   f"USB {g(rs.camera_info.usb_type_descriptor)}")
    return "; ".join(out) or "imported, but NO RealSense device found (cable / udev rule / USB 3 port?)"

import numpy
print(f"  numpy {numpy.__version__}")
check("opencv", cv)
if pc:
    check("ultralytics (only for --plate-model)", lambda: __import__("ultralytics").__version__)
    check("torch (only for --plate-model)", lambda: (lambda t: f"{t.__version__}, CUDA {'yes: ' + t.cuda.get_device_name(0) if t.cuda.is_available() else 'no (CPU)'}")(__import__("torch")))
else:
    check("pyrealsense2", rs)
    check("pyspacemouse", lambda: "importable" if __import__("pyspacemouse") else "")
    check("python-can", lambda: __import__("can").__version__)
    check("pyserial", lambda: __import__("serial").__version__)
    check("dynamixel_sdk", lambda: "importable" if __import__("dynamixel_sdk") else "")
    check("pyAgxArm", lambda: "importable" if __import__("pyAgxArm") else "")
    check("scipy (camera fit, key c)", lambda: __import__("scipy").__version__)
EOF

echo; echo "== network (direct link: e.g. Jetson 192.168.50.2/24, PC 192.168.50.1/24)"
ip -br addr | grep -v "^lo" | sed 's/^/  /'
