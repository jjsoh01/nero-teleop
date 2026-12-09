#!/usr/bin/env python3
"""Vision worker for the distributed setup — run this on the DESKTOP PC.

The Jetson runs the teleop with  --camera --vision-listen <jetson-ip>:5810 ; this
connects to it, receives raw D405 frames, aligns depth, detects AprilTags (and the
plate rim with FastSAM when --plate-model is given) and sends the results back.
Calibration (intrinsics, tag sizes) comes from the Jetson; nothing to configure here.

    ~/venv/bin/python tools/vision_pc.py --jetson 192.168.50.2:5810 --view
    ~/venv/bin/python tools/vision_pc.py --jetson 192.168.50.2:5810 --view --plate-model ~/models/FastSAM-s.pt
Window keys: s = save the raw colour frame (for tools/plate_check.py --image), q = quit.
"""
import argparse
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "demo"), str(SRC / "teleop")]
from vision_node import VisionNode  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jetson", required=True, metavar="HOST:PORT", help="the Jetson's --vision-listen address, e.g. 192.168.50.2:5810")
    ap.add_argument("--view", action="store_true", help="live window with tags, plate outline and the teleop's overlay")
    ap.add_argument("--stream", metavar="HOST:PORT", default=None,
                    help="serve the same view as MJPEG (http://HOST:PORT/stream) for tools/gui_pc.py, e.g. 127.0.0.1:8766")
    ap.add_argument("--stream-no-depth", action="store_true",
                    help="stream only the colour view (default: colour | aligned depth side by side)")
    ap.add_argument("--view-rotate", type=int, default=180, choices=[0, 90, 180, 270])
    ap.add_argument("--plate-model", metavar="WEIGHTS", help="FastSAM .pt for plate stations (needs ultralytics here, not on the Jetson)")
    ap.add_argument("--plate-device", default="auto", help="cpu, cuda:0 or auto (= cuda:0 if torch sees a GPU, else cpu)")
    ap.add_argument("--save-dir", default=None, help="where s saves frames (default src/data/logs)")
    ap.add_argument("--debug-delay", type=float, default=0.0, help="TEST ONLY: add this many seconds to every frame")
    a = ap.parse_args()
    plate = None
    device = None
    if a.plate_model:
        from plate_vision import PlateDetector  # noqa: WPS433
        device = a.plate_device
        if device == "auto":
            try:
                import torch  # noqa: WPS433
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        plate = PlateDetector(a.plate_model, device=device)
        print(f"[vision-pc] FastSAM {a.plate_model} on {device}")
    node = VisionNode(a.jetson, plate, Path(a.plate_model).name if a.plate_model else None, device,
                      view=a.view, rotate=a.view_rotate, save_dir=a.save_dir, debug_delay=a.debug_delay,
                      stream=a.stream, stream_depth=not a.stream_no_depth)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    print(f"[vision-pc] {node.n_frames} frames processed")


if __name__ == "__main__":
    main()
