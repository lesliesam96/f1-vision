import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from src.config import F1_MODEL, OUTPUTS_DIR


def main():
    parser = argparse.ArgumentParser(description="F1 tracking demo with auto-pause on strong multi-car detections.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--pause-seconds", type=float, default=3.0)
    parser.add_argument("--min-cars", type=int, default=2)
    parser.add_argument("--pause-conf", type=float, default=0.5)
    parser.add_argument("--cooldown", type=float, default=2.0,
                        help="Minimum seconds between two pauses.")
    args = parser.parse_args()

    model = YOLO(str(F1_MODEL))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Could not open video: {args.video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = OUTPUTS_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(args.video).stem + "_demo.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    pause_frames = int(args.pause_seconds * fps)
    cooldown_frames = int(args.cooldown * fps)
    frames_since_pause = cooldown_frames

    frame_idx = 0
    pauses = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        results = model.track(frame, conf=args.conf, persist=True,
                              tracker="bytetrack.yaml", verbose=False)[0]
        annotated = results.plot()
        writer.write(annotated)

        strong = [b for b in results.boxes if float(b.conf) >= args.pause_conf]
        frames_since_pause += 1

        if len(strong) >= args.min_cars and frames_since_pause >= cooldown_frames:
            for _ in range(pause_frames):
                writer.write(annotated)
            pauses += 1
            frames_since_pause = 0
            print(f"Pause inserted at frame {frame_idx} ({len(strong)} cars)")

    cap.release()
    writer.release()
    print(f"Processed {frame_idx} frames, {pauses} pauses inserted.")
    print(f"Demo video saved to: {out_path}")


if __name__ == "__main__":
    main()
