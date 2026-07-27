import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from src.config import F1_MODEL, OUTPUTS_DIR, CONFIDENCE_THRESHOLD


def main():
    parser = argparse.ArgumentParser(description="Detect and track F1 cars in a video.")
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()

    model = YOLO(str(F1_MODEL))

    model.track(
        source=args.video,
        conf=args.conf,
        tracker="bytetrack.yaml",
        save=True,
        project=str(OUTPUTS_DIR),
        name="tracking",
        exist_ok=True,
    )

    print(f"Tracked video saved under: {OUTPUTS_DIR / 'tracking'}")


if __name__ == "__main__":
    main()
