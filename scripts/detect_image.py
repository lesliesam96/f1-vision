import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, OUTPUTS_DIR
from src.detector import CarDetector


def main():
    parser = argparse.ArgumentParser(description="Detect cars in a single image.")
    parser.add_argument("--image", default=str(DATA_DIR / "test1.png"))
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "test1_detected.png"))
    args = parser.parse_args()

    detector = CarDetector()
    detections = detector.detect(args.image)

    print(f"Detections: {len(detections)}")
    for i, det in enumerate(detections, start=1):
        print(f"  {i}. {det['class']} (confidence={det['confidence']:.2f})")

    detector.annotate(args.image, args.output)
    print(f"Annotated image saved to: {args.output}")


if __name__ == "__main__":
    main()