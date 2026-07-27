import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from src.config import DATA_DIR

model = YOLO("yolov8n.pt")
results = model(str(DATA_DIR / "test1.png"), conf=0.10, verbose=False)[0]

print(f"Total detections (conf>=0.10): {len(results.boxes)}")
for box in results.boxes:
    class_id = int(box.cls)
    print(f"  {model.names[class_id]}  conf={float(box.conf):.2f}")