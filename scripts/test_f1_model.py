import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from src.config import MODELS_DIR, DATA_DIR, OUTPUTS_DIR

model = YOLO(str(MODELS_DIR / "f1_detector.pt"))
results = model(str(DATA_DIR / "test1.png"), conf=0.25, verbose=False)[0]

print(f"Detections: {len(results.boxes)}")
for box in results.boxes:
    team = model.names[int(box.cls)]
    conf = float(box.conf)
    print(f"  {team}  (confidence={conf:.2f})")

output_path = OUTPUTS_DIR / "test1_f1_detected.png"
results.save(filename=str(output_path))
print(f"Annotated image saved to: {output_path}")