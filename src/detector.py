from ultralytics import YOLO

from src.config import F1_MODEL, CONFIDENCE_THRESHOLD


class F1Detector:
    def __init__(self, model_path=None, confidence=CONFIDENCE_THRESHOLD):
        self.model = YOLO(str(model_path or F1_MODEL))
        self.confidence = confidence

    def detect(self, image_path):
        results = self.model(image_path, conf=self.confidence, verbose=False)[0]
        detections = []
        for box in results.boxes:
            detections.append({
                "team": self.model.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": [float(v) for v in box.xyxy[0]],
            })
        return detections

    def annotate(self, image_path, output_path):
        results = self.model(image_path, conf=self.confidence, verbose=False)[0]
        results.save(filename=str(output_path))
        return output_path
