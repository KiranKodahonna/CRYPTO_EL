from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path(
    "tampering_ml/datasets/d1Certificate forgery detection - Copy/data.yaml"
).resolve()

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        fliplr=0.0,
        degrees=2.0,
        hsv_v=0.25,
        project="tampering_ml/runs",
        name="cert_yolo_n",
    )
