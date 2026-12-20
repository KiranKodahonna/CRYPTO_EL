from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS = PROJECT_ROOT / "runs/detect/tampering_ml/runs/cert_yolo_n/weights/best.pt"
DATA_YAML = PROJECT_ROOT / "tampering_ml/datasets/d1Certificate forgery detection - Copy/data.yaml"

if __name__ == "__main__":
    model = YOLO(str(WEIGHTS))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        project="tampering_ml/runs",
        name="test_eval",
    )
    print(metrics.results_dict)