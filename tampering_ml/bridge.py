from pathlib import Path
from typing import Any
import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs/detect/tampering_ml/runs/cert_yolo_n/weights/best.pt"
HEATMAP_DIR = PROJECT_ROOT / "backend/data/heatmaps"

_MODEL: YOLO | None = None


def _get_model(weights_path: Path = DEFAULT_WEIGHTS) -> YOLO:
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(str(weights_path))
    return _MODEL


def run_yolo_handoff(
    raw_bytes: bytes,
    auth_result: dict[str, Any],
    log_id: int | str | None = None,
    weights_path: Path = DEFAULT_WEIGHTS,
    conf: float = 0.25,
) -> dict[str, Any]:
    if not auth_result.get("ai_handoff_recommended"):
        return {
            "ai_tamper_score": None,
            "ai_boxes": [],
            "ai_heatmap_path": None,
            "ai_error": None,
        }

    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {
                "ai_tamper_score": None,
                "ai_boxes": [],
                "ai_heatmap_path": None,
                "ai_error": "decode_failed",
            }

        model = _get_model(weights_path)
        res = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        boxes: list[dict[str, Any]] = []
        max_conf = 0.0
        for box in res.boxes:
            score = float(box.conf[0])
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            max_conf = max(max_conf, score)
            boxes.append(
                {
                    "cls": cls_id,
                    "label": res.names.get(cls_id, str(cls_id)),
                    "conf": round(score, 4),
                    "xyxy": [x1, y1, x2, y2],
                }
            )

        HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = HEATMAP_DIR / f"verify_{log_id or 'latest'}.png"
        cv2.imwrite(str(out_path), res.plot())
        return {
            "ai_tamper_score": round(max_conf, 4) if boxes else 0.0,
            "ai_boxes": boxes,
            "ai_heatmap_path": str(out_path),
            "ai_error": None,
        }
    except Exception as exc:
        return {
            "ai_tamper_score": None,
            "ai_boxes": [],
            "ai_heatmap_path": None,
            "ai_error": str(exc),
        }