from pathlib import Path
from tampering_ml.predict import predict_tampering

# Inside your /verify handler, after crypto_status & log_id are computed:
ai_tamper_score = None
ai_heatmap_path = None
ai_boxes = []

if crypto_status == "CRYPTO_VALID":
    final_verdict = "VERIFIED_AUTHENTIC"
else:
    try:
        ai_result = predict_tampering(raw_bytes, log_id=log_id)
        ai_tamper_score = ai_result.get("ai_tamper_score")
        ai_heatmap_path = ai_result.get("heatmap_path")
        ai_boxes = ai_result.get("boxes", [])
    except Exception as exc:
        ai_result = {"error": str(exc)}

    if crypto_status in {"HASH_MISMATCH", "INVALID_SIGNATURE"}:
        final_verdict = "TAMPERED_OR_MISMATCH"
    elif ai_tamper_score is not None and ai_tamper_score >= 0.5:
        final_verdict = "SUSPICIOUS_TAMPERING_DETECTED"
    else:
        final_verdict = "PENDING_AI_AND_OCR_REVIEW"

details = {
    "crypto_status": crypto_status,
    "ai_tamper_score": ai_tamper_score,
    "ai_heatmap_path": ai_heatmap_path,
    "ai_boxes": ai_boxes,
}
# Persist details/ai_tamper_score/ai_heatmap_path in audit.db (or details_json)