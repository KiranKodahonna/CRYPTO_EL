import datetime
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.crypto_utils import (
    decode_qr_from_image_bytes,
    load_or_create_keypair,
    make_qr_base64_png,
    sha256_bytes,
    sign_payload,
    verify_payload,
)

BASE_DIR = Path(__file__).resolve().parent.parent
KEYS_DIR = BASE_DIR / "keys"
DB_PATH = BASE_DIR / "data" / "audit.db"

KEYS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

PRIVATE_KEY, PUBLIC_KEY = load_or_create_keypair(
    KEYS_DIR / "issuer_private.pem",
    KEYS_DIR / "issuer_public.pem",
)

app = FastAPI(title="Document Authentication & Tampering Detection API")


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verification_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                crypto_status TEXT NOT NULL,
                ai_tamper_score REAL,
                final_verdict TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_verification(
    filename: str,
    file_sha256: str,
    crypto_status: str,
    ai_tamper_score: float | None,
    final_verdict: str,
    details: dict[str, Any],
) -> int:
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO verification_logs (
                created_at, filename, file_sha256, crypto_status,
                ai_tamper_score, final_verdict, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                filename,
                file_sha256,
                crypto_status,
                ai_tamper_score,
                final_verdict,
                json.dumps(details),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "Document Authentication & Tampering Detection API", "docs": "/docs"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/issue")
async def issue_document(
    file: Annotated[UploadFile, File()],
    doc_id: Annotated[str, Form()],
    issuer: Annotated[str, Form()] = "Demo Issuer",
    subject: Annotated[str, Form()] = "",
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    payload = {
        "doc_id": doc_id,
        "issuer": issuer,
        "subject": subject,
        "file_sha256": sha256_bytes(raw_bytes),
    }
    signature = sign_payload(PRIVATE_KEY, payload)
    signed_bundle = {"payload": payload, "signature": signature}
    qr_payload_str = json.dumps(signed_bundle, separators=(",", ":"))

    return {
        "doc_id": doc_id,
        "file_sha256": payload["file_sha256"],
        "signed_bundle": signed_bundle,
        "qr_png_base64": make_qr_base64_png(qr_payload_str),
    }


@app.post("/verify")
async def verify_document(
    file: Annotated[UploadFile, File()],
    signed_bundle_json: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    actual_hash = sha256_bytes(raw_bytes)
    crypto_status = "NO_CRYPTO_PROOF"
    payload_data: dict[str, Any] | None = None
    proof_source: str | None = "manual_json" if signed_bundle_json else None
    effective_bundle_json = signed_bundle_json

    if not effective_bundle_json:
        qr_text = decode_qr_from_image_bytes(raw_bytes)
        if qr_text:
            effective_bundle_json = qr_text
            proof_source = "qr_code"

    if effective_bundle_json:
        try:
            bundle = json.loads(effective_bundle_json)
            payload_data = bundle["payload"]
            sig = bundle["signature"]
            sig_valid = verify_payload(PUBLIC_KEY, payload_data, sig)
            hash_matches = payload_data.get("file_sha256") == actual_hash

            if sig_valid and hash_matches:
                crypto_status = "CRYPTO_VALID"
            elif not sig_valid:
                crypto_status = "INVALID_SIGNATURE"
            else:
                crypto_status = "HASH_MISMATCH"
        except (json.JSONDecodeError, KeyError, TypeError):
            crypto_status = "MALFORMED_PROOF"

    # Placeholder hooks for Member 2 (AI tampering score) & Member 3 (OCR/layout checks)
    ai_tamper_score: float | None = None
    ocr_flags: list[str] = []

    if crypto_status == "CRYPTO_VALID":
        final_verdict = "VERIFIED_AUTHENTIC"
    elif crypto_status in ("INVALID_SIGNATURE", "HASH_MISMATCH"):
        final_verdict = "TAMPERED_OR_MISMATCH"
    else:
        final_verdict = "PENDING_AI_AND_OCR_REVIEW"

    details = {
        "proof_source": proof_source,
        "payload": payload_data,
        "ocr_flags": ocr_flags,
        "ai_heatmap_path": None,
    }
    log_id = log_verification(
        filename=file.filename or "uploaded_file",
        file_sha256=actual_hash,
        crypto_status=crypto_status,
        ai_tamper_score=ai_tamper_score,
        final_verdict=final_verdict,
        details=details,
    )

    return {
        "log_id": log_id,
        "filename": file.filename,
        "file_sha256": actual_hash,
        "crypto_status": crypto_status,
        "proof_source": proof_source,
        "ai_tamper_score": ai_tamper_score,
        "ocr_flags": ocr_flags,
        "final_verdict": final_verdict,
    }


@app.get("/logs")
def get_logs(limit: int = 20) -> list[dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM verification_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]