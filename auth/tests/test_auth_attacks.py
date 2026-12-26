"""End-to-end robustness and attack tests for the standalone auth package.

Covers Images (PNG/JPG), multi-page PDFs, Word (.docx), and the optional
hash-chained SQLite lifecycle ledger.
"""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np
from docx import Document

from auth import (
    HashChainedLedger,
    auth_result_to_dict,
    issue_document,
    revoke_document,
    verify_document,
)
from auth.keys import generate_keypair


def _make_sample_certificate_png() -> bytes:
    """Create a realistic synthetic certificate image (1024x720) with text & borders."""
    img = np.full((720, 1024, 3), 248, dtype=np.uint8)
    # Subtle textured background so DCT watermark is realistic
    rng = np.random.default_rng(seed=42)
    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.rectangle(img, (24, 24), (1000, 696), (40, 60, 120), 6)
    cv2.rectangle(img, (40, 40), (984, 680), (90, 110, 170), 2)
    cv2.putText(img, "CERTIFICATE OF COMPLETION", (160, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 30, 80), 3)
    cv2.putText(img, "Awarded to: Anantha Rao", (160, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2)
    cv2.putText(img, "Program: M.Tech Computer Science", (160, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2)
    cv2.putText(img, "Grade: 9.2 / 10.0  |  Year: 2026", (160, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2)
    cv2.putText(img, "Issued by: Institute Authority", (160, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2)
    cv2.circle(img, (220, 625), 35, (180, 50, 50), -1)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_sample_pdf(extra_page_text: str = "Annexure: Verified Transcript Summary") -> bytes:
    doc = fitz.open()
    page1 = doc.new_page(width=792, height=612)
    page1.draw_rect(fitz.Rect(24, 24, 768, 588), color=(0.15, 0.25, 0.5), width=3)
    page1.insert_text((90, 130), "OFFICIAL ACADEMIC CERTIFICATE", fontsize=24, color=(0.1, 0.15, 0.4))
    page1.insert_text((90, 210), "Name: Anantha Rao", fontsize=16)
    page1.insert_text((90, 260), "Degree: M.Tech Computer Science", fontsize=16)
    page1.insert_text((90, 310), "CGPA: 9.2", fontsize=16)
    page1.insert_text((90, 460), "Registrar Signature", fontsize=14)

    page2 = doc.new_page(width=792, height=612)
    page2.insert_text((80, 100), extra_page_text, fontsize=16)
    return doc.tobytes()


def _make_sample_docx() -> bytes:
    doc = Document()
    doc.add_heading("Official Verification Letter", level=1)
    doc.add_paragraph("This certifies that Anantha Rao has completed the M.Tech program.")
    doc.add_paragraph("Final CGPA: 9.2 out of 10.0")
    doc.add_paragraph("Issued on 2026-12-25 by Academic Office.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_image_authentic_compressed_resized_and_attacks(tmp_path: Path) -> None:
    kp = generate_keypair()
    ledger = HashChainedLedger(tmp_path / "ledger.db")
    raw_png = _make_sample_certificate_png()

    issued = issue_document(raw_png, "cert.png", "CERT-IMG-001", kp, ledger=ledger)
    assert issued.watermark_info["psnr_db"] >= 35.0

    # 1. Untouched copy
    res_ok = verify_document(issued.authenticated_bytes, issued.output_filename, kp.public_key, ledger=ledger)
    assert res_ok.verdict in ("VERIFIED_AUTHENTIC", "AUTHENTIC_COMPRESSED_COPY"), auth_result_to_dict(res_ok)
    assert res_ok.crypto_status == "SIGNATURE_VALID"
    assert res_ok.watermark_status == "VALID"
    assert res_ok.lifecycle_status == "ACTIVE"
    assert not res_ok.ai_handoff_recommended

    # 2. JPEG compression (Q=80)
    auth_img = cv2.imdecode(np.frombuffer(issued.authenticated_bytes, np.uint8), cv2.IMREAD_COLOR)
    ok, jpg_buf = cv2.imencode(".jpg", auth_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    res_jpg = verify_document(jpg_buf.tobytes(), "cert_q80.jpg", kp.public_key, ledger=ledger)
    assert res_jpg.verdict in ("VERIFIED_AUTHENTIC", "AUTHENTIC_COMPRESSED_COPY"), auth_result_to_dict(res_jpg)
    assert res_jpg.watermark_status == "VALID", auth_result_to_dict(res_jpg)

    # 3. Resized copy (85%)
    resized = cv2.resize(auth_img, None, fx=0.85, fy=0.85, interpolation=cv2.INTER_AREA)
    ok, res_buf = cv2.imencode(".png", resized)
    assert ok
    res_sz = verify_document(res_buf.tobytes(), "cert_resized.png", kp.public_key, ledger=ledger)
    assert res_sz.verdict in ("VERIFIED_AUTHENTIC", "AUTHENTIC_COMPRESSED_COPY"), auth_result_to_dict(res_sz)

    # 4. Tampered visual block (edit grade area heavily)
    tampered = auth_img.copy()
    cv2.rectangle(tampered, (140, 380), (620, 460), (248, 248, 248), -1)
    cv2.putText(tampered, "Grade: 10.0 / 10.0  FORGED", (160, 425), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ok, tamp_buf = cv2.imencode(".png", tampered)
    assert ok
    res_tamp = verify_document(tamp_buf.tobytes(), "cert_edited.png", kp.public_key, ledger=ledger)
    assert res_tamp.verdict in ("TAMPERED_LOCALIZED", "TAMPERED_QR_SUBSTITUTION"), auth_result_to_dict(res_tamp)
    assert res_tamp.ai_handoff_recommended is True
    assert len(res_tamp.tampered_blocks) >= 1

    # 5. QR transplant / copy-paste onto a completely different unwatermarked image
    fake_bg = np.full_like(auth_img, 240)
    cv2.putText(fake_bg, "FAKE CERTIFICATE", (180, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10), 4)
    qb = issued.signed_bundle["p"]["qb"]
    h, w = auth_img.shape[:2]
    x1, y1 = int(qb[0] * w), int(qb[1] * h)
    x2, y2 = int((qb[0] + qb[2]) * w), int((qb[1] + qb[3]) * h)
    fake_bg[y1:y2, x1:x2] = auth_img[y1:y2, x1:x2]
    ok, transplant_buf = cv2.imencode(".png", fake_bg)
    assert ok
    res_tr = verify_document(transplant_buf.tobytes(), "cert_transplant.png", kp.public_key, ledger=ledger)
    assert res_tr.verdict == "TAMPERED_QR_SUBSTITUTION", auth_result_to_dict(res_tr)
    assert res_tr.ai_handoff_recommended is True

    # 6. Wrong issuer public key
    attacker_kp = generate_keypair()
    res_sig = verify_document(issued.authenticated_bytes, issued.output_filename, attacker_kp.public_key)
    assert res_sig.verdict == "TAMPERED_INVALID_SIGNATURE"
    assert res_sig.ai_handoff_recommended is True

    # 7. Revocation via optional hash-chained ledger
    revoke_document(ledger, "CERT-IMG-001", reason="Duplicate issued")
    res_rev = verify_document(issued.authenticated_bytes, issued.output_filename, kp.public_key, ledger=ledger)
    assert res_rev.verdict == "INVALID_REVOKED"
    chain_ok, count = ledger.verify_chain()
    assert chain_ok is True and count == 2

    # 8. Direct tampering of the SQLite ledger breaks hash chain
    with sqlite3.connect(ledger.db_path) as conn:
        conn.execute("UPDATE ledger_entries SET payload_json = '{\"tampered\":true}' WHERE seq = 1")
        conn.commit()
    chain_ok_after, _ = ledger.verify_chain()
    assert chain_ok_after is False


def test_pdf_authentic_and_multipage_tamper() -> None:
    kp = generate_keypair()
    pdf_bytes = _make_sample_pdf()
    issued = issue_document(pdf_bytes, "transcript.pdf", "CERT-PDF-001", kp)

    res_ok = verify_document(issued.authenticated_bytes, issued.output_filename, kp.public_key)
    assert res_ok.verdict in ("VERIFIED_AUTHENTIC", "AUTHENTIC_COMPRESSED_COPY"), auth_result_to_dict(res_ok)
    assert res_ok.crypto_status == "SIGNATURE_VALID"
    assert res_ok.watermark_status == "VALID", auth_result_to_dict(res_ok)

    # Edit text on page 2 of the authenticated PDF
    with fitz.open(stream=issued.authenticated_bytes, filetype="pdf") as doc:
        doc[1].insert_text((80, 160), "ADDED FRAUDULENT LINE", fontsize=16)
        tampered_pdf = doc.tobytes()

    res_tamp = verify_document(tampered_pdf, "transcript_tampered.pdf", kp.public_key)
    assert res_tamp.verdict == "TAMPERED_LOCALIZED", auth_result_to_dict(res_tamp)
    assert res_tamp.content_status == "EXTRA_PAGES_TAMPERED"
    assert res_tamp.ai_handoff_recommended is True


def test_docx_authentic_and_paragraph_tamper() -> None:
    kp = generate_keypair()
    docx_bytes = _make_sample_docx()
    issued = issue_document(docx_bytes, "letter.docx", "CERT-DOCX-001", kp)

    res_ok = verify_document(issued.authenticated_bytes, issued.output_filename, kp.public_key)
    assert res_ok.verdict == "VERIFIED_AUTHENTIC", auth_result_to_dict(res_ok)
    assert res_ok.crypto_status == "SIGNATURE_VALID"

    # Modify paragraph index 2 (CGPA)
    doc = Document(io.BytesIO(issued.authenticated_bytes))
    doc.paragraphs[2].text = "Final CGPA: 10.0 out of 10.0"
    buf = io.BytesIO()
    doc.save(buf)

    res_tamp = verify_document(buf.getvalue(), "letter_edited.docx", kp.public_key)
    assert res_tamp.verdict == "TAMPERED_LOCALIZED", auth_result_to_dict(res_tamp)
    assert 2 in res_tamp.tampered_text_indices
    assert res_tamp.ai_handoff_recommended is True


def test_signed_student_metadata_and_expected_mismatch() -> None:
    kp = generate_keypair()
    issued = issue_document(
        _make_sample_certificate_png(),
        "marks_card.png",
        "CERT-MARKS-001",
        kp,
        student_name="Anantha Rao",
        usn="1MS24CS001",
        marks_obtained="540/600",
    )

    res_match = verify_document(
        issued.authenticated_bytes,
        issued.output_filename,
        kp.public_key,
        expected_student_name="Anantha Rao",
        expected_usn="1MS24CS001",
        expected_marks_obtained="540/600",
    )
    assert res_match.student == {
        "name": "Anantha Rao",
        "usn": "1MS24CS001",
        "marks_obtained": "540/600",
    }
    assert res_match.student_status == "MATCH"

    res_mismatch = verify_document(
        issued.authenticated_bytes,
        issued.output_filename,
        kp.public_key,
        expected_usn="1MS24CS999",
    )
    assert res_mismatch.student_status == "MISMATCH"
    assert res_mismatch.details["student_mismatches"]["usn"] is True
