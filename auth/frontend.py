"""Streamlit demonstration frontend for the standalone `auth/` package.

Run from the project root:
    streamlit run auth/frontend.py

Does NOT modify or depend on any files outside `auth/`.
"""

from __future__ import annotations

import datetime
import io
import sqlite3
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

# Ensure project root is importable when launched via `streamlit run auth/frontend.py`
AUTH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AUTH_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import (  # noqa: E402
    HashChainedLedger,
    auth_result_to_dict,
    issue_document,
    load_or_create_keypair,
    revoke_document,
    verify_document,
)
from auth.demo_cli import make_demo_docx, make_demo_pdf, make_demo_png  # noqa: E402
from auth.doc_io import decode_image_bytes, detect_doc_type, pdf_page1_to_bgr  # noqa: E402
from auth.ocr_autofill import extract_marks_card_fields  # noqa: E402
from tampering_ml.bridge import run_yolo_handoff  # noqa: E402

DEMO_DIR = AUTH_DIR / "demo_output"
KEYS_DIR = DEMO_DIR / "keys"
LEDGER_PATH = DEMO_DIR / "ledger.db"


def _get_keypair():
    return load_or_create_keypair(
        KEYS_DIR / "issuer_private.pem",
        KEYS_DIR / "issuer_public.pem",
    )


def _get_ledger() -> HashChainedLedger:
    return HashChainedLedger(LEDGER_PATH)


def _preview_bgr(raw_bytes: bytes, filename: str) -> np.ndarray | None:
    try:
        doc_type = detect_doc_type(filename, raw_bytes)
        if doc_type == "image":
            return decode_image_bytes(raw_bytes)
        if doc_type == "pdf":
            bgr, _, _ = pdf_page1_to_bgr(raw_bytes, dpi=150)
            return bgr
    except Exception:
        return None
    return None


def _draw_tampered_grid_overlay(
    img_bgr: np.ndarray,
    tampered_blocks: list[dict[str, Any]],
    grid_size: int = 4,
) -> np.ndarray:
    """Draw the perceptual verification grid highlighting tampered (row, col) cells."""
    overlay = img_bgr.copy()
    h, w = overlay.shape[:2]
    cell_h = h / grid_size
    cell_w = w / grid_size

    bad_map = {(int(b["row"]), int(b["col"])): int(b["distance"]) for b in tampered_blocks}

    # Subtle grid lines across the document
    for i in range(1, grid_size):
        cv2.line(overlay, (int(round(i * cell_w)), 0), (int(round(i * cell_w)), h), (180, 180, 180), 1)
        cv2.line(overlay, (0, int(round(i * cell_h))), (w, int(round(i * cell_h))), (180, 180, 180), 1)

    tint = overlay.copy()
    for (r, c), dist in bad_map.items():
        x1, y1 = int(round(c * cell_w)), int(round(r * cell_h))
        x2, y2 = int(round((c + 1) * cell_w)), int(round((r + 1) * cell_h))
        cv2.rectangle(tint, (x1, y1), (x2, y2), (0, 0, 230), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 210), 4)
        cv2.putText(
            overlay,
            f"({r},{c}) d={dist}",
            (x1 + 8, y1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 180),
            2,
        )

    cv2.addWeighted(tint, 0.22, overlay, 0.78, 0, overlay)
    return overlay


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _render_verdict_banner(verdict: str) -> None:
    if verdict == "VERIFIED_AUTHENTIC":
        st.success(f"VERDICT: **{verdict}** — Genuine, exact match, signed & watermark verified.")
    elif verdict == "AUTHENTIC_COMPRESSED_COPY":
        st.success(
            f"VERDICT: **{verdict}** — Genuine document (survived compression/re-rasterization)."
        )
    elif verdict in ("TAMPERED_LOCALIZED", "TAMPERED_QR_SUBSTITUTION", "TAMPERED_INVALID_SIGNATURE"):
        st.error(f"VERDICT: **{verdict}** — Tampering or forgery detected!")
    elif verdict in ("INVALID_REVOKED", "INVALID_EXPIRED"):
        st.warning(f"VERDICT: **{verdict}** — Genuine signature, but document is no longer valid.")
    else:
        st.warning(f"VERDICT: **{verdict}** — No valid authentication proof found.")


def _render_auth_details(res, raw_bytes: bytes, filename: str) -> None:
    d = auth_result_to_dict(res)
    _render_verdict_banner(d["verdict"])

    st.subheader("Signed Student Summary")
    if d["crypto_status"] == "SIGNATURE_VALID" and d["student"]:
        s1, s2, s3 = st.columns(3)
        s1.metric("Student Name", d["student"].get("name") or "Not provided")
        s2.metric("USN", d["student"].get("usn") or "Not provided")
        s3.metric("Marks Obtained", d["student"].get("marks_obtained") or "Not provided")
        if d["student_status"] == "MISMATCH":
            st.warning("One or more entered Student details do not match the signed bundle.")
        elif d["student_status"] == "MATCH":
            st.success("Entered Student details match the signed bundle.")
        elif d["student_status"] == "MISSING_IN_SIGNED_BUNDLE":
            st.warning("Expected Student details were provided, but the signed bundle does not contain them.")
    elif d["crypto_status"] == "SIGNATURE_VALID":
        st.info("No signed Student details are present in this bundle.")
    else:
        st.warning("Student details are unverified: the Ed25519 signature is invalid or missing.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Signature", d["crypto_status"])
    c2.metric("Content", d["content_status"])
    wm_label = d["watermark_status"]
    if "watermark_ber" in d["details"]:
        wm_label = f"{wm_label} (BER {d['details']['watermark_ber']:.3f})"
    c3.metric("Covert Watermark", wm_label)
    c4.metric("Lifecycle", d["lifecycle_status"])
    c5.metric("Verify Time", f"{d['elapsed_ms']:.1f} ms")

    if d["ai_handoff_recommended"]:
        st.info(
            "AI Handoff Recommended (`ai_handoff_recommended = True`): "
            "The YOLOv8n tampering detector should inspect this document next."
        )

    preview = _preview_bgr(raw_bytes, filename)
    if preview is not None:
        if d["tampered_blocks"]:
            grid_sz = int(d["details"].get("grid_comparison", {}).get("grid_size", 4))
            annotated = _draw_tampered_grid_overlay(preview, d["tampered_blocks"], grid_size=grid_sz)
            col_a, col_b = st.columns(2)
            col_a.image(_bgr_to_rgb(preview), caption="Uploaded Document", use_container_width=True)
            col_b.image(
                _bgr_to_rgb(annotated),
                caption="Perceptual Grid Diff (red = tampered zone)",
                use_container_width=True,
            )
        else:
            st.image(_bgr_to_rgb(preview), caption="Document Preview", width=650)

    if d["tampered_text_indices"]:
        st.error(f"Modified DOCX paragraph/table indices: `{d['tampered_text_indices']}`")

    if d["ai_handoff_recommended"]:
        ai_res = run_yolo_handoff(raw_bytes, d, log_id=d.get("doc_id") or "ui")
        if ai_res["ai_tamper_score"] is not None:
            st.metric("AI Tamper Score (YOLOv8n)", f"{ai_res['ai_tamper_score']:.4f}")
        if ai_res["ai_heatmap_path"] and Path(ai_res["ai_heatmap_path"]).exists():
            st.image(ai_res["ai_heatmap_path"], caption="YOLOv8n Forensic Overlay", use_container_width=True)
        if ai_res["ai_error"]:
            st.caption(f"YOLO handoff note: {ai_res['ai_error']}")

    with st.expander("Full JSON Result (for backend / YOLOv8n integration)"):
        st.json(d)


def main() -> None:
    st.set_page_config(
        page_title="CRYPTO_EL — Document Authentication",
        page_icon="🔐",
        layout="wide",
    )

    kp = _get_keypair()

    st.title("🔐 Document Authentication Demo")
    st.caption(
        "Dual-layer authentication for **Images (PNG/JPG)**, **PDFs**, and **Word (.docx)**: "
        "Ed25519 Signed QR + Dual-Hash `dHash` Merkle Grid + Mid-Frequency DCT Covert Watermark "
        "+ Optional Hash-Chained Ledger."
    )

    with st.sidebar:
        st.header("Issuer Identity")
        st.code(f"Algorithm : Ed25519\nKey ID    : {kp.key_id}", language="text")
        use_ledger = st.checkbox(
            "Enable Lifecycle Ledger (revocation check)",
            value=True,
            help="Uncheck to demonstrate 100% pure offline verification with zero database.",
        )
        st.divider()
        st.caption(f"Keys folder: `auth/demo_output/keys`")
        st.caption(f"Ledger DB  : `auth/demo_output/ledger.db`")

    tab_issue, tab_verify, tab_playground, tab_ledger = st.tabs(
        ["1. Issue Document", "2. Verify Document", "3. Attack Playground", "4. Lifecycle Ledger"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Issue Document
    # ------------------------------------------------------------------
    with tab_issue:
        st.subheader("Authenticate a Real Document")
        up_issue = st.file_uploader(
            "Upload PNG, JPG, PDF, or DOCX",
            type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx"],
            key="issue_upload",
        )

        if "ocr_issuer" not in st.session_state:
            st.session_state["ocr_issuer"] = "University Registrar"
        if "ocr_student_name" not in st.session_state:
            st.session_state["ocr_student_name"] = ""
        if "ocr_usn" not in st.session_state:
            st.session_state["ocr_usn"] = ""
        if "ocr_marks_obtained" not in st.session_state:
            st.session_state["ocr_marks_obtained"] = ""

        if up_issue is not None:
            if st.button("Auto-fill details with OCR (review before signing)", type="secondary"):
                with st.spinner("Reading draft text from the uploaded marks card..."):
                    ocr_fields = extract_marks_card_fields(up_issue.getvalue(), up_issue.name)
                st.session_state["ocr_issuer"] = ocr_fields["issuer"] or st.session_state["ocr_issuer"]
                st.session_state["ocr_student_name"] = ocr_fields["student_name"]
                st.session_state["ocr_usn"] = ocr_fields["usn"]
                st.session_state["ocr_marks_obtained"] = ocr_fields["marks_obtained"]
                st.session_state["ocr_raw_text"] = ocr_fields["raw_text"]
                st.session_state["issue_issuer"] = st.session_state["ocr_issuer"]
                st.session_state["issue_student_name"] = st.session_state["ocr_student_name"]
                st.session_state["issue_usn"] = st.session_state["ocr_usn"]
                st.session_state["issue_marks_obtained"] = st.session_state["ocr_marks_obtained"]
                if not ocr_fields["raw_text"]:
                    st.warning("OCR found no readable text. Install or configure Tesseract, then try again.")
                elif not any(
                    (
                        ocr_fields["issuer"],
                        ocr_fields["student_name"],
                        ocr_fields["usn"],
                        ocr_fields["marks_obtained"],
                    )
                ):
                    st.warning("OCR read text, but no fields matched its draft heuristics. Review the extracted text.")
                else:
                    st.success("Draft fields extracted. Review them before signing.")
            st.caption(
                "OCR is draft autofill only. Review every field manually; the Ed25519 signature is the actual proof."
            )
            if st.session_state.get("ocr_raw_text"):
                with st.expander("OCR extracted text"):
                    st.text(st.session_state["ocr_raw_text"][:3000])

        c1, c2, c3 = st.columns(3)
        default_id = f"CERT-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        doc_id = c1.text_input("Document ID", value=default_id)
        issuer = c2.text_input(
            "Issuer Name",
            value=st.session_state["ocr_issuer"],
            key="issue_issuer",
        )
        ttl_days = c3.number_input("Validity (days)", min_value=1, max_value=3650, value=365)
        s1, s2, s3 = st.columns(3)
        student_name = s1.text_input(
            "Student Name",
            value=st.session_state["ocr_student_name"],
            placeholder="Optional",
            key="issue_student_name",
        )
        usn = s2.text_input(
            "USN",
            value=st.session_state["ocr_usn"],
            placeholder="Optional",
            key="issue_usn",
        )
        marks_obtained = s3.text_input(
            "Marks Obtained",
            value=st.session_state["ocr_marks_obtained"],
            placeholder="e.g. 540/600",
            key="issue_marks_obtained",
        )

        if up_issue is not None and st.button("Authenticate & Generate QR + Watermark", type="primary"):
            raw = up_issue.getvalue()
            ledger = _get_ledger() if use_ledger else None
            with st.spinner("Signing, computing perceptual Merkle grid, and embedding covert DCT watermark..."):
                issued = issue_document(
                    raw_bytes=raw,
                    filename=up_issue.name,
                    doc_id=doc_id.strip() or default_id,
                    keypair=kp,
                    issuer=issuer.strip() or "Demo Issuer",
                    ttl_seconds=int(ttl_days) * 86400,
                    ledger=ledger,
                    student_name=student_name.strip() or None,
                    usn=usn.strip() or None,
                    marks_obtained=marks_obtained.strip() or None,
                )

            st.success(f"Authenticated **{issued.output_filename}** in **{issued.elapsed_ms:.1f} ms**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Document Type", issued.doc_type.upper())
            psnr = issued.watermark_info.get("psnr_db")
            m2.metric("Watermark PSNR", f"{psnr:.2f} dB" if psnr is not None else "N/A (DOCX)")
            m3.metric("Ledger Recorded", "Yes" if issued.ledger_entry else "No (Offline)")

            orig_prev = _preview_bgr(raw, up_issue.name)
            auth_prev = _preview_bgr(issued.authenticated_bytes, issued.output_filename)
            if orig_prev is not None and auth_prev is not None:
                pa, pb = st.columns(2)
                pa.image(_bgr_to_rgb(orig_prev), caption="Original Document", use_container_width=True)
                pb.image(
                    _bgr_to_rgb(auth_prev),
                    caption="Authenticated (Overt QR + Invisible DCT Watermark)",
                    use_container_width=True,
                )

            mime_map = {
                "image": "image/png",
                "pdf": "application/pdf",
                "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            }
            st.download_button(
                label=f"⬇️ Download {issued.output_filename}",
                data=issued.authenticated_bytes,
                file_name=issued.output_filename,
                mime=mime_map.get(issued.doc_type, "application/octet-stream"),
                type="primary",
            )

            with st.expander("Signed Bundle Payload"):
                st.json(issued.signed_bundle)

    # ------------------------------------------------------------------
    # TAB 2: Verify Document
    # ------------------------------------------------------------------
    with tab_verify:
        st.subheader("Verify Any Real or Fake Document")
        up_verify = st.file_uploader(
            "Upload PNG, JPG, PDF, or DOCX to verify",
            type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx"],
            key="verify_upload",
        )
        ev1, ev2, ev3 = st.columns(3)
        expected_name = ev1.text_input("Expected Student Name", value="", placeholder="Optional")
        expected_usn = ev2.text_input("Expected USN", value="", placeholder="Optional")
        expected_marks = ev3.text_input("Expected Marks Obtained", value="", placeholder="Optional")
        if up_verify is not None and st.button("Verify Authenticity", type="primary"):
            raw = up_verify.getvalue()
            ledger = _get_ledger() if (use_ledger and LEDGER_PATH.exists()) else None
            with st.spinner("Checking Ed25519 signature, covert DCT watermark, and dual-hash grid..."):
                res = verify_document(
                    raw_bytes=raw,
                    filename=up_verify.name,
                    public_key=kp.public_key,
                    ledger=ledger,
                    expected_student_name=expected_name.strip() or None,
                    expected_usn=expected_usn.strip() or None,
                    expected_marks_obtained=expected_marks.strip() or None,
                )
            _render_auth_details(res, raw, up_verify.name)

    # ------------------------------------------------------------------
    # TAB 3: Quick Attack Playground
    # ------------------------------------------------------------------
    with tab_playground:
        st.subheader("One-Click Live Attack & Robustness Demo")
        st.write(
            "Generates a fresh certificate in memory and runs the authentication verifier "
            "against real, compressed, tampered, and QR-transplant attacks."
        )
        scenario = st.selectbox(
            "Choose a scenario to test:",
            [
                "Real PNG (untouched)",
                "Real JPG (JPEG Q=80 compressed)",
                "Fake PNG (CGPA altered in image)",
                "Fake PNG (real QR pasted onto fake certificate)",
                "Real PDF (multi-page untouched)",
                "Fake PDF (text injected on page 2)",
                "Real DOCX (untouched)",
                "Fake DOCX (paragraph 2 altered)",
            ],
        )

        if st.button("Run Scenario", type="primary"):
            ledger = _get_ledger() if use_ledger else None
            if scenario in (
                "Real PNG (untouched)",
                "Real JPG (JPEG Q=80 compressed)",
                "Fake PNG (CGPA altered in image)",
                "Fake PNG (real QR pasted onto fake certificate)",
            ):
                issued = issue_document(
                    make_demo_png(), "cert.png", "PLAY-IMG-001", kp, ledger=ledger
                )
                auth_img = decode_image_bytes(issued.authenticated_bytes)

                if scenario == "Real PNG (untouched)":
                    test_bytes, test_name = issued.authenticated_bytes, "real_auth.png"
                elif scenario == "Real JPG (JPEG Q=80 compressed)":
                    _, buf = cv2.imencode(".jpg", auth_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    test_bytes, test_name = buf.tobytes(), "real_compressed_q80.jpg"
                elif scenario == "Fake PNG (CGPA altered in image)":
                    edited = auth_img.copy()
                    cv2.rectangle(edited, (145, 385), (640, 460), (248, 248, 248), -1)
                    cv2.putText(
                        edited,
                        "CGPA: 10.0 / 10.0  FORGED",
                        (160, 428),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.95,
                        (0, 0, 0),
                        3,
                    )
                    _, buf = cv2.imencode(".png", edited)
                    test_bytes, test_name = buf.tobytes(), "fake_edited_grade.png"
                else:
                    fake_bg = np.full_like(auth_img, 240)
                    cv2.putText(
                        fake_bg,
                        "COMPLETELY FAKE CERT",
                        (140, 260),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (10, 10, 10),
                        4,
                    )
                    qb = issued.signed_bundle["p"]["qb"]
                    h, w = auth_img.shape[:2]
                    x1, y1 = int(qb[0] * w), int(qb[1] * h)
                    x2, y2 = int((qb[0] + qb[2]) * w), int((qb[1] + qb[3]) * h)
                    fake_bg[y1:y2, x1:x2] = auth_img[y1:y2, x1:x2]
                    _, buf = cv2.imencode(".png", fake_bg)
                    test_bytes, test_name = buf.tobytes(), "fake_qr_transplant.png"

            elif scenario in ("Real PDF (multi-page untouched)", "Fake PDF (text injected on page 2)"):
                issued = issue_document(
                    make_demo_pdf(), "transcript.pdf", "PLAY-PDF-001", kp, ledger=ledger
                )
                if scenario == "Real PDF (multi-page untouched)":
                    test_bytes, test_name = issued.authenticated_bytes, "real_transcript.pdf"
                else:
                    import pymupdf as fitz

                    with fitz.open(stream=issued.authenticated_bytes, filetype="pdf") as pdf_doc:
                        pdf_doc[1].insert_text((80, 160), "ADDED FAKE GRADE LINE", fontsize=16)
                        test_bytes = pdf_doc.tobytes()
                    test_name = "fake_transcript_p2_edited.pdf"

            else:
                from docx import Document

                issued = issue_document(
                    make_demo_docx(), "letter.docx", "PLAY-DOCX-001", kp, ledger=ledger
                )
                if scenario == "Real DOCX (untouched)":
                    test_bytes, test_name = issued.authenticated_bytes, "real_letter.docx"
                else:
                    doc = Document(io.BytesIO(issued.authenticated_bytes))
                    doc.paragraphs[2].text = "Final CGPA: 10.0 out of 10.0"
                    buf = io.BytesIO()
                    doc.save(buf)
                    test_bytes, test_name = buf.getvalue(), "fake_letter_edited.docx"

            res = verify_document(test_bytes, test_name, kp.public_key, ledger=ledger)
            _render_auth_details(res, test_bytes, test_name)

    # ------------------------------------------------------------------
    # TAB 4: Lifecycle Ledger (Optional)
    # ------------------------------------------------------------------
    with tab_ledger:
        st.subheader("Optional Hash-Chained Lifecycle Ledger")
        st.write(
            "Tracks `ISSUE` and `REVOKE` events in an append-only SQLite hash chain "
            "(no blockchain or gas fees needed)."
        )

        rc1, rc2, rc3 = st.columns([2, 2, 1])
        rev_id = rc1.text_input("Document ID to revoke", value="")
        rev_reason = rc2.text_input("Reason", value="Revoked by issuer")
        if rc3.button("Revoke", type="secondary") and rev_id.strip():
            entry = revoke_document(_get_ledger(), rev_id.strip(), reason=rev_reason.strip())
            st.warning(f"Revoked `{rev_id.strip()}` (seq={entry['seq']}).")

        if st.button("Verify Hash Chain Integrity"):
            if LEDGER_PATH.exists():
                ok, count = _get_ledger().verify_chain()
                if ok:
                    st.success(f"Hash chain VALID — {count} linked entries verified from genesis.")
                else:
                    st.error(f"Hash chain BROKEN — tampering detected in SQLite ledger ({count} entries)!")
            else:
                st.info("No ledger database created yet.")

        if LEDGER_PATH.exists():
            with sqlite3.connect(LEDGER_PATH) as conn:
                rows = conn.execute(
                    """
                    SELECT seq, created_at, event_type, doc_id, prev_hash, entry_hash
                    FROM ledger_entries ORDER BY seq DESC LIMIT 25
                    """
                ).fetchall()
            if rows:
                table_data = [
                    {
                        "seq": r[0],
                        "created_at": r[1][:19],
                        "event": r[2],
                        "doc_id": r[3],
                        "prev_hash": r[4][:12] + "...",
                        "entry_hash": r[5][:12] + "...",
                    }
                    for r in rows
                ]
                st.dataframe(table_data, use_container_width=True, hide_index=True)
            else:
                st.info("Ledger exists but has no entries yet.")
        else:
            st.info("Issue a document with the ledger enabled to initialize `auth/demo_output/ledger.db`.")


if __name__ == "__main__":
    main()
