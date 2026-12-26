"""CLI demo for the standalone Document Authentication package (`auth/`).

Usage examples:
  1. Full visual demo (creates real, compressed, tampered, transplanted & revoked files):
       python -m auth.demo_cli self-demo

  2. Authenticate your own real file (PNG, JPG, PDF, or DOCX):
       python -m auth.demo_cli issue path/to/real.pdf --doc-id CERT-2026-001

  3. Verify any real or fake file:
       python -m auth.demo_cli verify path/to/file.pdf
       python -m auth.demo_cli verify path/to/file.pdf --no-ledger   # pure offline, no DB

  4. Revoke an issued document (optional ledger lifecycle check):
       python -m auth.demo_cli revoke CERT-2026-001 --reason "Cancelled by issuer"

  5. Check that the SQLite hash-chained ledger itself is untampered:
       python -m auth.demo_cli verify-ledger
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
from docx import Document

from auth import (
    HashChainedLedger,
    auth_result_to_dict,
    issue_document,
    load_or_create_keypair,
    revoke_document,
    verify_document,
)

AUTH_DIR = Path(__file__).resolve().parent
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


def _print_result(label: str, res) -> None:
    d = auth_result_to_dict(res)
    print(f"\n[{label}]")
    print(f"  Verdict            : {d['verdict']}")
    print(f"  Crypto / Signature : {d['crypto_status']}")
    print(f"  Content Check      : {d['content_status']}")
    print(f"  Covert Watermark   : {d['watermark_status']}", end="")
    if "watermark_ber" in d["details"]:
        print(f" (BER={d['details']['watermark_ber']})")
    else:
        print()
    print(f"  Lifecycle          : {d['lifecycle_status']}")
    if d["tampered_blocks"]:
        coords = [(b["row"], b["col"], f"d={b['distance']}") for b in d["tampered_blocks"]]
        print(f"  Tampered Grid Cells: {coords}")
    if d["tampered_text_indices"]:
        print(f"  Tampered Paragraphs: {d['tampered_text_indices']}")
    print(f"  AI Handoff (YOLO)? : {d['ai_handoff_recommended']}")
    print(f"  Time               : {d['elapsed_ms']} ms")


def _cmd_issue(args: argparse.Namespace) -> None:
    in_path = Path(args.file)
    if not in_path.exists():
        raise SystemExit(f"File not found: {in_path}")

    kp = _get_keypair()
    ledger = None if args.no_ledger else _get_ledger()
    raw = in_path.read_bytes()

    issued = issue_document(
        raw_bytes=raw,
        filename=in_path.name,
        doc_id=args.doc_id,
        keypair=kp,
        issuer=args.issuer,
        ledger=ledger,
    )

    out_path = Path(args.out) if args.out else (in_path.parent / issued.output_filename)
    out_path.write_bytes(issued.authenticated_bytes)

    print(f"Issued '{args.doc_id}' ({issued.doc_type})")
    print(f"  Saved to       : {out_path}")
    print(f"  Public key ID  : {kp.key_id}")
    print(f"  Watermark info : {issued.watermark_info}")
    print(f"  Ledger updated : {'No (--no-ledger)' if ledger is None else f'Yes ({LEDGER_PATH})'}")
    print(f"  Time           : {issued.elapsed_ms} ms")


def _cmd_verify(args: argparse.Namespace) -> None:
    in_path = Path(args.file)
    if not in_path.exists():
        raise SystemExit(f"File not found: {in_path}")

    kp = _get_keypair()
    ledger = None if args.no_ledger else (_get_ledger() if LEDGER_PATH.exists() else None)
    raw = in_path.read_bytes()

    res = verify_document(
        raw_bytes=raw,
        filename=in_path.name,
        public_key=kp.public_key,
        ledger=ledger,
    )
    if args.json:
        print(json.dumps(auth_result_to_dict(res), indent=2))
    else:
        _print_result(in_path.name, res)


def _cmd_revoke(args: argparse.Namespace) -> None:
    ledger = _get_ledger()
    entry = revoke_document(ledger, args.doc_id, reason=args.reason)
    print(f"Revoked '{args.doc_id}' (seq={entry['seq']}, hash={entry['entry_hash'][:16]}...)")


def _cmd_verify_ledger(_args: argparse.Namespace) -> None:
    if not LEDGER_PATH.exists():
        print(f"No ledger found at {LEDGER_PATH}.")
        return
    ledger = _get_ledger()
    ok, count = ledger.verify_chain()
    print(f"Ledger chain valid: {ok} (entries: {count}, path: {LEDGER_PATH})")


def make_demo_png() -> bytes:
    img = np.full((720, 1024, 3), 248, dtype=np.uint8)
    rng = np.random.default_rng(seed=7)
    img = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (24, 24), (1000, 696), (40, 60, 120), 6)
    cv2.rectangle(img, (40, 40), (984, 680), (90, 110, 170), 2)
    cv2.putText(img, "CERTIFICATE OF ACHIEVEMENT", (140, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (20, 30, 80), 3)
    cv2.putText(img, "Awarded to: Anantha Rao", (160, 265), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2)
    cv2.putText(img, "Program: M.Tech Computer Science", (160, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2)
    cv2.putText(img, "CGPA: 9.2 / 10.0  |  Year: 2026", (160, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2)
    cv2.putText(img, "Issued by: University Registrar", (160, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2)
    cv2.circle(img, (220, 625), 34, (180, 50, 50), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_demo_pdf() -> bytes:
    doc = fitz.open()
    p1 = doc.new_page(width=792, height=612)
    p1.draw_rect(fitz.Rect(24, 24, 768, 588), color=(0.15, 0.25, 0.5), width=3)
    p1.insert_text((90, 130), "OFFICIAL TRANSCRIPT CERTIFICATE", fontsize=22, color=(0.1, 0.15, 0.4))
    p1.insert_text((90, 210), "Student: Anantha Rao", fontsize=16)
    p1.insert_text((90, 260), "Degree: M.Tech Computer Science", fontsize=16)
    p1.insert_text((90, 310), "CGPA: 9.2", fontsize=16)
    p1.insert_text((90, 460), "Registrar Signature", fontsize=14)
    p2 = doc.new_page(width=792, height=612)
    p2.insert_text((80, 100), "Annexure: Semester Grades Verified", fontsize=16)
    return doc.tobytes()


def make_demo_docx() -> bytes:
    doc = Document()
    doc.add_heading("Official Verification Letter", level=1)
    doc.add_paragraph("This certifies that Anantha Rao completed the M.Tech program.")
    doc.add_paragraph("Final CGPA: 9.2 out of 10.0")
    doc.add_paragraph("Issued by: Academic Office, 2026")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _cmd_self_demo(_args: argparse.Namespace) -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    kp = _get_keypair()
    ledger = _get_ledger()

    raw_png = make_demo_png()
    issued_img = issue_document(raw_png, "cert.png", "DEMO-IMG-001", kp, ledger=ledger)
    auth_png_path = DEMO_DIR / "1_real_auth.png"
    auth_png_path.write_bytes(issued_img.authenticated_bytes)

    auth_img = cv2.imdecode(np.frombuffer(issued_img.authenticated_bytes, np.uint8), cv2.IMREAD_COLOR)

    _, jpg_buf = cv2.imencode(".jpg", auth_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    jpg_path = DEMO_DIR / "2_real_compressed_q80.jpg"
    jpg_path.write_bytes(jpg_buf.tobytes())

    edited = auth_img.copy()
    cv2.rectangle(edited, (145, 385), (640, 460), (248, 248, 248), -1)
    cv2.putText(edited, "CGPA: 10.0 / 10.0  FORGED", (160, 428), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 3)
    _, edit_buf = cv2.imencode(".png", edited)
    edit_path = DEMO_DIR / "3_fake_edited_grade.png"
    edit_path.write_bytes(edit_buf.tobytes())

    fake_bg = np.full_like(auth_img, 240)
    cv2.putText(fake_bg, "COMPLETELY FAKE CERT", (140, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    qb = issued_img.signed_bundle["p"]["qb"]
    h, w = auth_img.shape[:2]
    x1, y1 = int(qb[0] * w), int(qb[1] * h)
    x2, y2 = int((qb[0] + qb[2]) * w), int((qb[1] + qb[3]) * h)
    fake_bg[y1:y2, x1:x2] = auth_img[y1:y2, x1:x2]
    _, tr_buf = cv2.imencode(".png", fake_bg)
    tr_path = DEMO_DIR / "4_fake_qr_transplant.png"
    tr_path.write_bytes(tr_buf.tobytes())

    issued_pdf = issue_document(make_demo_pdf(), "transcript.pdf", "DEMO-PDF-001", kp, ledger=ledger)
    pdf_ok_path = DEMO_DIR / "5_real_transcript.pdf"
    pdf_ok_path.write_bytes(issued_pdf.authenticated_bytes)

    with fitz.open(stream=issued_pdf.authenticated_bytes, filetype="pdf") as pdf_doc:
        pdf_doc[1].insert_text((80, 160), "ADDED FAKE GRADE LINE", fontsize=16)
        pdf_fake_bytes = pdf_doc.tobytes()
    pdf_fake_path = DEMO_DIR / "6_fake_transcript_p2_edited.pdf"
    pdf_fake_path.write_bytes(pdf_fake_bytes)

    issued_docx = issue_document(make_demo_docx(), "letter.docx", "DEMO-DOCX-001", kp, ledger=ledger)
    docx_ok_path = DEMO_DIR / "7_real_letter.docx"
    docx_ok_path.write_bytes(issued_docx.authenticated_bytes)

    docx_doc = Document(io.BytesIO(issued_docx.authenticated_bytes))
    docx_doc.paragraphs[2].text = "Final CGPA: 10.0 out of 10.0"
    docx_buf = io.BytesIO()
    docx_doc.save(docx_buf)
    docx_fake_path = DEMO_DIR / "8_fake_letter_edited.docx"
    docx_fake_path.write_bytes(docx_buf.getvalue())

    print(f"=== Running Document Authentication Demo (files saved in {DEMO_DIR.resolve()}) ===")
    for label, path in [
        ("1. Real PNG (untouched)", auth_png_path),
        ("2. Real JPG (JPEG Q=80 compressed)", jpg_path),
        ("3. Fake PNG (CGPA edited)", edit_path),
        ("4. Fake PNG (real QR pasted on fake cert)", tr_path),
        ("5. Real PDF (multi-page untouched)", pdf_ok_path),
        ("6. Fake PDF (page 2 text added)", pdf_fake_path),
        ("7. Real DOCX (untouched)", docx_ok_path),
        ("8. Fake DOCX (paragraph 2 edited)", docx_fake_path),
    ]:
        res = verify_document(path.read_bytes(), path.name, kp.public_key, ledger=ledger)
        _print_result(label, res)

    revoke_document(ledger, "DEMO-IMG-001", reason="Superseded by corrected certificate")
    res_rev = verify_document(auth_png_path.read_bytes(), auth_png_path.name, kp.public_key, ledger=ledger)
    _print_result("9. Real PNG AFTER Revocation", res_rev)

    chain_ok, count = ledger.verify_chain()
    print(f"\n[Ledger Integrity] valid={chain_ok}, entries={count}, db={LEDGER_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CRYPTO_EL Document Authentication Demo CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("self-demo", help="Generate and verify sample real & fake PNG/JPG/PDF/DOCX files")

    p_issue = sub.add_parser("issue", help="Authenticate a real PNG/JPG/PDF/DOCX document")
    p_issue.add_argument("file", help="Input document path")
    p_issue.add_argument("--doc-id", required=True, help="Unique document ID")
    p_issue.add_argument("--issuer", default="Demo Issuer", help="Issuer name")
    p_issue.add_argument("--out", default=None, help="Optional output path")
    p_issue.add_argument("--no-ledger", action="store_true", help="Skip recording in local ledger")

    p_verify = sub.add_parser("verify", help="Verify a real or fake document")
    p_verify.add_argument("file", help="Document path to verify")
    p_verify.add_argument("--no-ledger", action="store_true", help="Pure offline check (skip ledger)")
    p_verify.add_argument("--json", action="store_true", help="Print full JSON result")

    p_rev = sub.add_parser("revoke", help="Revoke an issued document ID in the local ledger")
    p_rev.add_argument("doc_id", help="Document ID to revoke")
    p_rev.add_argument("--reason", default="Revoked by issuer", help="Reason for revocation")

    sub.add_parser("verify-ledger", help="Verify integrity of the hash-chained ledger")

    args = parser.parse_args()
    dispatch = {
        "self-demo": _cmd_self_demo,
        "issue": _cmd_issue,
        "verify": _cmd_verify,
        "revoke": _cmd_revoke,
        "verify-ledger": _cmd_verify_ledger,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
