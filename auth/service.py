"""High-level standalone Document Authentication service (Images, PDF, DOCX)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric import ed25519

from auth.doc_io import (
    build_authenticated_docx,
    build_authenticated_pdf,
    decode_image_bytes,
    detect_doc_type,
    docx_extract_chunks,
    docx_extract_embedded_qr_and_meta,
    encode_image_png_bytes,
    pdf_extract_metadata_bundle,
    pdf_extra_pages_text,
    pdf_page1_to_bgr,
)
from auth.keys import KeyPair, blake2b_hex
from auth.ledger import HashChainedLedger
from auth.perceptual import (
    DEFAULT_GRID_SIZE,
    DEFAULT_HAMMING_THRESHOLD,
    compare_block_grids,
    compute_block_phashes,
    compute_text_chunks_merkle,
    merkle_root_hex,
    normalize_text,
    pack_block_hashes_b64,
    unpack_block_hashes_b64,
)
from auth.qr_bundle import (
    build_signed_bundle,
    decode_qr_with_bbox,
    default_qr_box_norm,
    embed_qr_into_image,
    make_qr_bgr,
    parse_bundle,
    serialize_bundle,
    verify_signed_bundle,
)
from auth.watermark import (
    DEFAULT_BER_THRESHOLD,
    DEFAULT_MAX_COPIES,
    DEFAULT_STRENGTH,
    bit_error_rate,
    compute_covert_commitment_bits,
    embed_covert_watermark,
    extract_covert_watermark,
    quantize_qr_box,
)

DEFAULT_TTL_SECONDS = 365 * 24 * 3600  # 1 year
DOCX_QR_PIXEL_SIZE = 440


@dataclass
class IssueResult:
    doc_id: str
    doc_type: str
    authenticated_bytes: bytes
    output_filename: str
    signed_bundle: dict[str, Any]
    watermark_info: dict[str, Any] = field(default_factory=dict)
    ledger_entry: dict[str, Any] | None = None
    elapsed_ms: float = 0.0


@dataclass
class AuthResult:
    verdict: str
    doc_type: str
    doc_id: str | None
    crypto_status: str
    content_status: str
    watermark_status: str
    lifecycle_status: str
    student: dict[str, str] | None = None
    student_status: str = "NOT_PRESENT"
    tampered_blocks: list[dict[str, Any]] = field(default_factory=list)
    tampered_text_indices: list[int] = field(default_factory=list)
    ai_handoff_recommended: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0


def auth_result_to_dict(res: AuthResult) -> dict[str, Any]:
    return asdict(res)


def _now_unix() -> int:
    return int(time.time())


def _normalize_student_metadata(
    student_name: str | None = None,
    usn: str | None = None,
    marks_obtained: str | float | int | None = None,
) -> dict[str, str]:
    name = str(student_name).strip() if student_name is not None else ""
    normalized_usn = str(usn).strip() if usn is not None else ""
    if marks_obtained is None:
        marks = ""
    elif isinstance(marks_obtained, str):
        marks = marks_obtained.strip()
    else:
        marks = str(marks_obtained).strip()
    return {
        "name": name,
        "usn": normalized_usn,
        "marks_obtained": marks,
    }


def _student_from_payload(payload: dict[str, Any]) -> dict[str, str] | None:
    student = payload.get("student")
    if not isinstance(student, dict):
        return None
    return _normalize_student_metadata(
        student_name=student.get("name"),
        usn=student.get("usn"),
        marks_obtained=student.get("marks_obtained"),
    )


def _compare_student_metadata(
    signed_student: dict[str, str] | None,
    expected_name: str | None,
    expected_usn: str | None,
    expected_marks: str | float | int | None,
) -> tuple[str, dict[str, bool]]:
    expected = _normalize_student_metadata(expected_name, expected_usn, expected_marks)
    has_expected = any(expected.values())
    if not has_expected:
        return ("SIGNED" if signed_student else "NOT_PRESENT"), {}
    if signed_student is None:
        return "MISSING_IN_SIGNED_BUNDLE", {}
    mismatches = {
        key: bool(expected[key]) and expected[key] != signed_student[key]
        for key in ("name", "usn", "marks_obtained")
    }
    if any(mismatches.values()):
        return "MISMATCH", mismatches
    return "MATCH", mismatches


def _qr_bbox_close(
    expected_norm: tuple[float, float, float, float],
    detected_norm: tuple[float, float, float, float] | None,
    center_tol: float = 0.06,
    max_size_ratio_diff: float = 0.45,
) -> bool:
    """Compare QR center & approximate size.

    OpenCV returns the tight finder-pattern box (excluding the 4-module white
    quiet zone), whereas expected_norm includes the quiet zone/canvas padding.
    Checking the center + loose size bounds catches any moved/transplanted QR
    without false positives from quiet-zone padding.
    """
    if detected_norm is None:
        return True
    ex, ey, ew, eh = expected_norm
    dx, dy, dw, dh = detected_norm
    ecx, ecy = ex + ew * 0.5, ey + eh * 0.5
    dcx, dcy = dx + dw * 0.5, dy + dh * 0.5
    if abs(ecx - dcx) > center_tol or abs(ecy - dcy) > center_tol:
        return False
    if ew > 0 and abs(dw - ew) / ew > max_size_ratio_diff:
        return False
    if eh > 0 and abs(dh - eh) / eh > max_size_ratio_diff:
        return False
    return True


def _prepare_visual_image_for_issue(img_bgr: np.ndarray) -> np.ndarray:
    """Ensure image dimensions are at least 512px on the shorter side and multiples of 8."""
    h, w = img_bgr.shape[:2]
    min_side = min(h, w)
    work = img_bgr
    if min_side < 512:
        scale = 512.0 / min_side
        work = cv2.resize(
            img_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    h, w = work.shape[:2]
    new_h = max(64, (h // 8) * 8)
    new_w = max(64, (w // 8) * 8)
    if (new_h, new_w) != (h, w):
        work = cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return work


def issue_document(
    raw_bytes: bytes,
    filename: str,
    doc_id: str,
    keypair: KeyPair,
    issuer: str = "Demo Issuer",
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    grid_size: int = DEFAULT_GRID_SIZE,
    wm_strength: float = DEFAULT_STRENGTH,
    wm_max_copies: int = DEFAULT_MAX_COPIES,
    ledger: HashChainedLedger | None = None,
    student_name: str | None = None,
    usn: str | None = None,
    marks_obtained: str | float | int | None = None,
) -> IssueResult:
    """Authenticate an Image, PDF, or DOCX using Ed25519 + Dual-Hash + Covert DCT."""
    t0 = time.perf_counter()
    doc_type = detect_doc_type(filename, raw_bytes)
    now = _now_unix()
    exp = now + ttl_seconds if ttl_seconds > 0 else 0
    student = _normalize_student_metadata(student_name, usn, marks_obtained)
    has_student_metadata = any(student.values())

    watermark_info: dict[str, Any] = {}
    if doc_type in ("image", "pdf"):
        if doc_type == "image":
            base_bgr = decode_image_bytes(raw_bytes)
            extra_text_hash = ""
            out_name = f"{filename.rsplit('.', 1)[0]}_auth.png"
        else:
            base_bgr, _, _ = pdf_page1_to_bgr(raw_bytes, dpi=150)
            extra_pages = pdf_extra_pages_text(raw_bytes)
            extra_text_hash = (
                blake2b_hex(normalize_text("\n".join(extra_pages)).encode("utf-8"), digest_size=16)
                if extra_pages
                else ""
            )
            out_name = f"{filename.rsplit('.', 1)[0]}_auth.pdf"

        work_bgr = _prepare_visual_image_for_issue(base_bgr)
        h, w = work_bgr.shape[:2]
        qr_box = default_qr_box_norm(w, h)

        # 1. Embed covert DCT watermark first (zero circular dependency with pHash):
        #    binds doc_id + issuer key_id + quantized QR position to image pixels.
        commitment_bits = compute_covert_commitment_bits(doc_id, keypair.key_id, qr_box)
        wm_bgr, watermark_info = embed_covert_watermark(
            work_bgr,
            commitment_bits,
            qr_box_norm=qr_box,
            strength=wm_strength,
            max_copies=wm_max_copies,
        )

        # 2. Compute dual-hash perceptual Merkle grid on the watermarked page
        #    (QR slot masked out) -> guaranteed distance=0 on untouched docs!
        block_hashes = compute_block_phashes(wm_bgr, grid_size=grid_size, qr_box_norm=qr_box)
        m_root = merkle_root_hex(block_hashes, digest_size=16)

        payload: dict[str, Any] = {
            "v": 2,
            "alg": "ed25519",
            "id": doc_id,
            "iss": issuer,
            "kid": keypair.key_id,
            "iat": now,
            "exp": exp,
            "dt": doc_type,
            "gs": grid_size,
            "mr": m_root,
            "bh": pack_block_hashes_b64(block_hashes),
            "qb": [round(v, 4) for v in qr_box],
            "sz": [w, h],
        }
        if extra_text_hash:
            payload["tx"] = extra_text_hash
        if has_student_metadata:
            payload["student"] = student

        bundle = build_signed_bundle(keypair.private_key, payload)
        bundle_json = serialize_bundle(bundle)

        # Embed overt QR after watermarking so QR pixels stay 100% crisp
        final_bgr = embed_qr_into_image(wm_bgr, bundle_json, qr_box)

        if doc_type == "image":
            out_bytes = encode_image_png_bytes(final_bgr)
        else:
            out_bytes = build_authenticated_pdf(raw_bytes, final_bgr, bundle_json)

        # Compute final hard hash of the authenticated output bytes for optional ledger
        output_hard_hash = blake2b_hex(out_bytes, digest_size=32)

    else:
        # DOCX: canonical text-chunk Merkle root + exact text digest + signed QR footer
        chunks = docx_extract_chunks(raw_bytes)
        m_root, chunk_hashes = compute_text_chunks_merkle(chunks, digest_size=16)
        full_norm = normalize_text("\n".join(chunks)).encode("utf-8")
        text_hard_hash = blake2b_hex(full_norm, digest_size=16)

        payload = {
            "v": 2,
            "alg": "ed25519",
            "id": doc_id,
            "iss": issuer,
            "kid": keypair.key_id,
            "iat": now,
            "exp": exp,
            "dt": "docx",
            "hr": text_hard_hash,
            "mr": m_root,
            "ch": pack_block_hashes_b64(chunk_hashes),
            "cc": len(chunks),
        }
        if has_student_metadata:
            payload["student"] = student
        bundle = build_signed_bundle(keypair.private_key, payload)
        bundle_json = serialize_bundle(bundle)
        qr_bgr = make_qr_bgr(bundle_json, target_size_px=DOCX_QR_PIXEL_SIZE)
        out_bytes = build_authenticated_docx(raw_bytes, qr_bgr, bundle_json, doc_id=doc_id)
        out_name = f"{filename.rsplit('.', 1)[0]}_auth.docx"
        output_hard_hash = blake2b_hex(out_bytes, digest_size=32)
        watermark_info = {"mode": "not_applicable_for_docx_xml"}

    ledger_entry = None
    if ledger is not None:
        ledger_entry = ledger.append(
            "ISSUE",
            doc_id,
            {
                "doc_type": doc_type,
                "key_id": keypair.key_id,
                "merkle_root": m_root,
                "output_blake2b": output_hard_hash,
                "student": student if has_student_metadata else None,
            },
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return IssueResult(
        doc_id=doc_id,
        doc_type=doc_type,
        authenticated_bytes=out_bytes,
        output_filename=out_name,
        signed_bundle=bundle,
        watermark_info=watermark_info,
        ledger_entry=ledger_entry,
        elapsed_ms=elapsed_ms,
    )


def revoke_document(
    ledger: HashChainedLedger,
    doc_id: str,
    reason: str = "Revoked by issuer",
) -> dict[str, Any]:
    """Append a REVOKE lifecycle event to the optional hash-chained ledger."""
    return ledger.append("REVOKE", doc_id, {"reason": reason})


def verify_document(
    raw_bytes: bytes,
    filename: str,
    public_key: ed25519.Ed25519PublicKey,
    hamming_threshold: int = DEFAULT_HAMMING_THRESHOLD,
    ber_threshold: float = DEFAULT_BER_THRESHOLD,
    wm_max_copies: int = DEFAULT_MAX_COPIES,
    ledger: HashChainedLedger | None = None,
    check_expiry: bool = True,
    expected_student_name: str | None = None,
    expected_usn: str | None = None,
    expected_marks_obtained: str | float | int | None = None,
) -> AuthResult:
    """Verify an Image, PDF, or DOCX offline using cryptography + DCT watermark."""
    t0 = time.perf_counter()
    doc_type = detect_doc_type(filename, raw_bytes)

    if doc_type in ("image", "pdf"):
        result = _verify_visual_doc(
            raw_bytes=raw_bytes,
            doc_type=doc_type,
            public_key=public_key,
            hamming_threshold=hamming_threshold,
            ber_threshold=ber_threshold,
            wm_max_copies=wm_max_copies,
            ledger=ledger,
            check_expiry=check_expiry,
            expected_student_name=expected_student_name,
            expected_usn=expected_usn,
            expected_marks_obtained=expected_marks_obtained,
        )
    else:
        result = _verify_docx(
            raw_bytes=raw_bytes,
            public_key=public_key,
            ledger=ledger,
            check_expiry=check_expiry,
            expected_student_name=expected_student_name,
            expected_usn=expected_usn,
            expected_marks_obtained=expected_marks_obtained,
        )

    result.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


def _check_lifecycle(
    payload: dict[str, Any],
    ledger: HashChainedLedger | None,
    check_expiry: bool,
) -> str:
    now = _now_unix()
    exp = int(payload.get("exp") or 0)
    if check_expiry and exp > 0 and now > exp:
        return "EXPIRED"
    if ledger is not None:
        doc_id = str(payload.get("id", ""))
        status = ledger.get_doc_status(doc_id)
        if status == "REVOKED":
            return "REVOKED"
        return status
    return "UNCHECKED_OFFLINE"


def _verify_visual_doc(
    raw_bytes: bytes,
    doc_type: str,
    public_key: ed25519.Ed25519PublicKey,
    hamming_threshold: int,
    ber_threshold: float,
    wm_max_copies: int,
    ledger: HashChainedLedger | None,
    check_expiry: bool,
    expected_student_name: str | None = None,
    expected_usn: str | None = None,
    expected_marks_obtained: str | float | int | None = None,
) -> AuthResult:
    if doc_type == "image":
        img_bgr = decode_image_bytes(raw_bytes)
        meta_bundle_text = None
    else:
        img_bgr, _, _ = pdf_page1_to_bgr(raw_bytes, dpi=150)
        meta_bundle_text = pdf_extract_metadata_bundle(raw_bytes)

    qr_text, detected_bbox = decode_qr_with_bbox(img_bgr)
    bundle_text = qr_text or meta_bundle_text
    proof_source = "overt_qr" if qr_text else ("pdf_metadata" if meta_bundle_text else "none")

    if not bundle_text:
        return AuthResult(
            verdict="UNAUTHENTICATED_NO_PROOF",
            doc_type=doc_type,
            doc_id=None,
            crypto_status="NO_QR_FOUND",
            content_status="UNKNOWN",
            watermark_status="SKIPPED",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    bundle = parse_bundle(bundle_text)
    if bundle is None:
        return AuthResult(
            verdict="UNAUTHENTICATED_MALFORMED_PROOF",
            doc_type=doc_type,
            doc_id=None,
            crypto_status="MALFORMED_BUNDLE",
            content_status="UNKNOWN",
            watermark_status="SKIPPED",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    sig_ok, payload = verify_signed_bundle(public_key, bundle)
    if not sig_ok or payload is None:
        return AuthResult(
            verdict="TAMPERED_INVALID_SIGNATURE",
            doc_type=doc_type,
            doc_id=payload.get("id") if isinstance(payload, dict) else None,
            crypto_status="INVALID_SIGNATURE",
            content_status="UNKNOWN",
            watermark_status="SKIPPED",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    doc_id = str(payload.get("id", ""))
    signed_student = _student_from_payload(payload)
    student_status, student_mismatches = _compare_student_metadata(
        signed_student,
        expected_student_name,
        expected_usn,
        expected_marks_obtained,
    )
    grid_size = int(payload.get("gs", DEFAULT_GRID_SIZE))
    m_root_ref = str(payload.get("mr", ""))
    qb_list = payload.get("qb")
    if not isinstance(qb_list, list) or len(qb_list) != 4:
        return AuthResult(
            verdict="UNAUTHENTICATED_MALFORMED_PROOF",
            doc_type=doc_type,
            doc_id=doc_id,
            crypto_status="INVALID_QR_BBOX",
            content_status="UNKNOWN",
            watermark_status="SKIPPED",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )
    qr_box_ref = tuple(float(v) for v in qb_list)
    sz_list = payload.get("sz")
    expected_size = (int(sz_list[0]), int(sz_list[1])) if isinstance(sz_list, list) and len(sz_list) == 2 else None

    # 1. Lifecycle check (expiry + optional hash-chained ledger revocation)
    lifecycle_status = _check_lifecycle(payload, ledger, check_expiry)

    # 2. If PDF metadata and overt QR are both present, verify they match
    if qr_text and meta_bundle_text and qr_text != meta_bundle_text:
        return AuthResult(
            verdict="TAMPERED_QR_SUBSTITUTION",
            doc_type=doc_type,
            doc_id=doc_id,
            crypto_status="SIGNATURE_VALID",
            content_status="UNKNOWN",
            watermark_status="METADATA_QR_MISMATCH",
            lifecycle_status=lifecycle_status,
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    # 3. Covert DCT watermark + QR position binding check
    bbox_ok = _qr_bbox_close(qr_box_ref, detected_bbox) if qr_text else True
    key_id = str(payload.get("kid", ""))
    expected_bits = compute_covert_commitment_bits(doc_id, key_id, qr_box_ref)
    extracted_bits = extract_covert_watermark(
        img_bgr,
        expected_size=expected_size,
        qr_box_norm=qr_box_ref,
        max_copies=wm_max_copies,
    )
    ber = bit_error_rate(expected_bits, extracted_bits)
    wm_ok = bbox_ok and (ber <= ber_threshold)
    wm_status = "VALID" if wm_ok else ("QR_POSITION_MISMATCH" if not bbox_ok else "WATERMARK_MISMATCH")

    # 4. Dual-hash perceptual block grid check
    ref_hashes = unpack_block_hashes_b64(str(payload["bh"]))
    cur_hashes = compute_block_phashes(img_bgr, grid_size=grid_size, qr_box_norm=qr_box_ref)
    grid_cmp = compare_block_grids(
        ref_hashes, cur_hashes, grid_size=grid_size, threshold=hamming_threshold
    )

    # 5. Extra PDF pages (2..N) text integrity check
    extra_pages_ok = True
    if doc_type == "pdf" and payload.get("tx"):
        extra_pages = pdf_extra_pages_text(raw_bytes)
        cur_tx = blake2b_hex(normalize_text("\n".join(extra_pages)).encode("utf-8"), digest_size=16)
        extra_pages_ok = cur_tx == payload["tx"]

    exact_root_match = merkle_root_hex(cur_hashes, digest_size=16) == m_root_ref
    if not extra_pages_ok:
        content_status = "EXTRA_PAGES_TAMPERED"
    elif exact_root_match:
        content_status = "EXACT_VISUAL_MATCH"
    elif grid_cmp["all_within_threshold"]:
        content_status = "COMPRESSED_MATCH"
    else:
        content_status = "VISUAL_BLOCKS_TAMPERED"

    # Final verdict decision tree
    if lifecycle_status in ("REVOKED", "EXPIRED"):
        verdict = f"INVALID_{lifecycle_status}"
        ai_handoff = False
    elif not wm_ok:
        verdict = "TAMPERED_QR_SUBSTITUTION"
        ai_handoff = True
    elif content_status in ("VISUAL_BLOCKS_TAMPERED", "EXTRA_PAGES_TAMPERED"):
        verdict = "TAMPERED_LOCALIZED"
        ai_handoff = True
    elif content_status == "EXACT_VISUAL_MATCH":
        verdict = "VERIFIED_AUTHENTIC"
        ai_handoff = False
    else:
        verdict = "AUTHENTIC_COMPRESSED_COPY"
        ai_handoff = False

    return AuthResult(
        verdict=verdict,
        doc_type=doc_type,
        doc_id=doc_id,
        crypto_status="SIGNATURE_VALID",
        content_status=content_status,
        watermark_status=wm_status,
        lifecycle_status=lifecycle_status,
        student=signed_student,
        student_status=student_status,
        tampered_blocks=grid_cmp["tampered_blocks"],
        ai_handoff_recommended=ai_handoff,
        details={
            "proof_source": proof_source,
            "issuer": payload.get("iss"),
            "key_id": payload.get("kid"),
            "watermark_ber": round(ber, 4),
            "qr_bbox_quantized_expected": list(quantize_qr_box(qr_box_ref)),
            "qr_bbox_detected": [round(v, 4) for v in detected_bbox] if detected_bbox else None,
            "qr_bbox_ok": bbox_ok,
            "grid_comparison": grid_cmp,
            "extra_pages_ok": extra_pages_ok,
            "student_status": student_status,
            "student_mismatches": student_mismatches,
        },
    )


def _verify_docx(
    raw_bytes: bytes,
    public_key: ed25519.Ed25519PublicKey,
    ledger: HashChainedLedger | None,
    check_expiry: bool,
    expected_student_name: str | None = None,
    expected_usn: str | None = None,
    expected_marks_obtained: str | float | int | None = None,
) -> AuthResult:
    meta_bundle_text, qr_img = docx_extract_embedded_qr_and_meta(raw_bytes)
    qr_text = None
    if qr_img is not None:
        qr_text, _ = decode_qr_with_bbox(qr_img)

    bundle_text = qr_text or meta_bundle_text
    proof_source = "docx_qr" if qr_text else ("docx_metadata" if meta_bundle_text else "none")

    if not bundle_text:
        return AuthResult(
            verdict="UNAUTHENTICATED_NO_PROOF",
            doc_type="docx",
            doc_id=None,
            crypto_status="NO_PROOF_FOUND",
            content_status="UNKNOWN",
            watermark_status="NOT_APPLICABLE",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    bundle = parse_bundle(bundle_text)
    if bundle is None:
        return AuthResult(
            verdict="UNAUTHENTICATED_MALFORMED_PROOF",
            doc_type="docx",
            doc_id=None,
            crypto_status="MALFORMED_BUNDLE",
            content_status="UNKNOWN",
            watermark_status="NOT_APPLICABLE",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    sig_ok, payload = verify_signed_bundle(public_key, bundle)
    if not sig_ok or payload is None:
        return AuthResult(
            verdict="TAMPERED_INVALID_SIGNATURE",
            doc_type="docx",
            doc_id=payload.get("id") if isinstance(payload, dict) else None,
            crypto_status="INVALID_SIGNATURE",
            content_status="UNKNOWN",
            watermark_status="NOT_APPLICABLE",
            lifecycle_status="UNKNOWN",
            ai_handoff_recommended=True,
            details={"proof_source": proof_source},
        )

    doc_id = str(payload.get("id", ""))
    signed_student = _student_from_payload(payload)
    student_status, student_mismatches = _compare_student_metadata(
        signed_student,
        expected_student_name,
        expected_usn,
        expected_marks_obtained,
    )
    lifecycle_status = _check_lifecycle(payload, ledger, check_expiry)

    # Cross-check QR vs metadata if both exist
    qr_meta_ok = True
    if qr_text and meta_bundle_text and qr_text != meta_bundle_text:
        qr_meta_ok = False

    chunks = docx_extract_chunks(raw_bytes)
    cur_m_root, cur_chunk_hashes = compute_text_chunks_merkle(chunks, digest_size=16)
    cur_hard = blake2b_hex(normalize_text("\n".join(chunks)).encode("utf-8"), digest_size=16)

    ref_chunk_hashes = unpack_block_hashes_b64(str(payload["ch"]))
    tampered_indices: list[int] = []
    max_len = max(len(ref_chunk_hashes), len(cur_chunk_hashes))
    for i in range(max_len):
        r_h = ref_chunk_hashes[i] if i < len(ref_chunk_hashes) else None
        c_h = cur_chunk_hashes[i] if i < len(cur_chunk_hashes) else None
        if r_h != c_h:
            tampered_indices.append(i)

    exact_match = (cur_hard == payload.get("hr")) and (cur_m_root == payload.get("mr"))
    content_status = "EXACT_TEXT_MATCH" if exact_match else "TEXT_CHUNKS_TAMPERED"

    if lifecycle_status in ("REVOKED", "EXPIRED"):
        verdict = f"INVALID_{lifecycle_status}"
        ai_handoff = False
    elif not qr_meta_ok:
        verdict = "TAMPERED_QR_SUBSTITUTION"
        ai_handoff = True
    elif not exact_match:
        verdict = "TAMPERED_LOCALIZED"
        ai_handoff = True
    else:
        verdict = "VERIFIED_AUTHENTIC"
        ai_handoff = False

    return AuthResult(
        verdict=verdict,
        doc_type="docx",
        doc_id=doc_id,
        crypto_status="SIGNATURE_VALID",
        content_status=content_status,
        watermark_status="QR_META_MATCH" if qr_meta_ok else "QR_META_MISMATCH",
        lifecycle_status=lifecycle_status,
        student=signed_student,
        student_status=student_status,
        tampered_text_indices=tampered_indices,
        ai_handoff_recommended=ai_handoff,
        details={
            "proof_source": proof_source,
            "issuer": payload.get("iss"),
            "key_id": payload.get("kid"),
            "expected_chunk_count": payload.get("cc"),
            "actual_chunk_count": len(chunks),
            "student_status": student_status,
            "student_mismatches": student_mismatches,
        },
    )
