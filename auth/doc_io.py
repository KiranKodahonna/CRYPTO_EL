"""Unified document IO for Images (PNG/JPG/WEBP/BMP), PDFs, and Word (.docx) files."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf as fitz
from docx import Document
from docx.shared import Inches

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PDF_EXTS = {".pdf"}
DOCX_EXTS = {".docx"}

PDF_METADATA_PREFIX = "CRYPTO_EL_BUNDLE:"
DOCX_BUNDLE_ENTRY = "crypto_el_bundle.json"


def detect_doc_type(filename: str | Path, raw_bytes: bytes | None = None) -> str:
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in PDF_EXTS:
        return "pdf"
    if ext in DOCX_EXTS:
        return "docx"
    if raw_bytes:
        if raw_bytes.startswith(b"%PDF"):
            return "pdf"
        if raw_bytes.startswith(b"PK\x03\x04"):
            return "docx"
    raise ValueError(f"Unsupported document format: '{ext or 'unknown'}'. Use PNG/JPG/PDF/DOCX.")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def encode_image_png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# PDF (PyMuPDF / fitz)
# ---------------------------------------------------------------------------

def pdf_page1_to_bgr(raw_bytes: bytes, dpi: int = 150) -> tuple[np.ndarray, float, float]:
    """Rasterize page 1 of a PDF to BGR numpy array; return (bgr, width_pt, height_pt)."""
    with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages.")
        page = doc[0]
        rect = page.rect
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, float(rect.width), float(rect.height)


def pdf_extra_pages_text(raw_bytes: bytes) -> list[str]:
    """Extract text from pages 2..N so multi-page PDF edits are also caught."""
    texts: list[str] = []
    with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
        for i in range(1, doc.page_count):
            texts.append(doc[i].get_text("text"))
    return texts


def pdf_extract_metadata_bundle(raw_bytes: bytes) -> str | None:
    with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
        meta = doc.metadata or {}
        kw = meta.get("keywords") or ""
        if kw.startswith(PDF_METADATA_PREFIX):
            return kw[len(PDF_METADATA_PREFIX) :].strip()
    return None


def build_authenticated_pdf(
    original_pdf_bytes: bytes,
    authenticated_page1_bgr: np.ndarray,
    bundle_json: str,
) -> bytes:
    """Replace page 1 with the authenticated raster (QR + covert DCT) and preserve pages 2..N."""
    png_bytes = encode_image_png_bytes(authenticated_page1_bgr)
    with fitz.open(stream=original_pdf_bytes, filetype="pdf") as src:
        out = fitz.open()
        rect = src[0].rect
        new_p1 = out.new_page(width=rect.width, height=rect.height)
        new_p1.insert_image(rect, stream=png_bytes)

        if src.page_count > 1:
            out.insert_pdf(src, from_page=1, to_page=src.page_count - 1)

        meta = dict(src.metadata or {})
        meta["keywords"] = PDF_METADATA_PREFIX + bundle_json
        out.set_metadata(meta)
        return out.tobytes(deflate=True)


# ---------------------------------------------------------------------------
# Word documents (.docx)
# ---------------------------------------------------------------------------

def docx_extract_chunks(raw_bytes: bytes) -> list[str]:
    """Extract all paragraphs and table cell texts in deterministic document order."""
    doc = Document(io.BytesIO(raw_bytes))
    chunks: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            chunks.append(p.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip(" |"):
                chunks.append(row_text)
    return chunks


def docx_extract_embedded_qr_and_meta(
    raw_bytes: bytes,
) -> tuple[str | None, np.ndarray | None]:
    """Return (metadata_bundle_json_or_none, last_qr_image_bgr_or_none) from a .docx."""
    meta_bundle: str | None = None
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        if DOCX_BUNDLE_ENTRY in zf.namelist():
            meta_bundle = zf.read(DOCX_BUNDLE_ENTRY).decode("utf-8").strip()

    doc = Document(io.BytesIO(raw_bytes))
    # Check both body and footer/header parts for embedded QR PNG images
    qr_img: np.ndarray | None = None
    candidate_parts = [doc.part]
    for sec in doc.sections:
        candidate_parts.append(sec.footer.part)
        candidate_parts.append(sec.header.part)

    for owner in candidate_parts:
        image_rels = [
            rel
            for rel in owner.related_parts.values()
            if getattr(rel, "content_type", "").startswith("image/")
        ]
        for part in reversed(image_rels):
            try:
                img = decode_image_bytes(part.blob)
                qr_img = img
                break
            except ValueError:
                continue
        if qr_img is not None:
            break

    return meta_bundle, qr_img


def build_authenticated_docx(
    original_docx_bytes: bytes,
    qr_bgr: np.ndarray,
    bundle_json: str,
    doc_id: str,
) -> bytes:
    """Embed signed QR image and full bundle JSON inside a .docx ZIP without altering body text."""
    doc = Document(io.BytesIO(original_docx_bytes))

    # Add a compact, clearly labeled verification QR block in the primary section footer
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.text = f"Authenticated Document ID: {doc_id}  "
    run = p.add_run()
    qr_png = encode_image_png_bytes(qr_bgr)
    run.add_picture(io.BytesIO(qr_png), width=Inches(1.35))

    docx_buf = io.BytesIO()
    doc.save(docx_buf)
    docx_buf.seek(0)

    # Store full bundle JSON as a sidecar entry inside the .docx ZIP (no 255-char limit)
    out = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "r") as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename != DOCX_BUNDLE_ENTRY:
                zout.writestr(item, zin.read(item.filename))
        zout.writestr(DOCX_BUNDLE_ENTRY, bundle_json.encode("utf-8"))
    return out.getvalue()
