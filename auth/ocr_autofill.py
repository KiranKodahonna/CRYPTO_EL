"""Optional OCR helpers for drafting marks-card issuance fields."""

from __future__ import annotations

import re
from pathlib import Path
import shutil

import cv2

from auth.doc_io import detect_doc_type, decode_image_bytes, pdf_page1_to_bgr


_EMPTY = {
    "issuer": "",
    "student_name": "",
    "usn": "",
    "marks_obtained": "",
    "raw_text": "",
}

def _extract_usn(text: str) -> str:
    patterns = [
        r"\bUSN\s*[:\-]?\s*([A-Z0-9][A-Z0-9./-]*[0-9][A-Z0-9./-]*)\b",
        r"\b\d{1,2}[A-Z]{1,2}\d{2}[A-Z]{2,3}\d{3,4}\b",
        r"\b\d?[A-Z]{1,2}\d{2}[A-Z]{2,3}\d{3,4}\b",
        r"\b[A-Z]{1,5}[0-9]{2,}[A-Z0-9]{2,}\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = match.group(1) if match.lastindex else match.group(0)
            value = re.sub(r"[^A-Za-z0-9./-]", "", value).strip()
            if re.search(r"[A-Za-z]", value) and re.search(r"[0-9]", value):
                return value.upper()
    return ""


def _extract_marks(text: str) -> str:
    patterns = [
        r"\b(?:marks\s*obtained|total\s*marks|marks)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?\s*/\s*[0-9]+(?:\.[0-9]+)?)",
        r"\b(?:CGPA|GPA)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*/\s*[0-9]+(?:\.[0-9]+)?)?)",
        r"\b([0-9]{2,3}\s*/\s*[0-9]{2,3})\b",
        r"\b(?:percentage|percentage\s*obtained)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?%)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = match.group(1)
            return re.sub(r"\s*/\s*", "/", value).strip()
    return ""


def _extract_student_name(text: str) -> str:
    for line in text.splitlines():
        match = re.search(
            r"\b(?:student\s*name|candidate\s*name|name\s*of\s*student|name\s*of\s*the\s*student)\s*[:\-]?\s*(.+)",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            value = match.group(1).strip()
            value = re.sub(
                r"\b\d?[A-Z]{1,2}\d{2}[A-Z]{2,3}\d{3,4}\b.*$",
                "",
                value,
                flags=re.IGNORECASE,
            ).strip()
            value = re.sub(r"\bUSN\b.*$", "", value, flags=re.IGNORECASE).strip(" \t:-")
            value = re.sub(r"\s{2,}.*$", "", value).strip()
            if value:
                return value
    for line in text.splitlines():
        match = re.search(r"\b(?:student|shictent|stident)\b\s+(?:name\s*)?(.+)", line, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            value = re.sub(r"\b\d{1,2}[A-Z]{1,2}\d{2}[A-Z]{2,3}\d{3,4}\b.*$", "", value, flags=re.IGNORECASE)
            value = re.sub(r"\b(?:mr|mrs|ms)\s*", "", value, flags=re.IGNORECASE).strip(" \t:-")
            words = value.split()
            if len(words) <= 6 and words:
                return " ".join(words)
    return ""


def _extract_issuer(text: str) -> str:
    for line in text.splitlines():
        match = re.search(
            r"\b(?:issuer|institution|college|university|issued\s*by)\s*[:\-]\s*(.+)",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            value = match.group(1).strip()
            if value:
                return value
    for line in text.splitlines():
        if re.search(r"\b(?:university|college|institute)\b", line, flags=re.IGNORECASE):
            value = line.strip(" \t:-")
            if value:
                return value
    return ""


def extract_marks_card_fields(raw_bytes: bytes, filename: str) -> dict[str, str]:
    """Extract draft issuance fields from an image or PDF page 1."""
    result = dict(_EMPTY)
    if not raw_bytes:
        return result

    try:
        doc_type = detect_doc_type(filename, raw_bytes)
        if doc_type == "image":
            img_bgr = decode_image_bytes(raw_bytes)
        elif doc_type == "pdf":
            img_bgr, _, _ = pdf_page1_to_bgr(raw_bytes, dpi=150)
        else:
            return result
    except Exception:
        return result

    try:
        import pytesseract
    except Exception:
        return result

    tesseract_cmd = shutil.which("tesseract")
    if not tesseract_cmd:
        candidate_paths = (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        )
        for candidate in candidate_paths:
            if candidate.is_file():
                tesseract_cmd = str(candidate)
                break
    if not tesseract_cmd:
        return result

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(threshold, config="--psm 6")
    except Exception:
        return result

    result["raw_text"] = text.strip()
    result["issuer"] = _extract_issuer(text)
    result["student_name"] = _extract_student_name(text)
    result["usn"] = _extract_usn(text)
    result["marks_obtained"] = _extract_marks(text)
    return result
