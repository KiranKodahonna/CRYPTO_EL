# `auth` — Standalone Document Authentication Module

Everything for the authentication layer lives self-contained inside `auth/` (zero modifications to existing files in `backend/`, `tampering_ml/`, or `runs/`).

Supports **Images** (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`), **PDFs** (`.pdf`), and **Word documents** (`.docx`).

## Directory Contents
```text
auth/
├── __init__.py       # Public exports
├── keys.py           # Ed25519 key generation/loading, key_id, BLAKE2b helpers
├── perceptual.py     # 4×4 dHash perceptual Merkle grid + text chunk Merkle tree
├── watermark.py      # Mid-frequency 8×8 DCT covert watermark bound to QR bbox
├── qr_bundle.py      # Compact signed QR encoding/embedding & multi-pass decoder
├── doc_io.py         # Unified PNG/JPG, PDF (PyMuPDF), and DOCX (python-docx) I/O
├── ledger.py         # Optional append-only hash-chained SQLite lifecycle ledger
├── service.py        # issue_document(), verify_document(), revoke_document()
├── demo_cli.py       # CLI demo for issuing, verifying, revoking & self-demo
├── frontend.py       # Streamlit demonstration UI
└── tests/
    └── test_auth_attacks.py
```

## Layers Implemented
1. **Ed25519-Signed Overt QR Bundle (`qr_bundle.py`, `keys.py`)** — offline authenticity & non-repudiation.
2. **Dual-Hash Integrity (`perceptual.py`)**:
   - Images & PDF page 1: `4×4` horizontal gradient `dHash` grid (`64-bit` per block, threshold `5`) + BLAKE2b Merkle root (survives JPEG compression & resizing; pinpoints edited `(row, col)` blocks).
   - PDF pages `2..N`: normalized BLAKE2b text digest.
   - DOCX: canonical paragraph/table-row Merkle tree + exact text digest (pinpoints edited chunk indices).
3. **Covert DCT Watermark + QR Position Binding (`watermark.py`)** — hides a 64-bit commitment (`doc_id || key_id || qr_bbox_quantized`) in mid-frequency `8×8` DCT pairs with odd-count majority voting.
4. **Optional Hash-Chained Lifecycle Ledger (`ledger.py`)** — lightweight append-only SQLite log for `ISSUE`/`REVOKE` tracking and tamper-evident audits (no blockchain required).

## Running the Demonstration UI & CLI

```powershell
# Interactive Streamlit frontend
streamlit run auth/frontend.py

# CLI self-demo (generates real, compressed, tampered, QR-transplant & revoked samples)
python -m auth.demo_cli self-demo

# Issue / verify your own real or fake file
python -m auth.demo_cli issue path\to\real.pdf --doc-id CERT-2026-001
python -m auth.demo_cli verify path\to\real_auth.pdf
python -m auth.demo_cli verify path\to\fake.pdf --no-ledger

# Automated attack & robustness test suite
python -m pytest auth/tests/test_auth_attacks.py -v
```

## Quick Integration Example (for YOLOv8n / Backend)

```python
from pathlib import Path
from auth import (
    HashChainedLedger,
    auth_result_to_dict,
    issue_document,
    load_or_create_keypair,
    revoke_document,
    verify_document,
)

# 1. Keys & optional ledger
kp = load_or_create_keypair("keys/issuer_private.pem", "keys/issuer_public.pem")
ledger = HashChainedLedger("data/lifecycle_ledger.db")  # optional; pass ledger=None for pure offline

# 2. Issue a document (PNG/JPG, PDF, or DOCX)
raw = Path("certificate.pdf").read_bytes()
issued = issue_document(raw, "certificate.pdf", doc_id="CERT-2026-001", keypair=kp, ledger=ledger)
Path(issued.output_filename).write_bytes(issued.authenticated_bytes)

# 3. Verify offline (no DB needed if ledger=None)
result = verify_document(issued.authenticated_bytes, issued.output_filename, kp.public_key, ledger=ledger)
data = auth_result_to_dict(result)

if data["ai_handoff_recommended"]:
    # Call the YOLOv8n tampering detector here,
    # and optionally cross-check boxes with data["tampered_blocks"]
    pass
```

## Return Fields of `verify_document()`
- `verdict`: `VERIFIED_AUTHENTIC` | `AUTHENTIC_COMPRESSED_COPY` | `TAMPERED_LOCALIZED` | `TAMPERED_QR_SUBSTITUTION` | `TAMPERED_INVALID_SIGNATURE` | `UNAUTHENTICATED_NO_PROOF` | `UNAUTHENTICATED_MALFORMED_PROOF` | `INVALID_REVOKED` | `INVALID_EXPIRED`
- `crypto_status`: `SIGNATURE_VALID` | `INVALID_SIGNATURE` | `NO_QR_FOUND` | ...
- `content_status`: `EXACT_VISUAL_MATCH` | `COMPRESSED_MATCH` | `VISUAL_BLOCKS_TAMPERED` | `EXTRA_PAGES_TAMPERED` | `EXACT_TEXT_MATCH` | `TEXT_CHUNKS_TAMPERED`
- `watermark_status`: `VALID` | `QR_POSITION_MISMATCH` | `WATERMARK_MISMATCH` | `METADATA_QR_MISMATCH` | `QR_META_MATCH` | `QR_META_MISMATCH`
- `tampered_blocks`: list of `{"index", "row", "col", "distance"}` (grid localization for Images/PDFs)
- `tampered_text_indices`: list of modified paragraph/table indices (for DOCX)
- `ai_handoff_recommended`: `bool` (when `True`, run YOLOv8n)
- `elapsed_ms`: total verification time in milliseconds
