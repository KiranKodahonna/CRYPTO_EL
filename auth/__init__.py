"""Standalone Document Authentication package (CRYPTO_EL).

Supports Images (PNG/JPG/WEBP/BMP), PDFs, and Word documents (.docx).

Core layers:
  1. Ed25519-signed compact overt QR bundle (non-repudiation + offline proof)
  2. Dual-hash integrity: BLAKE2b hard hash + 4x4 dHash perceptual Merkle grid
  3. Compression-resilient mid-frequency DCT covert watermark bound to QR bbox
  4. Optional append-only hash-chained SQLite lifecycle ledger (revocation/audit)

Public entry points for downstream integration (e.g., YOLOv8n tampering layer):
  - issue_document(...)
  - verify_document(...)
  - revoke_document(...)
"""

from auth.keys import KeyPair, key_id_from_public_key, load_or_create_keypair
from auth.ledger import HashChainedLedger
from auth.service import (
    auth_result_to_dict,
    issue_document,
    revoke_document,
    verify_document,
)

__all__ = [
    "KeyPair",
    "HashChainedLedger",
    "issue_document",
    "verify_document",
    "revoke_document",
    "auth_result_to_dict",
    "load_or_create_keypair",
    "key_id_from_public_key",
]
