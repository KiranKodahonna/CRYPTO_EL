import base64
import json
from pathlib import Path

from app.crypto_utils import (
    decode_qr_from_image_bytes,
    load_or_create_keypair,
    make_qr_base64_png,
    sha256_bytes,
    sign_payload,
    verify_payload,
)

BASE_DIR = Path(__file__).resolve().parent
KEYS_DIR = BASE_DIR / "keys"
OUT_DIR = BASE_DIR / "data" / "qr_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

private_key, public_key = load_or_create_keypair(
    KEYS_DIR / "issuer_private.pem",
    KEYS_DIR / "issuer_public.pem",
)

# 1. Create sample document bytes and sign its SHA-256 hash
original_doc = b"Student Name: Kiran | Course: M.Tech | Status: Verified"
payload = {
    "doc_id": "CERT-2026-101",
    "issuer": "Demo Issuer",
    "file_sha256": sha256_bytes(original_doc),
}
signature = sign_payload(private_key, payload)
signed_bundle = {"payload": payload, "signature": signature}

# 2. Generate QR PNG and save it to disk
qr_b64 = make_qr_base64_png(json.dumps(signed_bundle, separators=(",", ":")))
qr_path = OUT_DIR / "sample_qr.png"
qr_path.write_bytes(base64.b64decode(qr_b64))
print("Saved QR image to:", qr_path)

# 3. Read QR back from the saved image using OpenCV
decoded_text = decode_qr_from_image_bytes(qr_path.read_bytes())
print("Decoded QR text:", decoded_text)

if not decoded_text:
    raise RuntimeError("QR code could not be decoded.")

parsed_bundle = json.loads(decoded_text)
sig_ok = verify_payload(public_key, parsed_bundle["payload"], parsed_bundle["signature"])
hash_ok_original = parsed_bundle["payload"]["file_sha256"] == sha256_bytes(original_doc)

tampered_doc = b"Student Name: Kiran | Course: M.Tech | Status: Edited"
hash_ok_tampered = parsed_bundle["payload"]["file_sha256"] == sha256_bytes(tampered_doc)

print("Signature valid?:", sig_ok)
print("Matches original doc?:", hash_ok_original)
print("Matches tampered doc?:", hash_ok_tampered)