import base64
import hashlib
import io
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Any

import qrcode
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def load_or_create_keypair(
    private_key_path: Path, public_key_path: Path
) -> tuple[ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey]:
    if private_key_path.exists() and public_key_path.exists():
        private_key = serialization.load_pem_private_key(
            private_key_path.read_bytes(), password=None
        )
        public_key = serialization.load_pem_public_key(public_key_path.read_bytes())
        assert isinstance(private_key, ed25519.Ed25519PrivateKey)
        assert isinstance(public_key, ed25519.Ed25519PublicKey)
        return private_key, public_key

    private_key = ed25519.Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    private_key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    public_key_path.write_bytes(
        public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return private_key, public_key


def sign_payload(private_key: ed25519.Ed25519PrivateKey, payload: dict[str, Any]) -> str:
    sig_bytes = private_key.sign(canonical_bytes(payload))
    return b64url_encode(sig_bytes)


def verify_payload(
    public_key: ed25519.Ed25519PublicKey, payload: dict[str, Any], signature_b64: str
) -> bool:
    try:
        sig_bytes = b64url_decode(signature_b64)
        public_key.verify(sig_bytes, canonical_bytes(payload))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def make_qr_base64_png(data_str: str) -> str:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=6,
        border=2,
    )
    qr.add_data(data_str)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")



def decode_qr_from_image_bytes(image_bytes: bytes) -> str | None:
    """Try to read a QR code string from image bytes. Returns None if not found."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(img)
    if data:
        return data

    # Fallback: try grayscale if color detection didn't immediately decode
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    data_gray, _, _ = detector.detectAndDecode(gray)
    return data_gray or None