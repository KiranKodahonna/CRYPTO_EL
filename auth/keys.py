"""Ed25519 key management and canonical signing utilities."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def blake2b_hex(data: bytes, digest_size: int = 32) -> str:
    return hashlib.blake2b(data, digest_size=digest_size).hexdigest()


def key_id_from_public_key(public_key: ed25519.Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


@dataclass(frozen=True)
class KeyPair:
    private_key: ed25519.Ed25519PrivateKey
    public_key: ed25519.Ed25519PublicKey
    key_id: str

    def public_key_b64(self) -> str:
        raw = self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return b64url_encode(raw)


def generate_keypair() -> KeyPair:
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return KeyPair(private_key=priv, public_key=pub, key_id=key_id_from_public_key(pub))


def load_or_create_keypair(
    private_key_path: str | Path,
    public_key_path: str | Path,
) -> KeyPair:
    priv_path = Path(private_key_path)
    pub_path = Path(public_key_path)

    if priv_path.exists() and pub_path.exists():
        priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
        pub = serialization.load_pem_public_key(pub_path.read_bytes())
        if not isinstance(priv, ed25519.Ed25519PrivateKey) or not isinstance(
            pub, ed25519.Ed25519PublicKey
        ):
            raise TypeError("Stored keys are not valid Ed25519 keys.")
        return KeyPair(private_key=priv, public_key=pub, key_id=key_id_from_public_key(pub))

    kp = generate_keypair()
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.parent.mkdir(parents=True, exist_ok=True)

    priv_path.write_bytes(
        kp.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    pub_path.write_bytes(
        kp.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return kp


def sign_payload(private_key: ed25519.Ed25519PrivateKey, payload: dict[str, Any]) -> str:
    return b64url_encode(private_key.sign(canonical_json_bytes(payload)))


def verify_payload(
    public_key: ed25519.Ed25519PublicKey,
    payload: dict[str, Any],
    signature_b64: str,
) -> bool:
    try:
        sig = b64url_decode(signature_b64)
        public_key.verify(sig, canonical_json_bytes(payload))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False
