# CRYPTO_EL — Document Authentication & Tampering Detection

Dual-layer certificate verification system combining:
1. **Layer 1 (Cryptographic Integrity):** Ed25519 digital signatures, SHA-256 hashing, and QR code verification.
2. **Layer 2 (AI Visual Forensics):** Lightweight YOLOv8n object detection (~3.13M parameters) for tampering localization.

## Setup
```bash
pip install -r requirements.txt