"""Compact Ed25519-signed QR bundle encoding, embedding, and robust decoding."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import qrcode
from cryptography.hazmat.primitives.asymmetric import ed25519

from auth.keys import sign_payload, verify_payload


def build_signed_bundle(
    private_key: ed25519.Ed25519PrivateKey,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Sign canonical payload with Ed25519 and return self-contained bundle."""
    signature = sign_payload(private_key, payload)
    return {"p": payload, "s": signature}


def verify_signed_bundle(
    public_key: ed25519.Ed25519PublicKey,
    bundle: dict[str, Any],
) -> tuple[bool, dict[str, Any] | None]:
    payload = bundle.get("p")
    sig = bundle.get("s")
    if not isinstance(payload, dict) or not isinstance(sig, str):
        return False, None
    ok = verify_payload(public_key, payload, sig)
    return ok, payload


def serialize_bundle(bundle: dict[str, Any]) -> str:
    return json.dumps(bundle, separators=(",", ":"), ensure_ascii=True)


def parse_bundle(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "p" in data and "s" in data:
            return data
        return None
    except (json.JSONDecodeError, TypeError):
        return None


def make_qr_bgr(data_str: str, target_size_px: int = 180) -> np.ndarray:
    """Render a crisp QR code with uniform integer module widths and ISO quiet zone."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=1,
        border=2,
    )
    qr.add_data(data_str)
    qr.make(fit=True)
    modules = qr.modules_count + 4  # includes 2-module quiet zone on each side
    if target_size_px > 0:
        box_size = max(2, target_size_px // modules)
    else:
        box_size = 6
    qr.box_size = box_size
    pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    arr = np.array(pil_img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if target_size_px > 0 and bgr.shape[0] < target_size_px:
        # Center inside a crisp white square so every QR module stays an exact integer width
        canvas = np.full((target_size_px, target_size_px, 3), 255, dtype=np.uint8)
        dy = (target_size_px - bgr.shape[0]) // 2
        dx = (target_size_px - bgr.shape[1]) // 2
        canvas[dy : dy + bgr.shape[0], dx : dx + bgr.shape[1]] = bgr
        return canvas
    if target_size_px > 0 and bgr.shape[0] > target_size_px:
        bgr = cv2.resize(bgr, (target_size_px, target_size_px), interpolation=cv2.INTER_AREA)
    return bgr


def default_qr_box_norm(
    img_w: int,
    img_h: int,
    margin_frac: float = 0.02,
    size_frac: float = 0.23,
) -> tuple[float, float, float, float]:
    """Compute a consistent bottom-right square QR slot in normalized (x, y, w, h) coords."""
    qr_px = max(220, int(round(min(img_w, img_h) * size_frac)))
    # Ensure QR doesn't exceed image bounds on small images
    qr_px = min(qr_px, int(min(img_w, img_h) * 0.45))
    margin_x = max(8, int(round(img_w * margin_frac)))
    margin_y = max(8, int(round(img_h * margin_frac)))
    x = max(0, img_w - qr_px - margin_x)
    y = max(0, img_h - qr_px - margin_y)
    return (x / img_w, y / img_h, qr_px / img_w, qr_px / img_h)


def embed_qr_into_image(
    img_bgr: np.ndarray,
    qr_text: str,
    qr_box_norm: tuple[float, float, float, float],
) -> np.ndarray:
    """Paste the generated QR code into the reserved normalized bounding box."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    nx, ny, nw, nh = qr_box_norm
    x = int(round(nx * w))
    y = int(round(ny * h))
    qw = max(64, int(round(nw * w)))
    qh = max(64, int(round(nh * h)))
    qr_px = min(qw, qh, w - x, h - y)
    qr_bgr = make_qr_bgr(qr_text, target_size_px=qr_px)
    out[y : y + qr_px, x : x + qr_px] = qr_bgr
    return out


def _points_to_bbox_norm(
    points: np.ndarray | None,
    offset_x: int,
    offset_y: int,
    full_w: int,
    full_h: int,
) -> tuple[float, float, float, float] | None:
    if points is None or points.size == 0:
        return None
    pts = points.reshape(-1, 2)
    xs = pts[:, 0] + offset_x
    ys = pts[:, 1] + offset_y
    x1 = max(0.0, float(xs.min()))
    y1 = max(0.0, float(ys.min()))
    x2 = min(float(full_w), float(xs.max()))
    y2 = min(float(full_h), float(ys.max()))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 / full_w, y1 / full_h, (x2 - x1) / full_w, (y2 - y1) / full_h)


def decode_qr_with_bbox(
    img_bgr: np.ndarray,
) -> tuple[str | None, tuple[float, float, float, float] | None]:
    """Robustly decode a QR code from an image, returning (text, normalized_bbox)."""
    full_h, full_w = img_bgr.shape[:2]
    detector = cv2.QRCodeDetector()

    # Search full image first, then bottom-right crop (where issued QR is placed)
    crops: list[tuple[int, int, np.ndarray]] = [(0, 0, img_bgr)]
    rx0, ry0 = int(full_w * 0.45), int(full_h * 0.45)
    crops.append((rx0, ry0, img_bgr[ry0:full_h, rx0:full_w]))

    for ox, oy, crop in crops:
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        candidates: list[tuple[np.ndarray, float, int]] = [
            (crop, 1.0, 0),
            (gray, 1.0, 0),
            (cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), 0.5, 0),
            (cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_NEAREST), 1.0 / 3.0, 0),
            (cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC), 0.25, 0),
        ]
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates.append((otsu, 1.0, 0))
        pad = 24
        padded = cv2.copyMakeBorder(otsu, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        candidates.append((padded, 1.0, pad))

        for cand, scale_back, border_pad in candidates:
            try:
                data, pts, _ = detector.detectAndDecode(cand)
            except cv2.error:
                continue
            if data:
                if pts is not None:
                    scaled_pts = (pts * scale_back) - border_pad
                else:
                    scaled_pts = None
                bbox = _points_to_bbox_norm(scaled_pts, ox, oy, full_w, full_h)
                return data, bbox

    return None, None
