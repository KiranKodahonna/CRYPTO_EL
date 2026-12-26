"""Compression-resilient mid-frequency DCT covert watermark with QR position binding."""

from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np

WATERMARK_BITS = 64
WATERMARK_DOMAIN = b"CRYPTO_EL_DCT_WM_V2"
DEFAULT_STRENGTH = 18.0
DEFAULT_MAX_COPIES = 25  # odd number for clean majority voting
DEFAULT_BER_THRESHOLD = 0.15  # allow up to 15% bit error under heavy compression


def quantize_qr_box(
    qr_box_norm: tuple[float, float, float, float],
    steps: int = 50,
) -> tuple[int, int, int, int]:
    """Quantize normalized QR bbox so minor rounding/rescaling keeps same commitment."""
    return tuple(int(round(v * steps)) for v in qr_box_norm)  # type: ignore[return-value]


def compute_covert_commitment_bits(
    doc_id: str,
    key_id: str,
    qr_box_norm: tuple[float, float, float, float],
) -> np.ndarray:
    """Derive a 64-bit commitment binding doc_id, issuer key_id, and QR position."""
    qx, qy, qw, qh = quantize_qr_box(qr_box_norm)
    material = f"{doc_id}|{key_id}|{qx},{qy},{qw},{qh}".encode("utf-8")
    digest = hashlib.blake2b(WATERMARK_DOMAIN + b"|" + material, digest_size=8).digest()
    return np.unpackbits(np.frombuffer(digest, dtype=np.uint8))


def _eligible_blocks(
    h_blocks: int,
    w_blocks: int,
    qr_box_norm: tuple[float, float, float, float] | None,
) -> list[tuple[int, int]]:
    """Return (by, bx) 8x8 block indices excluding the QR region."""
    blocks: list[tuple[int, int]] = []
    img_h = h_blocks * 8
    img_w = w_blocks * 8

    if qr_box_norm is not None:
        nx, ny, nw, nh = qr_box_norm
        # Add a tiny safety margin around the QR slot
        qx1 = max(0, int((nx - 0.01) * img_w))
        qy1 = max(0, int((ny - 0.01) * img_h))
        qx2 = min(img_w, int((nx + nw + 0.01) * img_w))
        qy2 = min(img_h, int((ny + nh + 0.01) * img_h))
    else:
        qx1 = qy1 = qx2 = qy2 = -1

    for by in range(h_blocks):
        py1, py2 = by * 8, (by + 1) * 8
        for bx in range(w_blocks):
            px1, px2 = bx * 8, (bx + 1) * 8
            overlaps_qr = (
                qr_box_norm is not None
                and px2 > qx1
                and px1 < qx2
                and py2 > qy1
                and py1 < qy2
            )
            if not overlaps_qr:
                blocks.append((by, bx))
    return blocks


def _select_block_assignments(
    eligible: list[tuple[int, int]],
    n_bits: int = WATERMARK_BITS,
    max_copies: int = DEFAULT_MAX_COPIES,
) -> tuple[list[tuple[int, int]], int]:
    """Deterministically permute eligible blocks and pick an odd redundancy factor."""
    rng = np.random.default_rng(seed=20261225)
    perm = rng.permutation(len(eligible))
    max_possible = len(eligible) // n_bits
    if max_possible < 1:
        raise ValueError(
            f"Image too small for covert watermark: {len(eligible)} blocks available, need >= {n_bits}."
        )
    copies = min(max_copies, max_possible)
    if copies > 1 and copies % 2 == 0:
        copies -= 1
    chosen = [eligible[int(i)] for i in perm[: n_bits * copies]]
    return chosen, copies


def embed_covert_watermark(
    img_bgr: np.ndarray,
    commitment_bits: np.ndarray,
    qr_box_norm: tuple[float, float, float, float],
    strength: float = DEFAULT_STRENGTH,
    max_copies: int = DEFAULT_MAX_COPIES,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed a 64-bit commitment into mid-frequency DCT coefficient pairs of the Y channel."""
    if len(commitment_bits) != WATERMARK_BITS:
        raise ValueError(f"Expected {WATERMARK_BITS} commitment bits.")

    h, w = img_bgr.shape[:2]
    h_blocks, w_blocks = h // 8, w // 8
    eligible = _eligible_blocks(h_blocks, w_blocks, qr_box_norm)
    chosen, copies = _select_block_assignments(eligible, WATERMARK_BITS, max_copies)

    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_chan = ycrcb[:, :, 0].astype(np.float32)

    # Embed into mid-frequency pair (3,2) vs (2,3): survives JPEG quantization well
    for idx, (by, bx) in enumerate(chosen):
        bit = int(commitment_bits[idx % WATERMARK_BITS])
        r0, c0 = by * 8, bx * 8
        block = y_chan[r0 : r0 + 8, c0 : c0 + 8]
        dct_blk = cv2.dct(block)

        c1 = float(dct_blk[3, 2])
        c2 = float(dct_blk[2, 3])
        avg = 0.5 * (c1 + c2)
        diff = c1 - c2
        if bit == 1 and diff < strength:
            dct_blk[3, 2] = avg + 0.5 * strength
            dct_blk[2, 3] = avg - 0.5 * strength
        elif bit == 0 and diff > -strength:
            dct_blk[3, 2] = avg - 0.5 * strength
            dct_blk[2, 3] = avg + 0.5 * strength

        y_chan[r0 : r0 + 8, c0 : c0 + 8] = cv2.idct(dct_blk)

    ycrcb[:, :, 0] = np.clip(np.round(y_chan), 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return out_bgr, {
        "bits": WATERMARK_BITS,
        "copies": copies,
        "blocks_used": len(chosen),
        "strength": strength,
        "psnr_db": round(compute_psnr(img_bgr, out_bgr), 2),
    }


def extract_covert_watermark(
    img_bgr: np.ndarray,
    expected_size: tuple[int, int] | None,
    qr_box_norm: tuple[float, float, float, float],
    max_copies: int = DEFAULT_MAX_COPIES,
) -> np.ndarray:
    """Extract the 64-bit commitment via majority vote over mid-frequency DCT pairs."""
    work = img_bgr
    if expected_size is not None:
        exp_w, exp_h = expected_size
        h, w = img_bgr.shape[:2]
        if (w, h) != (exp_w, exp_h):
            work = cv2.resize(img_bgr, (exp_w, exp_h), interpolation=cv2.INTER_AREA)

    h, w = work.shape[:2]
    h_blocks, w_blocks = h // 8, w // 8
    eligible = _eligible_blocks(h_blocks, w_blocks, qr_box_norm)
    chosen, _ = _select_block_assignments(eligible, WATERMARK_BITS, max_copies)

    ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
    y_chan = ycrcb[:, :, 0].astype(np.float32)

    votes = np.zeros(WATERMARK_BITS, dtype=np.int32)
    for idx, (by, bx) in enumerate(chosen):
        r0, c0 = by * 8, bx * 8
        block = y_chan[r0 : r0 + 8, c0 : c0 + 8]
        dct_blk = cv2.dct(block)
        diff = float(dct_blk[3, 2]) - float(dct_blk[2, 3])
        votes[idx % WATERMARK_BITS] += 1 if diff >= 0.0 else -1

    return (votes >= 0).astype(np.uint8)


def bit_error_rate(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
    if len(bits_a) != len(bits_b) or len(bits_a) == 0:
        return 1.0
    return float(np.mean(bits_a != bits_b))


def compute_psnr(original_bgr: np.ndarray, watermarked_bgr: np.ndarray) -> float:
    mse = float(np.mean((original_bgr.astype(np.float64) - watermarked_bgr.astype(np.float64)) ** 2))
    if mse == 0.0:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))
