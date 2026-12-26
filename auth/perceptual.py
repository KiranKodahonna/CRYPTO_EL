"""Dual-hash integrity: BLAKE2b hard hashes + 4x4 DCT perceptual Merkle grid."""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Any

import cv2
import numpy as np

CANONICAL_SIZE = 1024
DEFAULT_GRID_SIZE = 4
DEFAULT_HAMMING_THRESHOLD = 5  # out of 64 bits per block (dHash: JPEG <= ~3, edits >= 6)


def mask_normalized_box(
    gray: np.ndarray,
    box_norm: tuple[float, float, float, float] | None,
    fill_value: int = 255,
) -> np.ndarray:
    """Mask out a normalized (x, y, w, h) region (e.g. the overt QR slot)."""
    if box_norm is None:
        return gray
    out = gray.copy()
    h, w = out.shape[:2]
    nx, ny, nw, nh = box_norm
    x1 = max(0, int(np.floor(nx * w)))
    y1 = max(0, int(np.floor(ny * h)))
    x2 = min(w, int(np.ceil((nx + nw) * w)))
    y2 = min(h, int(np.ceil((ny + nh) * h)))
    if x2 > x1 and y2 > y1:
        out[y1:y2, x1:x2] = fill_value
    return out


def _phash_64_bits(patch_gray: np.ndarray) -> bytes:
    """Compute a 64-bit horizontal gradient dHash (8 bytes) for a grayscale patch.

    Using dHash avoids the zero-AC border flipping bug of naive DCT pHash on
    straight vertical/horizontal certificate margins while remaining highly
    resilient to JPEG compression/resizing and sensitive to text edits.
    """
    if float(np.std(patch_gray)) < 3.0:
        return b"\x00" * 8
    small = cv2.resize(patch_gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    diff = small[:, 1:] > small[:, :-1]
    return np.packbits(diff.flatten().astype(np.uint8)).tobytes()


def compute_masked_canonical_gray(
    img_bgr: np.ndarray,
    qr_box_norm: tuple[float, float, float, float] | None = None,
    canonical_size: int = CANONICAL_SIZE,
) -> np.ndarray:
    """Convert to canonical grayscale and mask out the reserved QR region."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    gray = cv2.resize(gray, (canonical_size, canonical_size), interpolation=cv2.INTER_AREA)
    return mask_normalized_box(gray, qr_box_norm, fill_value=255)


def compute_block_phashes(
    img_bgr: np.ndarray,
    grid_size: int = DEFAULT_GRID_SIZE,
    qr_box_norm: tuple[float, float, float, float] | None = None,
) -> list[bytes]:
    """Divide the normalized image into grid_size x grid_size blocks and pHash each."""
    canon = compute_masked_canonical_gray(img_bgr, qr_box_norm=qr_box_norm)
    cell = CANONICAL_SIZE // grid_size
    hashes: list[bytes] = []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = canon[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            hashes.append(_phash_64_bits(patch))
    return hashes


def pack_block_hashes_b64(block_hashes: list[bytes]) -> str:
    raw = b"".join(block_hashes)
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def unpack_block_hashes_b64(text: str) -> list[bytes]:
    padding = "=" * (-len(text) % 4)
    raw = base64.urlsafe_b64decode(text + padding)
    if len(raw) % 8 != 0:
        raise ValueError("Invalid packed block hash byte length.")
    return [raw[i : i + 8] for i in range(0, len(raw), 8)]


def merkle_root_hex(leaves: list[bytes], digest_size: int = 16) -> str:
    """Compute a BLAKE2b Merkle tree root over an ordered list of leaf byte strings."""
    if not leaves:
        return hashlib.blake2b(b"", digest_size=digest_size).hexdigest()

    level = [hashlib.blake2b(b"leaf:" + leaf, digest_size=32).digest() for leaf in leaves]
    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            node = hashlib.blake2b(b"node:" + left + right, digest_size=32).digest()
            next_level.append(node)
        level = next_level

    return hashlib.blake2b(level[0], digest_size=digest_size).hexdigest()


def hamming_distance(a: bytes, b: bytes) -> int:
    if len(a) != len(b):
        raise ValueError("Hash lengths must match for Hamming distance.")
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def compare_block_grids(
    ref_hashes: list[bytes],
    cur_hashes: list[bytes],
    grid_size: int = DEFAULT_GRID_SIZE,
    threshold: int = DEFAULT_HAMMING_THRESHOLD,
) -> dict[str, Any]:
    """Compare reference and candidate perceptual hash grids and localize edits."""
    if len(ref_hashes) != len(cur_hashes):
        raise ValueError("Grid hash count mismatch.")

    distances: list[int] = []
    tampered_blocks: list[dict[str, Any]] = []
    for idx, (r_h, c_h) in enumerate(zip(ref_hashes, cur_hashes)):
        dist = hamming_distance(r_h, c_h)
        distances.append(dist)
        if dist > threshold:
            row, col = divmod(idx, grid_size)
            tampered_blocks.append(
                {"index": idx, "row": row, "col": col, "distance": dist}
            )

    return {
        "grid_size": grid_size,
        "threshold": threshold,
        "distances": distances,
        "max_distance": max(distances) if distances else 0,
        "mean_distance": round(sum(distances) / len(distances), 3) if distances else 0.0,
        "tampered_blocks": tampered_blocks,
        "all_within_threshold": len(tampered_blocks) == 0,
    }


def normalize_text(text: str) -> str:
    """Canonicalize text by collapsing whitespace for stable content hashing."""
    return re.sub(r"\s+", " ", text or "").strip()


def compute_text_chunks_merkle(chunks: list[str], digest_size: int = 16) -> tuple[str, list[bytes]]:
    """Compute a Merkle root and 8-byte digests over normalized text paragraphs/blocks."""
    cleaned = [normalize_text(c) for c in chunks if normalize_text(c)]
    if not cleaned:
        cleaned = [""]
    chunk_hashes = [
        hashlib.blake2b(c.encode("utf-8"), digest_size=8).digest() for c in cleaned
    ]
    return merkle_root_hex(chunk_hashes, digest_size=digest_size), chunk_hashes
