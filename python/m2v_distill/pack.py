"""Aligned `.m2v` v1 binary serializer with IEEE CRC32 and atomic write."""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path

import numpy as np

from m2v_distill.distill import FLAG_HAS_COL_SCALES

HEADER_FORMAT = "<8sHHIIIIIQQQQ"
MAGIC = b"M2V_DATA"
VERSION_V1 = 1


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def pack_m2v(
    *,
    output_path: Path,
    dims: int,
    vocab_size: int,
    table_cap: int,
    unk_id: int,
    flags: int,
    table_bytes: bytes | bytearray,
    strings_blob: bytes | bytearray,
    row_scales: np.ndarray,
    q_weights: np.ndarray,
    col_scales: np.ndarray | None = None,
) -> Path:
    """Serialize `.m2v` v1 sections with 32-byte weight alignment and atomic replace."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vocab_offset = 64
    strings_offset = vocab_offset + len(table_bytes)
    scales_offset = _align_up(strings_offset + len(strings_blob), 4)

    row_scales_le = np.asarray(row_scales, dtype="<f4").tobytes()
    col_scales_le = b""
    effective_flags = flags & ~FLAG_HAS_COL_SCALES
    if col_scales is not None:
        effective_flags |= FLAG_HAS_COL_SCALES
        col_scales_le = np.asarray(col_scales, dtype="<f4").tobytes()

    scales_bytes = row_scales_le + col_scales_le
    weights_offset = _align_up(scales_offset + len(scales_bytes), 32)
    weights_bytes = np.ascontiguousarray(q_weights, dtype=np.int8).tobytes()

    payload = bytearray()
    payload.extend(table_bytes)
    payload.extend(strings_blob)
    payload.extend(b"\x00" * (scales_offset - (strings_offset + len(strings_blob))))
    payload.extend(scales_bytes)
    payload.extend(b"\x00" * (weights_offset - (scales_offset + len(scales_bytes))))
    payload.extend(weights_bytes)

    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        VERSION_V1,
        effective_flags,
        dims,
        vocab_size,
        table_cap,
        unk_id,
        checksum,
        vocab_offset,
        strings_offset,
        scales_offset,
        weights_offset,
    )

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, output_path)
    return output_path
