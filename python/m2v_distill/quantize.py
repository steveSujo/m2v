"""Per-row int8 quantization and FNV-1a open-addressing hash table builder."""

from __future__ import annotations

import struct

import numpy as np

_FNV_OFFSET_BASIS = 0xCBF29CE484222325
_FNV_PRIME = 0x0100000001B3
_U64_MASK = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(data: bytes) -> int:
    """Compute 64-bit FNV-1a hash, mapping 0 to 1 so 0 stays reserved for empty slots."""
    h = _FNV_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * _FNV_PRIME) & _U64_MASK
    return 1 if h == 0 else h


def quantize_rows_i8(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 rows symmetrically to int8 in [-127, 127] with float32 scales."""
    w = np.asarray(weights, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    scaled = np.rint(w / scales[:, None])
    q = np.clip(scaled, -127, 127).astype(np.int8)
    return q, scales


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def build_vocab_table(
    entries: list[tuple[int, int, int]],
    strings_blob: bytes | bytearray,
) -> tuple[bytearray, int]:
    """Pack 16-byte <QIHH VocabSlot entries into a power-of-2 table at <= 50% load."""
    table_cap = max(4, _next_power_of_two(max(1, len(entries) * 2)))
    mask = table_cap - 1
    table_bytes = bytearray(table_cap * 16)
    occupied = [False] * table_cap

    for token_id, str_offset, str_len in entries:
        tok_bytes = bytes(strings_blob[str_offset : str_offset + str_len])
        h = fnv1a_64(tok_bytes)
        idx = h & mask
        while occupied[idx]:
            idx = (idx + 1) & mask
        occupied[idx] = True
        struct.pack_into("<QIHH", table_bytes, idx * 16, h, str_offset, str_len, token_id)

    return table_bytes, table_cap
