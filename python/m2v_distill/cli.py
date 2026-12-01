"""CLI entrypoint and post-pack `--verify` parity checks for `m2v_distill`."""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from m2v_distill.distill import FLAG_SPLIT_CAMEL, extract_vocab_and_flags, load_f32_model
from m2v_distill.pack import HEADER_FORMAT, MAGIC, VERSION_V1, pack_m2v
from m2v_distill.quantize import build_vocab_table, fnv1a_64, quantize_rows_i8


def verify_m2v_file(path: Path, f32_weights: np.ndarray) -> None:
    """Verify header, 32B weights alignment, CRC32, vocab FNV-1a round-trip, and cosine parity."""
    raw = Path(path).read_bytes()
    if len(raw) < 64:
        raise AssertionError(f"file too small: {len(raw)} bytes")

    (
        magic,
        version,
        _flags,
        dims,
        vocab_size,
        table_cap,
        _unk_id,
        checksum,
        vocab_off,
        strings_off,
        scales_off,
        weights_off,
    ) = struct.unpack_from(HEADER_FORMAT, raw, 0)

    if magic != MAGIC or version != VERSION_V1:
        raise AssertionError(f"invalid header magic/version: {magic!r} v{version}")
    if dims != f32_weights.shape[1] or vocab_size != f32_weights.shape[0]:
        raise AssertionError("header shape does not match reference weights")
    if weights_off % 32 != 0:
        raise AssertionError(f"weights_offset {weights_off} is not 32-byte aligned")

    actual_crc = zlib.crc32(raw[64:]) & 0xFFFFFFFF
    if actual_crc != checksum:
        raise AssertionError(f"CRC32 mismatch: expected {checksum:#x}, got {actual_crc:#x}")

    strings_blob = raw[strings_off:scales_off]
    mask = table_cap - 1
    seen_tokens = 0
    for idx in range(table_cap):
        h, str_off, str_len, tok_id = struct.unpack_from("<QIHH", raw, vocab_off + idx * 16)
        if h == 0:
            continue
        tok_bytes = strings_blob[str_off : str_off + str_len]
        expected_h = fnv1a_64(tok_bytes)
        if expected_h != h:
            raise AssertionError(f"hash mismatch for token {tok_id}")
        probe = h & mask
        while True:
            ph, poff, plen, pid = struct.unpack_from("<QIHH", raw, vocab_off + probe * 16)
            if ph == 0:
                raise AssertionError(f"round-trip probe missed token {tok_id}")
            if ph == h and plen == str_len and strings_blob[poff : poff + plen] == tok_bytes:
                if pid != tok_id:
                    raise AssertionError(f"probe returned {pid}, expected {tok_id}")
                break
            probe = (probe + 1) & mask
        seen_tokens += 1

    if seen_tokens != vocab_size:
        raise AssertionError(f"expected {vocab_size} tokens in table, found {seen_tokens}")

    scales = np.frombuffer(raw, dtype="<f4", count=vocab_size, offset=scales_off)
    q_weights = np.frombuffer(raw, dtype=np.int8, count=vocab_size * dims, offset=weights_off)
    q_weights = q_weights.reshape((vocab_size, dims))

    dequant = q_weights.astype(np.float32) * scales[:, None]
    for r in range(vocab_size):
        ref = f32_weights[r].astype(np.float32)
        ref_norm = float(np.linalg.norm(ref))
        dq = dequant[r]
        dq_norm = float(np.linalg.norm(dq))
        if ref_norm > 1e-12 and dq_norm > 1e-12:
            cos = float(np.dot(ref, dq) / (ref_norm * dq_norm))
            if cos < 0.995:
                raise AssertionError(f"row {r} cosine {cos:.6f} < 0.995")
            unit_dq = dq / dq_norm
            if abs(float(np.linalg.norm(unit_dq)) - 1.0) >= 1e-5:
                raise AssertionError(f"row {r} L2 norm error >= 1e-5")


def build_parser() -> argparse.ArgumentParser:
    """Build the `m2v_distill` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="m2v_distill",
        description="Distill a Sentence Transformer or slice a Model2Vec model into .m2v v1.",
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    parser.add_argument(
        "--pretrained-m2v",
        action="store_true",
        help="Load an existing Model2Vec model and slice/quantize it",
    )
    parser.add_argument("--dims", type=int, default=256, help="Target output dimensions")
    parser.add_argument("--vocab", type=Path, default=None, help="Optional domain vocab file")
    parser.add_argument(
        "--apply-zipf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply Zipf frequency weighting during distillation",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (cpu, cuda, mps)")
    parser.add_argument("--output", type=Path, required=True, help="Destination .m2v file path")
    parser.add_argument(
        "--split-camel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split ASCII camelCase/PascalCase identifiers at runtime",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-pack hash round-trip and cosine parity checks",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the `m2v_distill` CLI."""
    args = build_parser().parse_args(argv)
    vocab_list: list[str] | None = None
    if args.vocab is not None:
        vocab_list = [
            line.strip()
            for line in Path(args.vocab).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    f32_weights, tokenizer = load_f32_model(
        args.model,
        args.dims,
        pretrained_m2v=args.pretrained_m2v,
        apply_zipf=args.apply_zipf,
        vocab=vocab_list,
        device=args.device,
    )
    entries, strings_blob, flags, unk_id = extract_vocab_and_flags(tokenizer)
    if args.split_camel:
        flags |= FLAG_SPLIT_CAMEL
    q_weights, row_scales = quantize_rows_i8(f32_weights)
    table_bytes, table_cap = build_vocab_table(entries, strings_blob)

    out_path = pack_m2v(
        output_path=args.output,
        dims=args.dims,
        vocab_size=f32_weights.shape[0],
        table_cap=table_cap,
        unk_id=unk_id,
        flags=flags,
        table_bytes=table_bytes,
        strings_blob=strings_blob,
        row_scales=row_scales,
        q_weights=q_weights,
    )

    if args.verify:
        verify_m2v_file(out_path, f32_weights)

    return 0
