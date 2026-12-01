import struct
import zlib
from pathlib import Path

import numpy as np

from m2v_distill.distill import FLAG_LOWERCASE
from m2v_distill.pack import HEADER_FORMAT, pack_m2v
from m2v_distill.quantize import build_vocab_table, quantize_rows_i8


def test_pack_alignment_and_checksum(tmp_path: Path) -> None:
    assert struct.calcsize(HEADER_FORMAT) == 64

    blob = bytearray(b"alphabeta")
    entries = [(0, 0, 5), (1, 5, 4)]
    table_bytes, table_cap = build_vocab_table(entries, blob)
    weights_f32 = np.array([[0.5, -0.5, 0.25, 0.0], [0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    q_weights, row_scales = quantize_rows_i8(weights_f32)

    out_path = tmp_path / "test.m2v"
    pack_m2v(
        output_path=out_path,
        dims=4,
        vocab_size=2,
        table_cap=table_cap,
        unk_id=0xFFFFFFFF,
        flags=FLAG_LOWERCASE,
        table_bytes=table_bytes,
        strings_blob=blob,
        row_scales=row_scales,
        q_weights=q_weights,
    )

    assert out_path.exists()
    assert not (tmp_path / "test.m2v.tmp").exists()

    raw = out_path.read_bytes()
    (
        magic,
        version,
        flags,
        dims,
        vocab_size,
        cap,
        unk_id,
        checksum,
        vocab_off,
        strings_off,
        scales_off,
        weights_off,
    ) = struct.unpack_from(HEADER_FORMAT, raw, 0)

    assert magic == b"M2V_DATA"
    assert version == 1
    assert flags == FLAG_LOWERCASE
    assert dims == 4
    assert vocab_size == 2
    assert cap == 4
    assert unk_id == 0xFFFFFFFF
    assert vocab_off == 64
    assert strings_off == 64 + 4 * 16
    assert scales_off % 4 == 0
    assert weights_off % 32 == 0
    assert checksum == (zlib.crc32(raw[64:]) & 0xFFFFFFFF)
    assert len(raw) == weights_off + 2 * 4
