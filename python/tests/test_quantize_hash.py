import struct

import numpy as np

from m2v_distill.quantize import build_vocab_table, fnv1a_64, quantize_rows_i8


def test_quantize_and_fnv1a_table() -> None:
    assert fnv1a_64(b"") == 0xCBF29CE484222325
    assert fnv1a_64(b"hello") == 0xA430D84680AABD0B

    w = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.27, -0.635, 0.0, 0.254],
        ],
        dtype=np.float32,
    )
    q, scales = quantize_rows_i8(w)
    assert q.dtype == np.int8
    assert scales.dtype == np.float32
    assert scales[0] == 1.0
    assert np.all(q[0] == 0)
    assert np.isclose(scales[1], 0.01, atol=1e-6)
    assert q[1, 0] == 127
    assert q[1, 1] == -64 or q[1, 1] == -63
    assert int(q.min()) >= -127 and int(q.max()) <= 127

    blob = b"helloworld"
    entries = [(0, 0, 5), (1, 5, 5)]
    table_bytes, table_cap = build_vocab_table(entries, blob)
    assert table_cap == 4
    assert len(table_bytes) == table_cap * 16

    found = {}
    for idx in range(table_cap):
        h, str_off, str_len, tok_id = struct.unpack_from("<QIHH", table_bytes, idx * 16)
        if h != 0:
            found[tok_id] = (h, bytes(blob[str_off : str_off + str_len]))
    assert found == {0: (fnv1a_64(b"hello"), b"hello"), 1: (fnv1a_64(b"world"), b"world")}
