import numpy as np
import pytest

from m2v_distill.distill import (
    FLAG_LOWERCASE,
    FLAG_WORDPIECE,
    NO_UNK_ID,
    extract_vocab_and_flags,
    validate_weight_matrix,
)


class _FakeNormalizer:
    def __str__(self) -> str:
        return "BertNormalizer(lowercase=True)"


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int], *, lowercase: bool = True) -> None:
        self._vocab = vocab
        self.normalizer = _FakeNormalizer() if lowercase else None

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def token_to_id(self, token: str) -> int | None:
        return self._vocab.get(token)


def test_extract_vocab_and_flags() -> None:
    tok = _FakeTokenizer({"[UNK]": 0, "play": 1, "##ing": 2}, lowercase=True)
    entries, strings_blob, flags, unk_id = extract_vocab_and_flags(tok)

    assert flags == (FLAG_LOWERCASE | FLAG_WORDPIECE)
    assert unk_id == 0
    assert len(entries) == 3
    assert bytes(strings_blob) == b"[UNK]play##ing"
    assert entries == [(0, 0, 5), (1, 5, 4), (2, 9, 5)]

    tok_no_unk = _FakeTokenizer({"hello": 0, "world": 1}, lowercase=False)
    _, _, flags2, unk_id2 = extract_vocab_and_flags(tok_no_unk)
    assert flags2 == 0
    assert unk_id2 == NO_UNK_ID

    w = np.ones((3, 4), dtype=np.float32)
    validated = validate_weight_matrix(w, dims=4)
    assert validated.dtype == np.float32

    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        bad = w.copy()
        bad[0, 0] = np.nan
        validate_weight_matrix(bad, dims=4)

    with pytest.raises(ValueError, match="65535"):
        too_big = np.zeros((65536, 4), dtype=np.float32)
        validate_weight_matrix(too_big, dims=4)
