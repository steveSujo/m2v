from pathlib import Path
from unittest.mock import patch

import numpy as np

from m2v_distill.cli import main


class _FakeNormalizer:
    def __str__(self) -> str:
        return "BertNormalizer(lowercase=True)"


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab
        self.normalizer = _FakeNormalizer()

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def token_to_id(self, token: str) -> int | None:
        return self._vocab.get(token)


def test_cli_verify_suite(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    f32_weights = rng.normal(size=(8, 384)).astype(np.float32)
    vocab = {
        "[UNK]": 0,
        "rust": 1,
        "orion": 2,
        "vector": 3,
        "embed": 4,
        "##ding": 5,
        "fast": 6,
        "mmap": 7,
    }
    tok = _FakeTokenizer(vocab)
    out_file = tmp_path / "model.m2v"

    with patch("m2v_distill.cli.load_f32_model", return_value=(f32_weights, tok)):
        rc = main(
            [
                "--model",
                "fake/model",
                "--dims",
                "384",
                "--output",
                str(out_file),
                "--verify",
            ]
        )
    assert rc == 0
    assert out_file.exists()
