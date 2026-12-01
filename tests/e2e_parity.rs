use std::fs::File;
use std::io::Read;
use std::process::Command;

use m2v::{Embedder, OpenOptions};

fn find_python() -> String {
    if let Ok(py) = std::env::var("M2V_PYTHON") {
        if !py.is_empty() {
            return py;
        }
    }
    for candidate in ["python3", "python"] {
        if Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return candidate.to_string();
        }
    }
    panic!("no working python3 or python executable found");
}

fn run_packer<const D: usize>(
    m2v_path: &std::path::Path,
    ref_path: &std::path::Path,
    split_camel: bool,
) {
    let py = find_python();
    let script = r###"
import sys
from pathlib import Path
import numpy as np

from m2v_distill.distill import FLAG_SPLIT_CAMEL, extract_vocab_and_flags
from m2v_distill.quantize import quantize_rows_i8, build_vocab_table
from m2v_distill.pack import pack_m2v

dims = int(sys.argv[3])
split_camel = sys.argv[4] == "1"

class FakeNorm:
    def __str__(self):
        return "BertNormalizer(lowercase=True)"

class FakeTok:
    def __init__(self, vocab):
        self._vocab = vocab
        self.normalizer = FakeNorm()
    def get_vocab(self):
        return dict(self._vocab)
    def token_to_id(self, t):
        return self._vocab.get(t)

if split_camel:
    vocab = {"[UNK]": 0, "search": 1, "with": 2, "filter": 3, "orion": 4}
else:
    vocab = {"[UNK]": 0, "rust": 1, "embed": 2, "##ding": 3, "orion": 4}

rng = np.random.default_rng(12345 + dims)
f32_w = rng.normal(size=(5, dims)).astype(np.float32)

tok = FakeTok(vocab)
entries, strings_blob, flags, unk_id = extract_vocab_and_flags(tok)
if split_camel:
    flags |= FLAG_SPLIT_CAMEL
q_w, row_scales = quantize_rows_i8(f32_w)
table_bytes, table_cap = build_vocab_table(entries, strings_blob)

pack_m2v(
    output_path=Path(sys.argv[1]),
    dims=dims,
    vocab_size=5,
    table_cap=table_cap,
    unk_id=unk_id,
    flags=flags,
    table_bytes=table_bytes,
    strings_blob=strings_blob,
    row_scales=row_scales,
    q_weights=q_w,
)

ref = f32_w[1] + f32_w[2] + f32_w[3] + f32_w[4]
ref = (ref / np.linalg.norm(ref)).astype("<f4")
Path(sys.argv[2]).write_bytes(ref.tobytes())
"###;

    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let python_dir = std::path::Path::new(manifest_dir).join("python");

    let output = Command::new(&py)
        .arg("-c")
        .arg(script)
        .arg(m2v_path)
        .arg(ref_path)
        .arg(D.to_string())
        .arg(if split_camel { "1" } else { "0" })
        .env("PYTHONPATH", &python_dir)
        .output()
        .expect("failed to execute python packer");

    assert!(
        output.status.success(),
        "python packer failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn python_packer_to_rust_embedder_parity() {
    let tmp = std::env::temp_dir();
    let m2v_path = tmp.join("m2v_e2e_parity_256.m2v");
    let ref_path = tmp.join("m2v_e2e_ref_256.bin");

    run_packer::<256>(&m2v_path, &ref_path, true);

    // Default const D = 256 without turbofish
    let emb: Embedder = Embedder::open(
        &m2v_path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )
    .expect("Rust Embedder::<256>::open should accept Python-packed .m2v");

    let mut rust_vec = [0.0f32; 256];
    let pooled = emb.embed_into("searchWithFilter orion", &mut rust_vec);
    assert_eq!(pooled, 4);

    let rust_norm: f32 = rust_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((rust_norm - 1.0).abs() < 1e-5, "norm was {rust_norm}");

    let mut ref_bytes = Vec::new();
    File::open(&ref_path)
        .unwrap()
        .read_to_end(&mut ref_bytes)
        .unwrap();
    let ref_vec: Vec<f32> = ref_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(ref_vec.len(), 256);

    let cosine: f32 = rust_vec.iter().zip(ref_vec.iter()).map(|(a, b)| a * b).sum();
    assert!(cosine >= 0.995, "256-dim cosine {cosine} < 0.995");

    let _ = std::fs::remove_file(&m2v_path);
    let _ = std::fs::remove_file(&ref_path);
}

#[test]
fn python_packer_to_rust_embedder_parity_384() {
    let tmp = std::env::temp_dir();
    let m2v_path = tmp.join("m2v_e2e_parity_384.m2v");
    let ref_path = tmp.join("m2v_e2e_ref_384.bin");

    run_packer::<384>(&m2v_path, &ref_path, false);

    let emb = Embedder::<384>::open(
        &m2v_path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )
    .expect("Rust Embedder::<384>::open should accept Python-packed .m2v");

    let mut rust_vec = [0.0f32; 384];
    let pooled = emb.embed_into("Rust embedding orion", &mut rust_vec);
    assert_eq!(pooled, 4);

    let rust_norm: f32 = rust_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((rust_norm - 1.0).abs() < 1e-5, "norm was {rust_norm}");

    let mut ref_bytes = Vec::new();
    File::open(&ref_path)
        .unwrap()
        .read_to_end(&mut ref_bytes)
        .unwrap();
    let ref_vec: Vec<f32> = ref_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(ref_vec.len(), 384);

    let cosine: f32 = rust_vec.iter().zip(ref_vec.iter()).map(|(a, b)| a * b).sum();
    assert!(cosine >= 0.995, "384-dim cosine {cosine} < 0.995");

    let _ = std::fs::remove_file(&m2v_path);
    let _ = std::fs::remove_file(&ref_path);
}
