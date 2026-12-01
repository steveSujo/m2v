use std::fs::File;
use std::io::Write;
use std::mem::size_of;

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_HAS_COL_SCALES, FLAG_LOWERCASE, MAGIC, VERSION_V1};
use m2v::{Embedder, OpenOptions};

fn build_embed_m2v<const D: usize>(
    tokens: &[&str],
    row_scales: &[f32],
    col_scales: Option<&[f32; D]>,
    weights: &[i8],
) -> Vec<u8> {
    let vocab_size = tokens.len();
    let table_cap = (vocab_size * 2).next_power_of_two().max(4);
    let mut strings_blob = Vec::new();
    let mut slots = vec![
        VocabSlot {
            hash: 0,
            str_offset: 0,
            str_len: 0,
            token_id: 0,
        };
        table_cap
    ];
    let mask = table_cap - 1;
    for (token_id, &tok) in tokens.iter().enumerate() {
        let bytes = tok.as_bytes();
        let str_offset = strings_blob.len() as u32;
        strings_blob.extend_from_slice(bytes);
        let h = fnv1a_64(bytes);
        let mut idx = (h as usize) & mask;
        while slots[idx].hash != 0 {
            idx = (idx + 1) & mask;
        }
        slots[idx] = VocabSlot {
            hash: h,
            str_offset,
            str_len: bytes.len() as u16,
            token_id: token_id as u16,
        };
    }

    let vocab_offset = 64u64;
    let strings_offset = vocab_offset + (table_cap * size_of::<VocabSlot>()) as u64;
    let scales_offset = (strings_offset + strings_blob.len() as u64 + 3) & !3;
    let scales_floats = vocab_size + if col_scales.is_some() { D } else { 0 };
    let weights_offset = (scales_offset + (scales_floats * 4) as u64 + 31) & !31;
    let total_len = weights_offset as usize + vocab_size * D;

    let mut buf = vec![0u8; total_len];
    for (i, slot) in slots.iter().enumerate() {
        let off = vocab_offset as usize + i * size_of::<VocabSlot>();
        buf[off..off + 8].copy_from_slice(&slot.hash.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&slot.str_offset.to_le_bytes());
        buf[off + 12..off + 14].copy_from_slice(&slot.str_len.to_le_bytes());
        buf[off + 14..off + 16].copy_from_slice(&slot.token_id.to_le_bytes());
    }
    buf[strings_offset as usize..strings_offset as usize + strings_blob.len()]
        .copy_from_slice(&strings_blob);

    for (i, &s) in row_scales.iter().enumerate() {
        let off = scales_offset as usize + i * 4;
        buf[off..off + 4].copy_from_slice(&s.to_le_bytes());
    }
    if let Some(cs) = col_scales {
        for (i, &s) in cs.iter().enumerate() {
            let off = scales_offset as usize + (vocab_size + i) * 4;
            buf[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
    }
    for (i, &w) in weights.iter().enumerate() {
        buf[weights_offset as usize + i] = w as u8;
    }

    let mut flags = FLAG_LOWERCASE;
    if col_scales.is_some() {
        flags |= FLAG_HAS_COL_SCALES;
    }
    let header = Header {
        magic: MAGIC,
        version: VERSION_V1,
        flags,
        dims: D as u32,
        vocab_size: vocab_size as u32,
        table_cap: table_cap as u32,
        unk_id: u32::MAX,
        checksum: 0,
        vocab_offset,
        strings_offset,
        scales_offset,
        weights_offset,
    };
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts((&header as *const Header).cast::<u8>(), size_of::<Header>())
    };
    buf[..64].copy_from_slice(hdr_bytes);
    buf
}

#[test]
fn embed_into_scalar_and_l2_norm() {
    let col_scales = [1.0f32, 2.0, 0.5, 1.0];
    let weights: [i8; 8] = [
        10, 0, 0, 0, // row 0: scaled [20, 0, 0, 0] -> with col_scales [20, 0, 0, 0]
        0, 10, 0, 0, // row 1: scaled [0, 5, 0, 0] -> with col_scales [0, 10, 0, 0]
    ];
    let data = build_embed_m2v::<4>(&["alpha", "beta"], &[2.0, 0.5], Some(&col_scales), &weights);
    let path = std::env::temp_dir().join("m2v_test_embed_scalar.m2v");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
    }

    let emb = Embedder::<4>::open(&path, OpenOptions::default()).unwrap();

    // Empty / OOV input returns 0 and [0.0; 4]
    let mut out = [99.0f32; 4];
    assert_eq!(emb.embed_into("unknown_word", &mut out), 0);
    assert_eq!(out, [0.0f32; 4]);

    // Valid input: "alpha beta" -> [20, 10, 0, 0] normalized
    let count = emb.embed_into("Alpha beta", &mut out);
    assert_eq!(count, 2);
    let norm: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm was {norm}");

    let expected_norm = (20.0f32 * 20.0 + 10.0 * 10.0).sqrt();
    assert!((out[0] - 20.0 / expected_norm).abs() < 1e-5);
    assert!((out[1] - 10.0 / expected_norm).abs() < 1e-5);
    assert_eq!(out[2], 0.0);
    assert_eq!(out[3], 0.0);

    let _ = std::fs::remove_file(&path);
}
