use std::fs::File;
use std::io::Write;
use std::mem::size_of;

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_LOWERCASE, MAGIC, VERSION_V1};
use m2v::{Embedder, OpenOptions};

fn build_valid_m2v_bytes(dims: usize, tokens: &[&str]) -> Vec<u8> {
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
    let scales_bytes = vocab_size * 4;
    let weights_offset = (scales_offset + scales_bytes as u64 + 31) & !31;
    let weights_bytes = vocab_size * dims;
    let total_len = weights_offset as usize + weights_bytes;

    let mut buf = vec![0u8; total_len];

    // Write slots
    for (i, slot) in slots.iter().enumerate() {
        let off = vocab_offset as usize + i * size_of::<VocabSlot>();
        buf[off..off + 8].copy_from_slice(&slot.hash.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&slot.str_offset.to_le_bytes());
        buf[off + 12..off + 14].copy_from_slice(&slot.str_len.to_le_bytes());
        buf[off + 14..off + 16].copy_from_slice(&slot.token_id.to_le_bytes());
    }

    // Write strings
    buf[strings_offset as usize..strings_offset as usize + strings_blob.len()]
        .copy_from_slice(&strings_blob);

    // Write row scales (1.0f32)
    for r in 0..vocab_size {
        let off = scales_offset as usize + r * 4;
        buf[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }

    // Write weights (1i8)
    for b in &mut buf[weights_offset as usize..weights_offset as usize + weights_bytes] {
        *b = 1i8 as u8;
    }

    let checksum = crc32fast::hash(&buf[64..]);
    let header = Header {
        magic: MAGIC,
        version: VERSION_V1,
        flags: FLAG_LOWERCASE,
        dims: dims as u32,
        vocab_size: vocab_size as u32,
        table_cap: table_cap as u32,
        unk_id: u32::MAX,
        checksum,
        vocab_offset,
        strings_offset,
        scales_offset,
        weights_offset,
    };

    // Safety: Header is #[repr(C)] 64 bytes with no padding.
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts((&header as *const Header).cast::<u8>(), size_of::<Header>())
    };
    buf[..64].copy_from_slice(hdr_bytes);
    buf
}

#[test]
fn open_valid_m2v_file() {
    let data = build_valid_m2v_bytes(4, &["hello", "world"]);
    let path = std::env::temp_dir().join("m2v_test_open_valid.m2v");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
    }

    let emb = Embedder::<4>::open(
        &path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )
    .expect("valid .m2v file should open");
    assert_eq!(emb.vocab_size(), 2);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_default_256_m2v_file() {
    let data = build_valid_m2v_bytes(256, &["blink", "code"]);
    let path = std::env::temp_dir().join("m2v_test_open_default_256.m2v");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
    }

    // No turbofish: exercises default const D = 256.
    let emb: Embedder = Embedder::open(&path, OpenOptions::default())
        .expect("default Embedder should open 256-dim .m2v");
    assert_eq!(emb.vocab_size(), 2);

    let _ = std::fs::remove_file(&path);
}
