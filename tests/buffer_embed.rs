use std::fs::File;
use std::io::Write;
use std::mem::size_of;
use std::sync::Arc;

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

    for (i, slot) in slots.iter().enumerate() {
        let off = vocab_offset as usize + i * size_of::<VocabSlot>();
        buf[off..off + 8].copy_from_slice(&slot.hash.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&slot.str_offset.to_le_bytes());
        buf[off + 12..off + 14].copy_from_slice(&slot.str_len.to_le_bytes());
        buf[off + 14..off + 16].copy_from_slice(&slot.token_id.to_le_bytes());
    }

    buf[strings_offset as usize..strings_offset as usize + strings_blob.len()]
        .copy_from_slice(&strings_blob);

    for r in 0..vocab_size {
        let off = scales_offset as usize + r * 4;
        buf[off..off + 4].copy_from_slice(&((r + 1) as f32).to_le_bytes());
    }

    for r in 0..vocab_size {
        for c in 0..dims {
            let idx = weights_offset as usize + r * dims + c;
            buf[idx] = (((r * 17 + c) % 120) as i8) as u8;
        }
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

    buf[0..8].copy_from_slice(&header.magic);
    buf[8..10].copy_from_slice(&header.version.to_le_bytes());
    buf[10..12].copy_from_slice(&header.flags.to_le_bytes());
    buf[12..16].copy_from_slice(&header.dims.to_le_bytes());
    buf[16..20].copy_from_slice(&header.vocab_size.to_le_bytes());
    buf[20..24].copy_from_slice(&header.table_cap.to_le_bytes());
    buf[24..28].copy_from_slice(&header.unk_id.to_le_bytes());
    buf[28..32].copy_from_slice(&header.checksum.to_le_bytes());
    buf[32..40].copy_from_slice(&header.vocab_offset.to_le_bytes());
    buf[40..48].copy_from_slice(&header.strings_offset.to_le_bytes());
    buf[48..56].copy_from_slice(&header.scales_offset.to_le_bytes());
    buf[56..64].copy_from_slice(&header.weights_offset.to_le_bytes());

    buf
}

#[test]
fn embed_from_bytes_and_owned_match_open() {
    let bytes = build_valid_m2v_bytes(256, &["hello", "world", "rust"]);
    let path = std::env::temp_dir().join("m2v_test_buffer_embed.m2v");
    {
        let mut f = File::create(&path).expect("create temp m2v");
        f.write_all(&bytes).expect("write temp m2v");
    }

    let opts = OpenOptions {
        verify_checksum: true,
        max_tokens: 256,
    };
    let emb_mmap = Embedder::<256>::open(&path, opts).expect("open mmap");
    let emb_owned =
        Embedder::<256>::from_owned(bytes.clone().into_boxed_slice(), opts).expect("from_owned");
    let static_bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    let emb_bytes = Embedder::<256>::from_bytes(static_bytes, opts).expect("from_bytes");

    assert_eq!(emb_mmap.vocab_size(), 3);
    assert_eq!(emb_owned.vocab_size(), 3);
    assert_eq!(emb_bytes.vocab_size(), 3);

    let out_mmap = emb_mmap.embed("hello rust");
    let out_owned = emb_owned.embed("hello rust");
    let out_bytes = emb_bytes.embed("hello rust");

    assert_eq!(out_owned, out_mmap);
    assert_eq!(out_bytes, out_mmap);

    let norm_sq: f32 = out_bytes.iter().map(|x| x * x).sum();
    assert!((norm_sq - 1.0).abs() < 1e-5, "expected unit norm, got {norm_sq}");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn from_shared_and_unaligned_include_bytes() {
    let bytes = build_valid_m2v_bytes(256, &["hello", "world", "rust"]);
    let opts = OpenOptions {
        verify_checksum: true,
        max_tokens: 256,
    };

    let shared_buf: Arc<[u8]> = Arc::from(bytes.clone().into_boxed_slice());
    let emb_shared_a =
        Embedder::<256>::from_shared(Arc::clone(&shared_buf), opts).expect("from_shared a");
    let emb_shared_b = Embedder::<256>::from_shared(shared_buf, opts).expect("from_shared b");
    assert_eq!(
        emb_shared_a.embed("hello rust"),
        emb_shared_b.embed("hello rust")
    );

    // 1-byte-unaligned static slice simulating raw include_bytes!
    let mut padded = Vec::with_capacity(bytes.len() + 1);
    padded.push(0u8);
    padded.extend_from_slice(&bytes);
    let leaked: &'static [u8] = Box::leak(padded.into_boxed_slice());
    let unaligned = &leaked[1..];

    let emb_unaligned =
        Embedder::<256>::from_bytes(unaligned, opts).expect("unaligned from_bytes");
    assert_eq!(
        emb_unaligned.embed("hello rust"),
        emb_shared_a.embed("hello rust")
    );
}
