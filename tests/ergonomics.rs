use std::mem::size_of;

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_LOWERCASE, MAGIC, VERSION_V1};
use m2v::{as_le_bytes, cosine, Embedder, OpenOptions};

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
    let total_size = weights_offset as usize + weights_bytes;

    let mut buf = vec![0u8; total_size];

    let slot_bytes = unsafe {
        std::slice::from_raw_parts(
            slots.as_ptr().cast::<u8>(),
            table_cap * size_of::<VocabSlot>(),
        )
    };
    buf[vocab_offset as usize..vocab_offset as usize + slot_bytes.len()].copy_from_slice(slot_bytes);
    buf[strings_offset as usize..strings_offset as usize + strings_blob.len()]
        .copy_from_slice(&strings_blob);

    for tid in 0..vocab_size {
        let scale = 0.05f32 * ((tid + 1) as f32);
        let off = scales_offset as usize + tid * 4;
        buf[off..off + 4].copy_from_slice(&scale.to_le_bytes());

        for d in 0..dims {
            let val = (((tid * 37 + d * 13) % 250) as i32 - 125) as i8;
            buf[weights_offset as usize + tid * dims + d] = val as u8;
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
        unk_id: 0,
        vocab_offset,
        strings_offset,
        scales_offset,
        weights_offset,
        checksum,
    };
    let header_bytes = unsafe {
        std::slice::from_raw_parts((&header as *const Header).cast::<u8>(), size_of::<Header>())
    };
    buf[..64].copy_from_slice(header_bytes);
    buf
}

fn leak_aligned_32(bytes: &[u8]) -> &'static [u8] {
    #[repr(align(32))]
    #[allow(dead_code)]
    struct Align32([u8; 32]);

    let chunks = bytes.len().div_ceil(32);
    let mut aligned: Vec<Align32> = Vec::with_capacity(chunks);
    for chunk in bytes.chunks(32) {
        let mut block = [0u8; 32];
        block[..chunk.len()].copy_from_slice(chunk);
        aligned.push(Align32(block));
    }
    let leaked: &'static [Align32] = Box::leak(aligned.into_boxed_slice());
    let ptr = leaked.as_ptr().cast::<u8>();
    unsafe { std::slice::from_raw_parts(ptr, bytes.len()) }
}

#[test]
fn batch_cosine_and_le_bytes_parity() {
    const D: usize = 256;
    let raw = build_valid_m2v_bytes(D, &["<unk>", "rust", "fast", "vectors", "search"]);
    let static_bytes = leak_aligned_32(&raw);
    let emb = Embedder::<D>::from_bytes(
        static_bytes,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 64,
        },
    )
    .expect("from_bytes should succeed");

    let texts = ["rust vectors", "fast search", "", "rust fast search"];
    let mut batch_out = [[0.0f32; D]; 4];
    emb.embed_batch_into(&texts, &mut batch_out);

    for (i, text) in texts.iter().enumerate() {
        let mut single = [0.0f32; D];
        emb.embed_into(text, &mut single);
        assert_eq!(batch_out[i], single);
    }

    #[cfg(feature = "rayon")]
    {
        let mut par_out = [[0.0f32; D]; 4];
        emb.par_embed_batch_into(&texts, &mut par_out);
        assert_eq!(par_out, batch_out);
    }

    // Cosine parity for D=256 (SIMD full blocks) and D=11 (SIMD + scalar tail)
    let sim = cosine(&batch_out[0], &batch_out[3]);
    let scalar_sim: f32 = batch_out[0]
        .iter()
        .zip(batch_out[3].iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!((sim - scalar_sim).abs() < 1e-5);

    let a11 = [0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, 0.9, -1.0, 0.25];
    let b11 = [-0.3f32, 0.5, 0.1, -0.4, 0.2, 0.7, 0.8, -0.1, 0.3, 0.6, -0.5];
    let sim11 = cosine(&a11, &b11);
    let scalar11: f32 = a11.iter().zip(b11.iter()).map(|(x, y)| x * y).sum();
    assert!((sim11 - scalar11).abs() < 1e-5);

    // as_le_bytes parity
    let bytes = as_le_bytes(&batch_out[0]);
    assert_eq!(bytes.len(), D * 4);
    for (i, &val) in batch_out[0].iter().enumerate() {
        assert_eq!(&bytes[i * 4..(i + 1) * 4], &val.to_le_bytes());
    }
}
