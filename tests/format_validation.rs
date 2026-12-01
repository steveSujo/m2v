use std::fs::File;
use std::io::Write;
use std::mem::size_of;
use std::path::PathBuf;

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_LOWERCASE, MAGIC, VERSION_V1};
use m2v::{Embedder, M2vError, OpenOptions};

fn write_temp(name: &str, bytes: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("m2v_val_{name}.m2v"));
    let mut f = File::create(&path).unwrap();
    f.write_all(bytes).unwrap();
    path
}

fn build_base_bytes() -> Vec<u8> {
    let dims = 4usize;
    let tokens = ["alpha", "beta"];
    let vocab_size = tokens.len();
    let table_cap = 4usize;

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
    let weights_offset = (scales_offset + (vocab_size * 4) as u64 + 31) & !31;
    let total_len = weights_offset as usize + vocab_size * dims;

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
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts((&header as *const Header).cast::<u8>(), size_of::<Header>())
    };
    buf[..64].copy_from_slice(hdr_bytes);
    buf
}

#[test]
fn reject_corrupt_m2v_inputs() {
    let default_opts = OpenOptions::default();

    // 1. Truncated file
    let p1 = write_temp("truncated", &[0u8; 32]);
    assert!(matches!(
        Embedder::<4>::open(&p1, default_opts),
        Err(M2vError::InvalidHeader)
    ));
    let _ = std::fs::remove_file(&p1);

    // 2. Bad magic
    let mut bad_magic = build_base_bytes();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    let p2 = write_temp("bad_magic", &bad_magic);
    assert!(matches!(
        Embedder::<4>::open(&p2, default_opts),
        Err(M2vError::InvalidHeader)
    ));
    let _ = std::fs::remove_file(&p2);

    // 3. Dimension mismatch
    let base = build_base_bytes();
    let p3 = write_temp("dim_mismatch", &base);
    assert!(matches!(
        Embedder::<8>::open(&p3, default_opts),
        Err(M2vError::DimMismatch {
            expected: 8,
            found: 4
        })
    ));
    let _ = std::fs::remove_file(&p3);

    // 4. Unaligned weights_offset
    let mut unaligned = build_base_bytes();
    let orig_weights_off = u64::from_le_bytes(unaligned[56..64].try_into().unwrap());
    unaligned[56..64].copy_from_slice(&(orig_weights_off - 4).to_le_bytes());
    let p4 = write_temp("unaligned_weights", &unaligned);
    assert!(matches!(
        Embedder::<4>::open(&p4, default_opts),
        Err(M2vError::CorruptLayout)
    ));
    let _ = std::fs::remove_file(&p4);

    // 5. Out-of-bounds str_offset
    let mut oob_str = build_base_bytes();
    for i in 0..4 {
        let off = 64 + i * 16;
        let h = u64::from_le_bytes(oob_str[off..off + 8].try_into().unwrap());
        if h != 0 {
            oob_str[off + 8..off + 12].copy_from_slice(&9999u32.to_le_bytes());
            break;
        }
    }
    let p5 = write_temp("oob_str", &oob_str);
    assert!(matches!(
        Embedder::<4>::open(&p5, default_opts),
        Err(M2vError::CorruptLayout)
    ));
    let _ = std::fs::remove_file(&p5);

    // 6. Full hash table with zero empty slots
    let mut full_table = build_base_bytes();
    for i in 0..4 {
        let off = 64 + i * 16;
        let h = u64::from_le_bytes(full_table[off..off + 8].try_into().unwrap());
        if h == 0 {
            full_table[off..off + 8].copy_from_slice(&123u64.to_le_bytes());
            full_table[off + 8..off + 12].copy_from_slice(&0u32.to_le_bytes());
            full_table[off + 12..off + 14].copy_from_slice(&1u16.to_le_bytes());
            full_table[off + 14..off + 16].copy_from_slice(&0u16.to_le_bytes());
        }
    }
    let p6 = write_temp("full_table", &full_table);
    assert!(matches!(
        Embedder::<4>::open(&p6, default_opts),
        Err(M2vError::CorruptLayout)
    ));
    let _ = std::fs::remove_file(&p6);

    // 7. Bad checksum when verify_checksum is true
    let mut bad_crc = build_base_bytes();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xFF;
    let p7 = write_temp("bad_crc", &bad_crc);
    assert!(matches!(
        Embedder::<4>::open(
            &p7,
            OpenOptions {
                verify_checksum: true,
                max_tokens: 256,
            }
        ),
        Err(M2vError::ChecksumMismatch)
    ));
    let _ = std::fs::remove_file(&p7);
}
