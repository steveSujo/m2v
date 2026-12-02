#[cfg(target_endian = "big")]
compile_error!("m2v requires a little-endian target");

/// Magic bytes identifying an `.m2v` binary file.
pub const MAGIC: [u8; 8] = *b"M2V_DATA";
/// Current `.m2v` format version.
pub const VERSION_V1: u16 = 1;

/// Flag bit indicating `col_scales: [f32; dims]` follows `row_scales`.
pub const FLAG_HAS_COL_SCALES: u16 = 1 << 0;
/// Flag bit indicating input text should be lowercased before vocabulary lookup.
pub const FLAG_LOWERCASE: u16 = 1 << 1;
/// Flag bit indicating WordPiece `##` subword continuation fallback is enabled.
pub const FLAG_WORDPIECE: u16 = 1 << 2;
/// Flag bit indicating ASCII camelCase / PascalCase transitions should split into sub-spans.
pub const FLAG_SPLIT_CAMEL: u16 = 1 << 3;

/// 64-byte `.m2v` v1 file header with zero internal or tail padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Magic bytes (`b"M2V_DATA"`).
    pub magic: [u8; 8],
    /// Binary format version (`1` for `.m2v` v1).
    pub version: u16,
    /// Bitmask of tokenizer and scale flags (`FLAG_*`).
    pub flags: u16,
    /// Embedding vector dimension count `D`.
    pub dims: u32,
    /// Number of token rows in the vocabulary.
    pub vocab_size: u32,
    /// Power-of-two capacity of the open-addressed hash table.
    pub table_cap: u32,
    /// Fallback token ID for out-of-vocabulary inputs (`u32::MAX` if disabled).
    pub unk_id: u32,
    /// IEEE CRC32 checksum of the payload starting at byte offset `64`.
    pub checksum: u32,
    /// Byte offset of the [`VocabSlot`] table.
    pub vocab_offset: u64,
    /// Byte offset of the UTF-8 token string arena.
    pub strings_offset: u64,
    /// Byte offset of `row_scales` (followed by optional `col_scales`).
    pub scales_offset: u64,
    /// Byte offset of the 32-byte-aligned `i8` quantized weight matrix.
    pub weights_offset: u64,
}

/// 16-byte open-addressing vocabulary hash slot.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabSlot {
    /// FNV-1a 64-bit hash of the token bytes (`0` denotes an empty slot).
    pub hash: u64,
    /// Byte offset into the UTF-8 string arena.
    pub str_offset: u32,
    /// Length of the token string in bytes.
    pub str_len: u16,
    /// Row index into `row_scales` and `weights`.
    pub token_id: u16,
}

const _: () = assert!(std::mem::size_of::<Header>() == 64);
const _: () = assert!(std::mem::size_of::<VocabSlot>() == 16);

/// Computes FNV-1a 64-bit hash for token bytes, mapping `0` to `1` so `0` stays reserved for empty slots.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_fnv1a_nonzero() {
        let bytes: [u8; 8] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        assert!(fnv1a_64(&bytes[..len]) != 0);
    }
}
