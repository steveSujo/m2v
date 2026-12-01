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
    pub magic: [u8; 8],
    pub version: u16,
    pub flags: u16,
    pub dims: u32,
    pub vocab_size: u32,
    pub table_cap: u32,
    pub unk_id: u32,
    pub checksum: u32,
    pub vocab_offset: u64,
    pub strings_offset: u64,
    pub scales_offset: u64,
    pub weights_offset: u64,
}

/// 16-byte open-addressing vocabulary hash slot.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabSlot {
    pub hash: u64,
    pub str_offset: u32,
    pub str_len: u16,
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
