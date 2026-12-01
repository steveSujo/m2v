use std::fs::File;
use std::mem::size_of;
use std::path::Path;

use memmap2::Mmap;

use crate::format::{Header, VocabSlot, FLAG_HAS_COL_SCALES, MAGIC, VERSION_V1};
use crate::{M2vError, OpenOptions};

/// Zero-allocation static embedding runtime backed by an immutable memory map.
pub struct Embedder<const D: usize = 384> {
    pub(crate) _mmap: Mmap,
    #[allow(dead_code)]
    pub(crate) flags: u16,
    pub(crate) vocab_size: usize,
    #[allow(dead_code)]
    pub(crate) table_mask: usize,
    #[allow(dead_code)]
    pub(crate) max_tokens: usize,
    #[allow(dead_code)]
    pub(crate) unk_id: u32,
    #[allow(dead_code)]
    pub(crate) slots: *const VocabSlot,
    #[allow(dead_code)]
    pub(crate) strings: *const u8,
    #[allow(dead_code)]
    pub(crate) strings_len: usize,
    #[allow(dead_code)]
    pub(crate) row_scales: *const f32,
    #[allow(dead_code)]
    pub(crate) col_scales: Option<*const f32>,
    #[allow(dead_code)]
    pub(crate) weights: *const i8,
}

// Safety: _mmap is immutable and outlives all derived raw pointers.
unsafe impl<const D: usize> Send for Embedder<D> {}
unsafe impl<const D: usize> Sync for Embedder<D> {}

fn read_header(bytes: &[u8]) -> Header {
    Header {
        magic: bytes[0..8].try_into().expect("8 bytes"),
        version: u16::from_le_bytes(bytes[8..10].try_into().expect("2 bytes")),
        flags: u16::from_le_bytes(bytes[10..12].try_into().expect("2 bytes")),
        dims: u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes")),
        vocab_size: u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
        table_cap: u32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes")),
        unk_id: u32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")),
        checksum: u32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes")),
        vocab_offset: u64::from_le_bytes(bytes[32..40].try_into().expect("8 bytes")),
        strings_offset: u64::from_le_bytes(bytes[40..48].try_into().expect("8 bytes")),
        scales_offset: u64::from_le_bytes(bytes[48..56].try_into().expect("8 bytes")),
        weights_offset: u64::from_le_bytes(bytes[56..64].try_into().expect("8 bytes")),
    }
}

fn checked_end(offset: u64, byte_len: usize, file_len: usize) -> Result<usize, M2vError> {
    let off = usize::try_from(offset).map_err(|_| M2vError::CorruptLayout)?;
    let end = off.checked_add(byte_len).ok_or(M2vError::CorruptLayout)?;
    if end > file_len {
        return Err(M2vError::CorruptLayout);
    }
    Ok(off)
}

impl<const D: usize> Embedder<D> {
    /// Opens and validates an `.m2v` file via zero-copy mmap.
    pub fn open(path: impl AsRef<Path>, opts: OpenOptions) -> Result<Self, M2vError> {
        let file = File::open(path)?;
        // Safety: The file is opened read-only and we treat the mapping as immutable.
        let mmap = unsafe { Mmap::map(&file)? };
        let len = mmap.len();

        if len < size_of::<Header>() {
            return Err(M2vError::InvalidHeader);
        }

        let header = read_header(&mmap[..size_of::<Header>()]);
        if header.magic != MAGIC || header.version != VERSION_V1 {
            return Err(M2vError::InvalidHeader);
        }

        if header.dims as usize != D || D == 0 {
            return Err(M2vError::DimMismatch {
                expected: D,
                found: header.dims as usize,
            });
        }

        let vocab_size = header.vocab_size as usize;
        if vocab_size > 65_535 {
            return Err(M2vError::CorruptLayout);
        }

        let table_cap = header.table_cap as usize;
        if table_cap == 0 || !table_cap.is_power_of_two() {
            return Err(M2vError::CorruptLayout);
        }

        if header.unk_id != u32::MAX && (header.unk_id as usize) >= vocab_size {
            return Err(M2vError::CorruptLayout);
        }

        if opts.verify_checksum {
            let actual = crc32fast::hash(&mmap[size_of::<Header>()..]);
            if actual != header.checksum {
                return Err(M2vError::ChecksumMismatch);
            }
        }

        let vocab_bytes = table_cap
            .checked_mul(size_of::<VocabSlot>())
            .ok_or(M2vError::CorruptLayout)?;
        let vocab_off = checked_end(header.vocab_offset, vocab_bytes, len)?;
        if vocab_off < size_of::<Header>() || vocab_off % std::mem::align_of::<VocabSlot>() != 0 {
            return Err(M2vError::CorruptLayout);
        }

        let strings_off = usize::try_from(header.strings_offset).map_err(|_| M2vError::CorruptLayout)?;
        let scales_off_raw =
            usize::try_from(header.scales_offset).map_err(|_| M2vError::CorruptLayout)?;
        if strings_off > scales_off_raw || strings_off < vocab_off + vocab_bytes {
            return Err(M2vError::CorruptLayout);
        }
        let strings_len = scales_off_raw - strings_off;

        let has_col_scales = (header.flags & FLAG_HAS_COL_SCALES) != 0;
        let scales_floats = vocab_size
            .checked_add(if has_col_scales { D } else { 0 })
            .ok_or(M2vError::CorruptLayout)?;
        let scales_bytes = scales_floats
            .checked_mul(size_of::<f32>())
            .ok_or(M2vError::CorruptLayout)?;
        let scales_off = checked_end(header.scales_offset, scales_bytes, len)?;
        if scales_off % std::mem::align_of::<f32>() != 0 {
            return Err(M2vError::CorruptLayout);
        }

        let weights_bytes = vocab_size.checked_mul(D).ok_or(M2vError::CorruptLayout)?;
        let weights_off = checked_end(header.weights_offset, weights_bytes, len)?;
        if weights_off < scales_off + scales_bytes {
            return Err(M2vError::CorruptLayout);
        }

        let base_ptr = mmap.as_ptr();
        if !weights_off.is_multiple_of(32) || !(base_ptr as usize + weights_off).is_multiple_of(32) {
            return Err(M2vError::CorruptLayout);
        }

        // Safety: vocab_off is 8-byte aligned and vocab_bytes fits within mmap.
        let slots_ptr = unsafe { base_ptr.add(vocab_off).cast::<VocabSlot>() };
        let slots_slice = unsafe { std::slice::from_raw_parts(slots_ptr, table_cap) };

        let mut has_empty = false;
        for slot in slots_slice {
            if slot.hash == 0 {
                has_empty = true;
                continue;
            }
            let str_end = (slot.str_offset as usize)
                .checked_add(slot.str_len as usize)
                .ok_or(M2vError::CorruptLayout)?;
            if str_end > strings_len || (slot.token_id as usize) >= vocab_size {
                return Err(M2vError::CorruptLayout);
            }
        }
        if !has_empty {
            return Err(M2vError::CorruptLayout);
        }

        // Safety: All offsets and byte ranges were validated above against `mmap.len()`.
        let strings = unsafe { base_ptr.add(strings_off) };
        let row_scales = unsafe { base_ptr.add(scales_off).cast::<f32>() };
        let col_scales = if has_col_scales {
            Some(unsafe { row_scales.add(vocab_size) })
        } else {
            None
        };
        let weights = unsafe { base_ptr.add(weights_off).cast::<i8>() };

        Ok(Self {
            _mmap: mmap,
            flags: header.flags,
            vocab_size,
            table_mask: table_cap - 1,
            max_tokens: opts.max_tokens,
            unk_id: header.unk_id,
            slots: slots_ptr,
            strings,
            strings_len,
            row_scales,
            col_scales,
            weights,
        })
    }

    /// Zero-allocation embed into a caller-provided stack buffer.
    pub fn embed_into(&self, text: &str, out: &mut [f32; D]) -> usize {
        crate::simd::embed_into_impl(self, text, out)
    }

    /// Convenience wrapper returning an owned array.
    pub fn embed(&self, text: &str) -> [f32; D] {
        let mut out = [0.0f32; D];
        self.embed_into(text, &mut out);
        out
    }

    /// Streams token IDs without allocating, invoking `f` for each matched token.
    pub fn tokenize_each(&self, text: &str, f: impl FnMut(u32)) {
        crate::tokenizer::tokenize_each_impl(self, text, f);
    }

    /// Returns the number of token rows in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}
