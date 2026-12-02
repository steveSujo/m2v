#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::mem::size_of;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

use crate::format::{Header, VocabSlot, FLAG_HAS_COL_SCALES, MAGIC, VERSION_V1};
use crate::{M2vError, OpenOptions};

pub(crate) enum Buffer {
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(Mmap),
    Bytes(&'static [u8]),
    Owned(Box<[u8]>),
    Shared(Arc<[u8]>),
}

impl Buffer {
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Buffer::Mmap(m) => m,
            Buffer::Bytes(b) => b,
            Buffer::Owned(b) => b,
            Buffer::Shared(b) => b,
        }
    }
}

/// Zero-allocation static embedding runtime backed by an immutable memory map or byte buffer.
pub struct Embedder<const D: usize = 256> {
    pub(crate) _buffer: Buffer,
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

// Safety: _buffer is immutable and outlives all derived raw pointers.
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
    /// Opens and validates an `.m2v` file via zero-copy `mmap`.
    ///
    /// # Errors
    ///
    /// Returns [`M2vError::Io`] if the file cannot be opened or mapped,
    /// [`M2vError::InvalidHeader`] if magic bytes or version do not match v1,
    /// [`M2vError::DimMismatch`] if the file dimensions differ from `D`,
    /// [`M2vError::CorruptLayout`] if offsets or alignment fail validation, or
    /// [`M2vError::ChecksumMismatch`] when `verify_checksum` is enabled and CRC32 fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use m2v::{Embedder, OpenOptions};
    ///
    /// let emb = Embedder::<256>::open("blink-8m-256.m2v", OpenOptions::default())?;
    /// # Ok::<(), m2v::M2vError>(())
    /// ```
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg_attr(docsrs, doc(cfg(not(target_arch = "wasm32"))))]
    pub fn open(path: impl AsRef<Path>, opts: OpenOptions) -> Result<Self, M2vError> {
        let file = File::open(path)?;
        // Safety: The file is opened read-only and we treat the mapping as immutable.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_buffer(Buffer::Mmap(mmap), opts)
    }

    /// Validates and wraps a static `.m2v` byte slice (for `include_bytes!` or `wasm32`).
    ///
    /// # Errors
    ///
    /// Returns [`M2vError`] if header, dimension, layout, or checksum validation fails.
    pub fn from_bytes(bytes: &'static [u8], opts: OpenOptions) -> Result<Self, M2vError> {
        Self::from_buffer(Buffer::Bytes(bytes), opts)
    }

    /// Validates and wraps an owned `.m2v` byte buffer (for `wasm32` or preloaded assets).
    ///
    /// # Errors
    ///
    /// Returns [`M2vError`] if header, dimension, layout, or checksum validation fails.
    pub fn from_owned(bytes: Box<[u8]>, opts: OpenOptions) -> Result<Self, M2vError> {
        Self::from_buffer(Buffer::Owned(bytes), opts)
    }

    /// Validates and wraps a shared immutable `.m2v` buffer (`Arc<[u8]>`).
    ///
    /// # Errors
    ///
    /// Returns [`M2vError`] if header, dimension, layout, or checksum validation fails.
    pub fn from_shared(bytes: impl Into<Arc<[u8]>>, opts: OpenOptions) -> Result<Self, M2vError> {
        Self::from_buffer(Buffer::Shared(bytes.into()), opts)
    }

    fn from_buffer(buffer: Buffer, opts: OpenOptions) -> Result<Self, M2vError> {
        let data = buffer.as_slice();
        let len = data.len();

        if len < size_of::<Header>() {
            return Err(M2vError::InvalidHeader);
        }

        let header = read_header(&data[..size_of::<Header>()]);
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
            let actual = crc32fast::hash(&data[size_of::<Header>()..]);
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

        let base_ptr = data.as_ptr();
        if !weights_off.is_multiple_of(32) {
            return Err(M2vError::CorruptLayout);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if matches!(buffer, Buffer::Mmap(_)) && !(base_ptr as usize + weights_off).is_multiple_of(32)
        {
            return Err(M2vError::CorruptLayout);
        }

        // Safety: vocab_off and vocab_bytes fit within data; callers read slots via read_unaligned.
        let slots_ptr = unsafe { base_ptr.add(vocab_off).cast::<VocabSlot>() };

        let mut has_empty = false;
        for i in 0..table_cap {
            // Safety: i < table_cap and vocab_bytes fits within data.
            let slot = unsafe { std::ptr::read_unaligned(slots_ptr.add(i)) };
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

        // Safety: All offsets and byte ranges were validated above against `data.len()`.
        let strings = unsafe { base_ptr.add(strings_off) };
        let row_scales = unsafe { base_ptr.add(scales_off).cast::<f32>() };
        let col_scales = if has_col_scales {
            Some(unsafe { row_scales.add(vocab_size) })
        } else {
            None
        };
        let weights = unsafe { base_ptr.add(weights_off).cast::<i8>() };

        Ok(Self {
            _buffer: buffer,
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

    /// Encodes `text` into a caller-provided `[f32; D]` stack buffer with zero heap allocations.
    ///
    /// Returns the number of matched tokens pooled (`0` if empty or OOV-only, leaving `out` zeroed).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use m2v::{Embedder, OpenOptions};
    ///
    /// let emb = Embedder::<256>::open("blink-8m-256.m2v", OpenOptions::default())?;
    /// let mut out = [0.0f32; 256];
    /// let count = emb.embed_into("zero-allocation embeddings", &mut out);
    /// assert!(count > 0);
    /// # Ok::<(), m2v::M2vError>(())
    /// ```
    pub fn embed_into(&self, text: &str, out: &mut [f32; D]) -> usize {
        crate::simd::embed_into_impl(self, text, out)
    }

    /// Convenience wrapper returning an owned array.
    pub fn embed(&self, text: &str) -> [f32; D] {
        let mut out = [0.0f32; D];
        self.embed_into(text, &mut out);
        out
    }

    /// Encodes a slice of texts into caller-provided output buffers without extra allocations.
    ///
    /// # Panics
    ///
    /// Panics if `texts.len() != out.len()`.
    pub fn embed_batch_into<S: AsRef<str>>(&self, texts: &[S], out: &mut [[f32; D]]) {
        assert_eq!(
            texts.len(),
            out.len(),
            "texts and out slice lengths must match"
        );
        for (text, dst) in texts.iter().zip(out.iter_mut()) {
            self.embed_into(text.as_ref(), dst);
        }
    }

    /// Encodes a slice of texts in parallel using `rayon` into caller-provided output buffers.
    ///
    /// # Panics
    ///
    /// Panics if `texts.len() != out.len()`.
    #[cfg(feature = "rayon")]
    #[cfg_attr(docsrs, doc(cfg(feature = "rayon")))]
    pub fn par_embed_batch_into<S: AsRef<str> + Sync>(&self, texts: &[S], out: &mut [[f32; D]]) {
        use rayon::prelude::*;

        assert_eq!(
            texts.len(),
            out.len(),
            "texts and out slice lengths must match"
        );
        texts
            .par_iter()
            .zip(out.par_iter_mut())
            .for_each(|(text, dst)| {
                self.embed_into(text.as_ref(), dst);
            });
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

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_from_bytes_pointer_bounds() {
        let raw: [u8; 164] = kani::any();
        // Safety: raw lives for the entire proof body and is only read immutably.
        let static_slice: &'static [u8] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr(), raw.len()) };
        let opts = OpenOptions {
            verify_checksum: false,
            max_tokens: 4,
        };

        if let Ok(emb) = Embedder::<4>::from_bytes(static_slice, opts) {
            let slot_idx: usize = kani::any();
            kani::assume(slot_idx <= emb.table_mask);
            // Safety: from_buffer validated slots_ptr for table_cap elements.
            let slot = unsafe { std::ptr::read_unaligned(emb.slots.add(slot_idx)) };
            if slot.hash != 0 {
                // Safety: from_buffer validated str_offset + str_len <= strings_len.
                let s = unsafe {
                    std::slice::from_raw_parts(
                        emb.strings.add(slot.str_offset as usize),
                        slot.str_len as usize,
                    )
                };
                assert!(s.len() == slot.str_len as usize);
                assert!((slot.token_id as usize) < emb.vocab_size);
            }

            if emb.vocab_size > 0 {
                let tid: usize = kani::any();
                kani::assume(tid < emb.vocab_size);
                // Safety: from_buffer validated row_scales and weights for vocab_size rows of D=4.
                let _scale = unsafe { std::ptr::read_unaligned(emb.row_scales.add(tid)) };
                let row = unsafe { std::slice::from_raw_parts(emb.weights.add(tid * 4), 4) };
                assert!(row.len() == 4);
            }

            if let Some(cs) = emb.col_scales {
                let c_idx: usize = kani::any();
                kani::assume(c_idx < 4);
                let _c = unsafe { std::ptr::read_unaligned(cs.add(c_idx)) };
            }
        }
    }
}
