pub mod format;

use std::path::Path;

/// Errors returned when opening or validating an `.m2v` embedding file.
#[derive(Debug, thiserror::Error)]
pub enum M2vError {
    /// Underlying I/O failure while opening or mapping the file.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Magic bytes or format version did not match `.m2v` v1.
    #[error("invalid magic or unsupported version")]
    InvalidHeader,
    /// File embedding dimensions did not match the compile-time `D` parameter.
    #[error("dimension mismatch: expected {expected}, found {found}")]
    DimMismatch { expected: usize, found: usize },
    /// Alignment, table capacity, or section bounds check failed.
    #[error("alignment or bounds violation in .m2v file")]
    CorruptLayout,
    /// Optional IEEE CRC32 payload checksum did not match the header.
    #[error("checksum mismatch")]
    ChecksumMismatch,
}

/// Configuration options for [`Embedder::open`].
#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    /// Whether to verify the IEEE CRC32 payload checksum on open.
    pub verify_checksum: bool,
    /// Maximum number of tokens pooled per input string.
    pub max_tokens: usize,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            verify_checksum: false,
            max_tokens: 256,
        }
    }
}

/// Zero-allocation static embedding runtime backed by an immutable memory map.
pub struct Embedder<const D: usize = 384> {
    _mmap: Option<memmap2::Mmap>,
    _marker: std::marker::PhantomData<[f32; D]>,
}

// Safety: Embedder owns an immutable memory mapping once constructed.
unsafe impl<const D: usize> Send for Embedder<D> {}
unsafe impl<const D: usize> Sync for Embedder<D> {}

impl<const D: usize> Embedder<D> {
    /// Opens and validates an `.m2v` file via zero-copy mmap.
    pub fn open(_path: impl AsRef<Path>, _opts: OpenOptions) -> Result<Self, M2vError> {
        todo!("TASK-M0-001")
    }

    /// Zero-allocation embed into a caller-provided stack buffer.
    pub fn embed_into(&self, _text: &str, _out: &mut [f32; D]) -> usize {
        todo!("TASK-M0-001")
    }

    /// Convenience wrapper returning an owned array.
    pub fn embed(&self, text: &str) -> [f32; D] {
        let mut out = [0.0f32; D];
        self.embed_into(text, &mut out);
        out
    }

    /// Streams token IDs without allocating, invoking `f` for each matched token.
    pub fn tokenize_each(&self, _text: &str, _f: impl FnMut(u32)) {
        todo!("TASK-M0-001")
    }

    /// Returns the number of token rows in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        todo!("TASK-M0-001")
    }
}
