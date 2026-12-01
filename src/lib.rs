pub mod embedder;
pub mod format;
pub mod simd;
pub mod tokenizer;

pub use embedder::Embedder;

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
