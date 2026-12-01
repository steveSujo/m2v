//! # `m2v`: Pure-Rust Static Embedding Engine
//!
//! Zero-copy, zero-allocation runtime for `.m2v` v1 static embedding models.
//! `m2v` reads packed binary models via `mmap` or in-memory byte buffers, streams
//! tokens out of an open-addressed FNV-1a hash table, accumulates int8 rows with
//! AVX2+FMA or NEON, and writes unit L2-normalized `[f32; D]` vectors onto the stack.
//!
//! Pre-packed `.m2v` v1 binaries are hosted on Hugging Face at
//! [huggingface.co/dataDaemon/m2v-models](https://huggingface.co/dataDaemon/m2v-models)
//! so that Rust applications can embed text without installing Python or PyTorch.
//!
//! ## Quick Start
//!
//! [`Embedder<D>`] defaults to `D = 256` because 256-dim int8 rows fit cleanly
//! in L1/L2 cache lines while preserving retrieval quality.
//!
//! ```no_run
//! use m2v::{cosine, Embedder, OpenOptions};
//!
//! fn main() -> Result<(), m2v::M2vError> {
//!     let embedder = Embedder::<256>::open("blink-8m-256.m2v", OpenOptions::default())?;
//!
//!     let mut a = [0.0f32; 256];
//!     let mut b = [0.0f32; 256];
//!     let tokens = embedder.embed_into("fast embedded vector search", &mut a);
//!     embedder.embed_into("zero-allocation rust embeddings", &mut b);
//!
//!     assert!(tokens > 0);
//!     println!("cosine similarity: {:.4}", cosine(&a, &b));
//!     Ok(())
//! }
//! ```
//!
//! ## Custom Dimensions and In-Memory Loading
//!
//! Specify non-256 dimensions via turbofish (`Embedder::<384>::open(...)`), or load
//! static `include_bytes!` slices and shared `Arc<[u8]>` buffers on `wasm32` targets:
//!
//! ```no_run
//! use m2v::{Embedder, OpenOptions};
//!
//! fn load_bundled(bytes: &'static [u8]) -> Result<[f32; 256], m2v::M2vError> {
//!     // Pass include_bytes!("blink-8m-256.m2v") here in your crate.
//!     let embedder = Embedder::<256>::from_bytes(bytes, OpenOptions::default())?;
//!     Ok(embedder.embed("bundled asset embedding"))
//! }
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

/// Embedding runtime and buffer backing types.
pub mod embedder;
/// `.m2v` v1 binary header, flags, vocabulary slot layout, and FNV-1a hashing.
pub mod format;
/// SIMD row accumulation, fused L2 normalization, and cosine similarity kernels.
pub mod simd;
/// Zero-allocation streaming whole-word, camelCase, and WordPiece tokenizer.
pub mod tokenizer;

pub use embedder::Embedder;
pub use simd::cosine;

/// Returns a zero-copy little-endian byte slice view over a fixed-size embedding array.
///
/// Useful for binding `[f32; D]` vectors directly into SQLite `BLOB` columns
/// without copying or intermediate allocation.
///
/// # Examples
///
/// ```
/// let vec = [1.0f32, -0.5, 0.25, 0.0];
/// let bytes = m2v::as_le_bytes(&vec);
/// assert_eq!(bytes.len(), 16);
/// assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
/// ```
#[cfg(target_endian = "little")]
#[inline]
pub fn as_le_bytes<const D: usize>(vec: &[f32; D]) -> &[u8] {
    // Safety: [f32; D] is contiguous, initialized, and matches little-endian IEEE-754 layout on little-endian targets.
    unsafe { std::slice::from_raw_parts(vec.as_ptr().cast::<u8>(), std::mem::size_of_val(vec)) }
}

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
    DimMismatch {
        /// Compile-time dimension parameter `D`.
        expected: usize,
        /// Dimension count recorded in the `.m2v` header.
        found: usize,
    },
    /// Alignment, table capacity, or section bounds check failed.
    #[error("alignment or bounds violation in .m2v file")]
    CorruptLayout,
    /// Optional IEEE CRC32 payload checksum did not match the header.
    #[error("checksum mismatch")]
    ChecksumMismatch,
}

/// Configuration options for [`Embedder::open`] and buffer constructors.
#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    /// Verify the payload IEEE CRC32 checksum on open (`~10 ms` for a 9 MiB model).
    ///
    /// Set to `false` for instant (`~2 ms`) lazy `mmap` startup once the
    /// file has been validated at download or ingest time.
    pub verify_checksum: bool,
    /// Maximum number of tokens pooled per input string (default: `256`).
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
