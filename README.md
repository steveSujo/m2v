# m2v

`m2v` is a pure-Rust, zero-allocation inference runtime for Model2Vec static embeddings. It reads packed `.m2v` v1 binary files via `mmap` or in-memory byte buffers, streams tokens directly out of an open-addressed hash table, accumulates int8 rows using AVX2+FMA or NEON, and outputs unit L2-normalized `[f32; D]` vectors on the stack.

## Pre-Packed Models

Pre-packed, CRC32-verified `.m2v` v1 binaries are hosted on Hugging Face at [huggingface.co/dataDaemon/m2v-models](https://huggingface.co/dataDaemon/m2v-models) so that Rust applications can start embedding immediately without installing Python or PyTorch.

| Model | Dimensions | Size | Payload CRC32 | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `blink-8m-256.m2v` | `256` | `8.62 MiB` | `0x6a345b86` | General English prose, 30k WordPiece vocabulary |
| `blink-code-16m-256.m2v` | `256` | `17.93 MiB` | `0x5cd263bf` | Source code retrieval, camelCase and snake_case aware |
| `potion-retrieval-32m-256.m2v` | `256` | `18.05 MiB` | `0x28c72c2c` | High-recall 256-dim retrieval option |

Download a model directly:

```sh
curl -L -o blink-8m-256.m2v \
  https://huggingface.co/dataDaemon/m2v-models/resolve/main/blink-8m-256.m2v
```

## Quick Start

`Embedder<D>` defaults to `D = 256` because 256-dim int8 rows fit cleanly in L1/L2 cache lines while preserving retrieval quality.

```rust
use m2v::{cosine, Embedder, OpenOptions};

fn main() -> Result<(), m2v::M2vError> {
    let emb = Embedder::<256>::open(
        "blink-8m-256.m2v",
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )?;

    let mut a = [0.0f32; 256];
    let mut b = [0.0f32; 256];
    emb.embed_into("zero-allocation static embeddings", &mut a);
    emb.embed_into("fast stack-allocated vector runtime", &mut b);

    let similarity = cosine(&a, &b);
    println!("cosine similarity: {similarity:.4}");
    Ok(())
}
```

For 384-dim models, specify the dimension via turbofish:

```rust
let emb = Embedder::<384>::open("minilm-384.m2v", OpenOptions::default())?;
```

## In-Memory, `include_bytes!`, and `wasm32`

When bundling models inside game assets, single-file CLIs, or `wasm32` targets where `mmap` is unavailable, load directly from static slices, owned buffers, or shared `Arc<[u8]>` handles:

```rust
static MODEL_BYTES: &[u8] = include_bytes!("blink-8m-256.m2v");
let emb = Embedder::<256>::from_bytes(MODEL_BYTES, OpenOptions::default())?;
```

Non-mmap constructors tolerate 1-byte-aligned buffers by reading vocabulary slots and float scales with unaligned loads.

## Batch Encoding and Storage Helpers

- `embed_batch_into`: encodes `&[S]` into `&mut [[f32; D]]` with zero extra heap allocations.
- `par_embed_batch_into`: parallel batch encoding enabled by the optional `rayon` Cargo feature.
- `m2v::cosine`: SIMD-accelerated dot product for unit-normalized vectors, useful for exact in-memory top-K search over small catalogs.
- `m2v::as_le_bytes`: returns a `&[u8]` view over `&[f32; D]` on little-endian targets so that vectors bind straight into SQLite `BLOB` columns without copying.

## Examples

Run the bundled integration recipes against a downloaded `.m2v` file:

- `examples/in_memory_topk.rs`: zero-dependency exact top-K search over `Vec<[f32; 256]>` using `m2v::cosine`.
- `examples/sqlite_vec.rs`: storing and querying `m2v::as_le_bytes` vectors inside SQLite (`rusqlite` `BLOB` rows).
- `examples/orion_search.rs`: filtered HNSW vector indexing and `search_with_filter` with [`orion-vdb`](https://crates.io/crates/orion-vdb).

```sh
cargo run --example in_memory_topk -- blink-8m-256.m2v
cargo run --example sqlite_vec -- blink-8m-256.m2v
cargo run --example orion_search -- blink-8m-256.m2v
```

## Benchmarks

Release measurements on `AMD Ryzen 5 4600H` (6C/12T Zen 2, AVX2+FMA, Windows) running `examples/bench_m2v.rs` against `blink-8m-256.m2v` (`256` dims, `30,000` WordPiece tokens, `8.62 MiB`):

| Benchmark | Workload | Mean Latency | Throughput |
| :--- | :--- | :---: | :---: |
| `open_no_crc` | `mmap` + `65,536`-slot bounds scan | `2.00 ms` | n/a |
| `open_crc` | `mmap` + bounds scan + IEEE CRC32 | `10.22 ms` | n/a |
| `emb_short` | `4`-token query | `1.23 us` | `814,929 ops/s` |
| `emb_medium` | `20`-token sentence | `3.44 us` | `~290,700 ops/s` |
| `emb_long` | `256`-token capped paragraph | `34.54 us` | `~28,950 ops/s` |
| `mt_8_threads` | `8` threads sharing `Arc<Embedder<256>>` (`20` tokens) | n/a | `1.59M embeds/s` |

Sharing one `mmap` across 8 worker threads scales linearly without lock contention because each thread pools into its own stack `[f32; 256]` buffer.

Reproduce locally:

```sh
cargo run --release --example bench_m2v -- blink-8m-256.m2v
```

## Binary Format

See `SPEC.md` included in this crate for the full `.m2v` v1 binary layout, alignment rules, FNV-1a open-addressed hash table, and int8 quantization details.

## License

Dual-licensed under `MIT` or `Apache-2.0`.
