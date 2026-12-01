use std::env;
use std::process;

use m2v::{cosine, Embedder, OpenOptions};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --example in_memory_topk -- <model.m2v> [query]");
        process::exit(2);
    }

    let model_path = &args[1];
    let query = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("zero allocation rust embeddings");

    let emb = Embedder::<256>::open(
        model_path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )
    .unwrap_or_else(|e| {
        eprintln!("Failed to open {model_path}: {e}");
        process::exit(1);
    });

    let corpus = [
        "Pure-Rust zero-allocation static embeddings with AVX2 and NEON.",
        "Memory-mapped binary files keep cold-start latency under two milliseconds.",
        "SQLite vector storage using raw little-endian float byte slices.",
        "Sourdough bread fermentation requires patience and ambient temperature control.",
    ];

    let mut vectors = vec![[0.0f32; 256]; corpus.len()];
    emb.embed_batch_into(&corpus, &mut vectors);

    let q_vec = emb.embed(query);
    let mut scored: Vec<(f32, &str)> = vectors
        .iter()
        .zip(corpus.iter())
        .map(|(v, &doc)| (cosine(&q_vec, v), doc))
        .collect();

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));

    println!("Query: {query}");
    for (rank, (score, doc)) in scored.iter().take(3).enumerate() {
        println!("{}. [{score:.4}] {doc}", rank + 1);
    }
}
