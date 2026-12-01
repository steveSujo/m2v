use std::env;
use std::process;

use m2v::{as_le_bytes, cosine, Embedder, OpenOptions};
use rusqlite::{params, Connection};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --example sqlite_vec -- <model.m2v> [query]");
        process::exit(2);
    }

    let model_path = &args[1];
    let query = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("sqlite vector blob storage");

    let emb = Embedder::<256>::open(
        model_path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )?;

    let conn = Connection::open_in_memory()?;
    conn.execute(
        "CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT NOT NULL, vec BLOB NOT NULL)",
        [],
    )?;

    let corpus = [
        "Store 256-dim embeddings as 1024-byte little-endian BLOB rows in SQLite.",
        "Zero-allocation inference writes L2-normalized floats directly onto the stack.",
        "Pure-Rust static embeddings run locally with AVX2+FMA or NEON.",
        "Wood-fired sourdough loaves need steam during the first fifteen minutes.",
    ];

    let mut vectors = vec![[0.0f32; 256]; corpus.len()];
    emb.embed_batch_into(&corpus, &mut vectors);

    for (idx, (doc, vec)) in corpus.iter().zip(vectors.iter()).enumerate() {
        conn.execute(
            "INSERT INTO docs (id, body, vec) VALUES (?1, ?2, ?3)",
            params![idx as i64 + 1, *doc, as_le_bytes(vec)],
        )?;
    }

    let q_vec = emb.embed(query);
    let mut stmt = conn.prepare("SELECT body, vec FROM docs")?;
    let mut scored: Vec<(f32, String)> = stmt
        .query_map([], |row| {
            let body: String = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            Ok((body, blob))
        })?
        .filter_map(Result::ok)
        .map(|(body, blob)| {
            let mut stored = [0.0f32; 256];
            for (dst, &chunk) in stored.iter_mut().zip(blob.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(chunk);
            }
            (cosine(&q_vec, &stored), body)
        })
        .collect();

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));

    println!("Query: {query}");
    for (rank, (score, doc)) in scored.iter().take(3).enumerate() {
        println!("{}. [{score:.4}] {doc}", rank + 1);
    }

    Ok(())
}
