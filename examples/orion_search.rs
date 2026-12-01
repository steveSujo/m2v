use std::env;
use std::process;

use m2v::{Embedder, OpenOptions};
use orion::database::VectorDatabase;
use orion::types::Vector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --example orion_search -- <model.m2v> [query]");
        process::exit(2);
    }

    let model_path = &args[1];
    let query = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("filtered hnsw vector search");

    let emb = Embedder::<256>::open(
        model_path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )?;

    let vdb_path = env::temp_dir().join("m2v_orion_search_example.vdb");
    let _ = std::fs::remove_file(&vdb_path);
    let mut db = VectorDatabase::open(&vdb_path, None)?;

    let corpus = [
        (1u64, "Filtered HNSW vector search in pure Rust with orion-vdb."),
        (2u64, "Zero-copy mmap embeddings keep cold starts under two milliseconds."),
        (3u64, "L2-normalized embeddings combine directly with cosine similarity."),
        (4u64, "Cold brew coffee extracts smoothly over twelve hours."),
    ];

    for &(id, text) in &corpus {
        let vec = emb.embed(text);
        db.upsert(id, Vector::new(vec.to_vec())?)?;
    }

    let q_vec = emb.embed(query);
    let hits = db.search_with_filter(&q_vec, 2, |id| id % 2 == 1)?;

    println!("Query (odd IDs only): {query}");
    for (rank, (id, dist)) in hits.iter().enumerate() {
        let text = corpus
            .iter()
            .find(|&&(cid, _)| cid == *id)
            .map(|&(_, t)| t)
            .unwrap_or("<missing>");
        println!("{}. id={id} score={dist:.4} | {text}", rank + 1);
    }

    drop(db);
    let _ = std::fs::remove_file(&vdb_path);
    Ok(())
}
