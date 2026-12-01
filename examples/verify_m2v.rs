use std::time::Instant;
use m2v::{Embedder, OpenOptions};

fn cosine(a: &[f32; 384], b: &[f32; 384]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: check_m2v <path>");
    let t0 = Instant::now();
    let emb = Embedder::<384>::open(
        &path,
        OpenOptions {
            verify_checksum: true,
            max_tokens: 256,
        },
    )
    .expect("open distilled .m2v");
    let open_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let a = emb.embed("rust systems programming language");
    let embed_us = t1.elapsed().as_micros();
    let b = emb.embed("compiler memory safety in rust");
    let c = emb.embed("fresh banana strawberry smoothie recipe");

    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!(
        "vocab={} open={}us embed={}us norm_a={:.6} cos(rust,compiler)={:.4} cos(rust,smoothie)={:.4}",
        emb.vocab_size(),
        open_us,
        embed_us,
        norm_a,
        cosine(&a, &b),
        cosine(&a, &c)
    );
}
