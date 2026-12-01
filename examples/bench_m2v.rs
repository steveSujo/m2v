use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use m2v::{Embedder, OpenOptions};

fn bench_ns<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(10) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| ".rough_docs/minilm-384.m2v".to_string());
    let file_bytes = std::fs::metadata(&path).expect("stat .m2v").len();

    let open_no_crc_ns = bench_ns(200, || {
        let e = Embedder::<256>::open(
            &path,
            OpenOptions {
                verify_checksum: false,
                max_tokens: 256,
            },
        )
        .unwrap();
        black_box(e.vocab_size());
    });

    let open_crc_ns = bench_ns(20, || {
        let e = Embedder::<256>::open(
            &path,
            OpenOptions {
                verify_checksum: true,
                max_tokens: 256,
            },
        )
        .unwrap();
        black_box(e.vocab_size());
    });

    let emb = Arc::new(
        Embedder::<256>::open(
            &path,
            OpenOptions {
                verify_checksum: false,
                max_tokens: 256,
            },
        )
        .unwrap(),
    );

    let short_text = "rust systems programming language";
    let medium_text = "zero allocation static embedding runtime backed by memory mapped weights and SIMD fused normalization for fast local vector search";
    let long_text = "rust vector database static embedding inference engine zero copy mmap alignment avx2 fma neon ".repeat(35);

    let mut out = [0.0f32; 256];
    let short_tokens = emb.embed_into(short_text, &mut out);
    let medium_tokens = emb.embed_into(medium_text, &mut out);
    let long_tokens = emb.embed_into(&long_text, &mut out);

    let tok_short_ns = bench_ns(50_000, || {
        let mut c = 0u32;
        emb.tokenize_each(black_box(short_text), |id| c = c.wrapping_add(id));
        black_box(c);
    });

    let tok_long_ns = bench_ns(5_000, || {
        let mut c = 0u32;
        emb.tokenize_each(black_box(&long_text), |id| c = c.wrapping_add(id));
        black_box(c);
    });

    let emb_short_ns = bench_ns(50_000, || {
        let n = emb.embed_into(black_box(short_text), black_box(&mut out));
        black_box(n);
    });

    let emb_medium_ns = bench_ns(20_000, || {
        let n = emb.embed_into(black_box(medium_text), black_box(&mut out));
        black_box(n);
    });

    let emb_long_ns = bench_ns(5_000, || {
        let n = emb.embed_into(black_box(&long_text), black_box(&mut out));
        black_box(n);
    });

    // 8-thread concurrent throughput on medium_text
    let threads = 8usize;
    let iters_per_thread = 50_000usize;
    let t_start = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let e = Arc::clone(&emb);
        handles.push(std::thread::spawn(move || {
            let mut buf = [0.0f32; 256];
            for _ in 0..iters_per_thread {
                let n = e.embed_into(black_box(medium_text), black_box(&mut buf));
                black_box(n);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let mt_elapsed_s = t_start.elapsed().as_secs_f64();
    let mt_total_ops = (threads * iters_per_thread) as f64;
    let mt_qps = mt_total_ops / mt_elapsed_s;

    println!("file_bytes={file_bytes}");
    println!("vocab_size={}", emb.vocab_size());
    println!("open_no_crc_us={:.2}", open_no_crc_ns / 1_000.0);
    println!("open_crc_us={:.2}", open_crc_ns / 1_000.0);
    println!("short_tokens={short_tokens}");
    println!("medium_tokens={medium_tokens}");
    println!("long_tokens={long_tokens}");
    println!("tok_short_ns={tok_short_ns:.1}");
    println!("tok_long_ns={tok_long_ns:.1}");
    println!("emb_short_ns={emb_short_ns:.1}");
    println!("emb_medium_ns={emb_medium_ns:.1}");
    println!("emb_long_ns={emb_long_ns:.1}");
    println!("mt_threads={threads}");
    println!("mt_total_ops={}", threads * iters_per_thread);
    println!("mt_elapsed_s={mt_elapsed_s:.4}");
    println!("mt_qps={mt_qps:.0}");
}
