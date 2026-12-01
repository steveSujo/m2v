use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs::File;
use std::io::Write;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_LOWERCASE, FLAG_WORDPIECE, MAGIC, VERSION_V1};
use m2v::{Embedder, OpenOptions};

thread_local! {
    #[allow(clippy::missing_const_for_thread_local)]
    static COUNT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCS.with(|c| c.get()) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn build_384_m2v() -> Vec<u8> {
    let dims = 384usize;
    let tokens = ["[UNK]", "rust", "orion", "embed", "##ding"];
    let vocab_size = tokens.len();
    let table_cap = (vocab_size * 2).next_power_of_two().max(4);
    let mut strings_blob = Vec::new();
    let mut slots = vec![
        VocabSlot {
            hash: 0,
            str_offset: 0,
            str_len: 0,
            token_id: 0,
        };
        table_cap
    ];
    let mask = table_cap - 1;
    for (token_id, &tok) in tokens.iter().enumerate() {
        let bytes = tok.as_bytes();
        let str_offset = strings_blob.len() as u32;
        strings_blob.extend_from_slice(bytes);
        let h = fnv1a_64(bytes);
        let mut idx = (h as usize) & mask;
        while slots[idx].hash != 0 {
            idx = (idx + 1) & mask;
        }
        slots[idx] = VocabSlot {
            hash: h,
            str_offset,
            str_len: bytes.len() as u16,
            token_id: token_id as u16,
        };
    }

    let vocab_offset = 64u64;
    let strings_offset = vocab_offset + (table_cap * size_of::<VocabSlot>()) as u64;
    let scales_offset = (strings_offset + strings_blob.len() as u64 + 3) & !3;
    let weights_offset = (scales_offset + (vocab_size * 4) as u64 + 31) & !31;
    let total_len = weights_offset as usize + vocab_size * dims;

    let mut buf = vec![0u8; total_len];
    for (i, slot) in slots.iter().enumerate() {
        let off = vocab_offset as usize + i * size_of::<VocabSlot>();
        buf[off..off + 8].copy_from_slice(&slot.hash.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&slot.str_offset.to_le_bytes());
        buf[off + 12..off + 14].copy_from_slice(&slot.str_len.to_le_bytes());
        buf[off + 14..off + 16].copy_from_slice(&slot.token_id.to_le_bytes());
    }
    buf[strings_offset as usize..strings_offset as usize + strings_blob.len()]
        .copy_from_slice(&strings_blob);

    for r in 0..vocab_size {
        let off = scales_offset as usize + r * 4;
        let scale = 0.01f32 * (r as f32 + 1.0);
        buf[off..off + 4].copy_from_slice(&scale.to_le_bytes());
        for d in 0..dims {
            let val = (((r * 31 + d * 17) % 120) as i8) - 60;
            buf[weights_offset as usize + r * dims + d] = val as u8;
        }
    }

    let header = Header {
        magic: MAGIC,
        version: VERSION_V1,
        flags: FLAG_LOWERCASE | FLAG_WORDPIECE,
        dims: dims as u32,
        vocab_size: vocab_size as u32,
        table_cap: table_cap as u32,
        unk_id: 0,
        checksum: 0,
        vocab_offset,
        strings_offset,
        scales_offset,
        weights_offset,
    };
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts((&header as *const Header).cast::<u8>(), size_of::<Header>())
    };
    buf[..64].copy_from_slice(hdr_bytes);
    buf
}

#[test]
fn concurrent_embed_into_bit_identical() {
    let data = build_384_m2v();
    let path = std::env::temp_dir().join("m2v_test_embed_concurrency.m2v");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
    }

    let emb = Arc::new(Embedder::<384>::open(&path, OpenOptions::default()).unwrap());
    let short_text = "Rust embedding orion";
    let long_text = "Rust embedding orion ".repeat(150);

    let mut expected_short = [0.0f32; 384];
    let mut expected_long = [0.0f32; 384];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ALLOCS.with(|c| c.set(true));
    let c1 = emb.embed_into(short_text, &mut expected_short);
    let c2 = emb.embed_into(&long_text, &mut expected_long);
    COUNT_ALLOCS.with(|c| c.set(false));

    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(c1, 4);
    assert_eq!(c2, 256);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let emb_cl = Arc::clone(&emb);
        let long_cl = long_text.clone();
        handles.push(std::thread::spawn(move || {
            let mut out_short = [0.0f32; 384];
            let mut out_long = [0.0f32; 384];

            COUNT_ALLOCS.with(|c| c.set(true));
            emb_cl.embed_into(short_text, &mut out_short);
            emb_cl.embed_into(&long_cl, &mut out_long);
            COUNT_ALLOCS.with(|c| c.set(false));

            (out_short, out_long)
        }));
    }

    for h in handles {
        let (out_short, out_long) = h.join().unwrap();
        for (a, b) in out_short.iter().zip(expected_short.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in out_long.iter().zip(expected_long.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0);

    let _ = std::fs::remove_file(&path);
}
