use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs::File;
use std::io::Write;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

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

fn build_m2v(tokens: &[&str]) -> Vec<u8> {
    let dims = 4usize;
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
fn tokenize_each_zero_allocations() {
    let data = build_m2v(&["[UNK]", "play", "##ing", "rust"]);
    let path = std::env::temp_dir().join("m2v_test_zero_alloc_tok.m2v");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
    }

    let emb = Embedder::<4>::open(&path, OpenOptions::default()).unwrap();
    let long_input = "Playing Rust ".repeat(200);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ALLOCS.with(|c| c.set(true));

    let mut short_count = 0usize;
    emb.tokenize_each("Playing Rust!", |_| short_count += 1);

    let mut long_count = 0usize;
    emb.tokenize_each(&long_input, |_| long_count += 1);

    COUNT_ALLOCS.with(|c| c.set(false));

    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(short_count, 4);
    assert_eq!(long_count, 256);

    let _ = std::fs::remove_file(&path);
}
