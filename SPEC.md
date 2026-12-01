# `.m2v` v1 Binary Format Specification

`.m2v` v1 is a little-endian, single-file binary format designed for zero-copy `mmap` loading and 32-byte aligned SIMD inference in the `m2v` Rust runtime.

## Section Layout

```text
Offset 0x0000  Header (64 bytes)
vocab_offset   Open-Addressing Hash Table ([VocabSlot; table_cap], 16 B per slot)
strings_offset Contiguous UTF-8 Token Byte Blob
scales_offset  row_scales: [f32; vocab_size] + optional col_scales: [f32; dims]
weights_offset Weight Matrix ([i8; vocab_size * dims], 32-byte aligned)
```

## Header (`#[repr(C)]`, 64 bytes, `<8sHHIIIIIQQQQ`)

| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..8` | `magic` | `[u8; 8]` | `b"M2V_DATA"` |
| `8..10` | `version` | `u16` | Format version (`1`) |
| `10..12` | `flags` | `u16` | Bit 0: `HAS_COL_SCALES`, Bit 1: `LOWERCASE`, Bit 2: `WORDPIECE`, Bit 3: `SPLIT_CAMEL` |
| `12..16` | `dims` | `u32` | Embedding dimensions (e.g., `256` or `384`) |
| `16..20` | `vocab_size` | `u32` | Number of token rows (`vocab_size <= 65535` in v1) |
| `20..24` | `table_cap` | `u32` | Hash table capacity (power of 2, `table_cap > 0`, load factor <= 50%) |
| `24..28` | `unk_id` | `u32` | `[UNK]` token row index, or `0xFFFFFFFF` if absent |
| `28..32` | `checksum` | `u32` | IEEE CRC32 over bytes `[64..file_len]` |
| `32..40` | `vocab_offset` | `u64` | Byte offset to `[VocabSlot; table_cap]` |
| `40..48` | `strings_offset` | `u64` | Byte offset to UTF-8 string blob |
| `48..56` | `scales_offset` | `u64` | Byte offset to `row_scales` (4-byte aligned) |
| `56..64` | `weights_offset` | `u64` | Byte offset to `i8` weight matrix (32-byte aligned) |

Placing `checksum` before the four `u64` offsets eliminates `#[repr(C)]` struct padding so both Rust `#[repr(C)]` and Python `struct.pack("<8sHHIIIIIQQQQ", ...)` produce an exact 64-byte header.

## Vocab Hash Slot (`#[repr(C)]`, 16 bytes)

| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..8` | `hash` | `u64` | FNV-1a 64-bit hash of UTF-8 token bytes (`0` marks an empty slot) |
| `8..12` | `str_offset` | `u32` | Byte offset into `strings_offset` blob |
| `12..14` | `str_len` | `u16` | Byte length of token |
| `14..16` | `token_id` | `u16` | Row index into `row_scales` and `weights` (`vocab_size <= 65535`) |

## Invariants

1. `vocab_size <= 65535` so every valid row index fits in `VocabSlot::token_id: u16` (accommodates `blink-code-16M` at `62500` and `blink-8M` at `30000`).
2. `table_cap.is_power_of_two()` and at least one empty slot (`hash == 0`) exists so linear probing always terminates.
3. Every non-empty slot satisfies `str_offset + str_len <= strings_len` and `token_id < vocab_size`.
4. `weights_offset % 32 == 0` so 256-dim `i8` rows (`8 * 32` bytes) and 384-dim `i8` rows (`12 * 32` bytes) align cleanly to 32-byte AVX2 lanes.
5. `hash == 0` is reserved for empty slots; if FNV-1a produces `0`, map it to `1`.
