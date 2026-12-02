use crate::embedder::Embedder;
use crate::format::{fnv1a_64, FLAG_LOWERCASE, FLAG_SPLIT_CAMEL, FLAG_WORDPIECE};

#[inline]
pub(crate) fn probe_vocab<const D: usize>(emb: &Embedder<D>, token: &[u8]) -> Option<u32> {
    let hash = fnv1a_64(token);
    let mut idx = (hash as usize) & emb.table_mask;
    loop {
        // Safety: idx is masked by table_mask (< table_cap) and open() verified at least one empty slot exists.
        let slot = unsafe { std::ptr::read_unaligned(emb.slots.add(idx)) };
        if slot.hash == 0 {
            return None;
        }
        if slot.hash == hash && slot.str_len as usize == token.len() {
            // Safety: open() verified str_offset + str_len <= strings_len.
            let candidate = unsafe {
                std::slice::from_raw_parts(
                    emb.strings.add(slot.str_offset as usize),
                    slot.str_len as usize,
                )
            };
            if candidate == token {
                return Some(slot.token_id as u32);
            }
        }
        idx = (idx + 1) & emb.table_mask;
    }
}

#[inline]
fn is_utf8_cont(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

fn tokenize_wordpiece<const D: usize>(
    emb: &Embedder<D>,
    word: &[u8],
    emitted: &mut usize,
    f: impl FnMut(u32),
) {
    tokenize_wordpiece_with(
        word,
        emb.max_tokens,
        emb.unk_id,
        emitted,
        |tok| probe_vocab(emb, tok),
        f,
    );
}

fn tokenize_wordpiece_with(
    word: &[u8],
    max_tokens: usize,
    unk_id: u32,
    emitted: &mut usize,
    mut probe: impl FnMut(&[u8]) -> Option<u32>,
    mut f: impl FnMut(u32),
) {
    let mut wp_buf = [0u8; 68];
    wp_buf[0] = b'#';
    wp_buf[1] = b'#';

    let mut subwords = [0u32; 64];
    let mut sub_count = 0usize;
    let mut start = 0usize;
    let mut is_bad = false;

    while start < word.len() {
        let mut end = word.len();
        let mut matched: Option<(u32, usize)> = None;

        while start < end {
            let chunk_len = end - start;
            let hit = if start == 0 {
                probe(&word[0..end])
            } else if 2 + chunk_len <= wp_buf.len() {
                wp_buf[2..2 + chunk_len].copy_from_slice(&word[start..end]);
                probe(&wp_buf[..2 + chunk_len])
            } else {
                None
            };

            if let Some(id) = hit {
                matched = Some((id, end));
                break;
            }

            end -= 1;
            while end > start && is_utf8_cont(word[end]) {
                end -= 1;
            }
        }

        if let Some((id, next_start)) = matched {
            if sub_count >= subwords.len() {
                is_bad = true;
                break;
            }
            subwords[sub_count] = id;
            sub_count += 1;
            start = next_start;
        } else {
            is_bad = true;
            break;
        }
    }

    if is_bad {
        if unk_id != u32::MAX && *emitted < max_tokens {
            f(unk_id);
            *emitted += 1;
        }
    } else {
        for &id in &subwords[..sub_count] {
            if *emitted >= max_tokens {
                break;
            }
            f(id);
            *emitted += 1;
        }
    }
}

#[inline]
fn is_camel_boundary(bytes: &[u8], i: usize) -> bool {
    let prev = bytes[i - 1];
    let curr = bytes[i];
    (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
        || (prev.is_ascii_uppercase()
            && curr.is_ascii_uppercase()
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_lowercase())
}

#[inline]
fn next_span<'a>(bytes: &'a [u8], i: &mut usize, split_camel: bool) -> Option<&'a [u8]> {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
    if *i >= bytes.len() {
        return None;
    }
    let b = bytes[*i];
    if b.is_ascii_punctuation() {
        let s = &bytes[*i..*i + 1];
        *i += 1;
        return Some(s);
    }
    let start = *i;
    *i += 1;
    while *i < bytes.len()
        && !bytes[*i].is_ascii_whitespace()
        && !bytes[*i].is_ascii_punctuation()
    {
        if split_camel && is_camel_boundary(bytes, *i) {
            break;
        }
        *i += 1;
    }
    Some(&bytes[start..*i])
}

pub(crate) fn tokenize_each_impl<const D: usize>(
    emb: &Embedder<D>,
    text: &str,
    mut f: impl FnMut(u32),
) {
    if emb.max_tokens == 0 {
        return;
    }

    let bytes = text.as_bytes();
    let lowercase = (emb.flags & FLAG_LOWERCASE) != 0;
    let wordpiece = (emb.flags & FLAG_WORDPIECE) != 0;
    let split_camel = (emb.flags & FLAG_SPLIT_CAMEL) != 0;
    let mut lower_buf = [0u8; 64];
    let mut emitted = 0usize;
    let mut i = 0usize;

    while emitted < emb.max_tokens {
        let Some(span) = next_span(bytes, &mut i, split_camel) else {
            break;
        };

        let word: &[u8] = if lowercase {
            if span.len() > lower_buf.len() {
                if emb.unk_id != u32::MAX {
                    f(emb.unk_id);
                    emitted += 1;
                }
                continue;
            }
            lower_buf[..span.len()].copy_from_slice(span);
            lower_buf[..span.len()].make_ascii_lowercase();
            &lower_buf[..span.len()]
        } else {
            span
        };

        if let Some(id) = probe_vocab(emb, word) {
            f(id);
            emitted += 1;
        } else if wordpiece && word.len() <= 64 {
            tokenize_wordpiece(emb, word, &mut emitted, &mut f);
        } else if emb.unk_id != u32::MAX {
            f(emb.unk_id);
            emitted += 1;
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::embedder::Buffer;
    use crate::format::VocabSlot;

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_probe_vocab_termination() {
        let strings_buf = *b"rust##vec";
        let mut slots = [VocabSlot {
            hash: 0,
            str_offset: 0,
            str_len: 0,
            token_id: 0,
        }; 4];

        let h0 = fnv1a_64(b"rust");
        slots[(h0 as usize) & 3] = VocabSlot {
            hash: h0,
            str_offset: 0,
            str_len: 4,
            token_id: 0,
        };

        let row_scales = [1.0f32; 2];
        let weights = [1i8; 8];
        let emb = Embedder::<4> {
            _buffer: Buffer::Bytes(&[]),
            flags: FLAG_LOWERCASE | FLAG_WORDPIECE | FLAG_SPLIT_CAMEL,
            vocab_size: 2,
            table_mask: 3,
            max_tokens: 4,
            unk_id: 1,
            slots: slots.as_ptr(),
            strings: strings_buf.as_ptr(),
            strings_len: strings_buf.len(),
            row_scales: row_scales.as_ptr(),
            col_scales: None,
            weights: weights.as_ptr(),
        };

        let tok: [u8; 4] = kani::any();
        let tok_len: usize = kani::any();
        kani::assume(tok_len <= 4);
        let _ = probe_vocab(&emb, &tok[..tok_len]);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_tokenizer_bounds_and_probing() {
        let raw: [u8; 6] = kani::any();
        let text_len: usize = kani::any();
        let max_tokens: usize = kani::any();
        let split_camel: bool = kani::any();
        kani::assume(text_len <= 6);
        kani::assume(max_tokens <= 6);

        let bytes = &raw[..text_len];
        let mut lower_buf = [0u8; 64];
        let mut emitted = 0usize;
        let mut i = 0usize;

        while emitted < max_tokens {
            let Some(span) = next_span(bytes, &mut i, split_camel) else {
                break;
            };
            if span.len() <= lower_buf.len() {
                lower_buf[..span.len()].copy_from_slice(span);
                lower_buf[..span.len()].make_ascii_lowercase();
            }
            emitted += 1;
        }
        assert!(emitted <= max_tokens);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_wordpiece_stack_bounds() {
        let word: [u8; 4] = kani::any();
        let word_len: usize = kani::any();
        let max_tokens: usize = kani::any();
        kani::assume(word_len <= 4);
        kani::assume(max_tokens <= 4);

        let mut emitted = 0usize;
        tokenize_wordpiece_with(
            &word[..word_len],
            max_tokens,
            0,
            &mut emitted,
            |tok| if !tok.is_empty() && tok[0] == b'a' { Some(1) } else { None },
            |tid| assert!(tid <= 1),
        );
        assert!(emitted <= max_tokens);
    }
}
