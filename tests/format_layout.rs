use std::mem::{align_of, offset_of, size_of};

use m2v::format::{fnv1a_64, Header, VocabSlot, FLAG_HAS_COL_SCALES, FLAG_LOWERCASE, FLAG_WORDPIECE, MAGIC, VERSION_V1};

#[test]
fn header_and_slot_layout() {
    assert_eq!(MAGIC, *b"M2V_DATA");
    assert_eq!(VERSION_V1, 1);
    assert_eq!(FLAG_HAS_COL_SCALES, 1 << 0);
    assert_eq!(FLAG_LOWERCASE, 1 << 1);
    assert_eq!(FLAG_WORDPIECE, 1 << 2);

    assert_eq!(size_of::<Header>(), 64);
    assert_eq!(align_of::<Header>(), 8);
    assert_eq!(offset_of!(Header, checksum), 28);
    assert_eq!(offset_of!(Header, vocab_offset), 32);
    assert_eq!(offset_of!(Header, weights_offset), 56);

    assert_eq!(size_of::<VocabSlot>(), 16);
    assert_eq!(align_of::<VocabSlot>(), 8);

    // Known FNV-1a 64-bit vectors (non-zero)
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"hello"), 0xa430_d846_80aa_bd0b);
}
