use crate::embedder::Embedder;

/// Scalar reference row accumulation: `out[i] += (row[i] as f32) * scale`.
pub fn accumulate_row_scalar(out: &mut [f32], row: &[i8], scale: f32) {
    debug_assert_eq!(out.len(), row.len());
    for (o, &w) in out.iter_mut().zip(row.iter()) {
        *o += (w as f32) * scale;
    }
}

/// Applies optional per-column scales and fused L2 normalization when `norm_sq > 1e-12`.
pub(crate) fn finalize<const D: usize>(out: &mut [f32; D], col_scales: Option<*const f32>) {
    if let Some(cs_ptr) = col_scales {
        // Safety: open() validated col_scales points to D f32 values.
        let cs = unsafe { std::slice::from_raw_parts(cs_ptr, D) };
        for (o, &c) in out.iter_mut().zip(cs.iter()) {
            *o *= c;
        }
    }

    let mut norm_sq = 0.0f32;
    for &x in out.iter() {
        norm_sq += x * x;
    }

    if norm_sq > 1e-12 {
        let inv_norm = norm_sq.sqrt().recip();
        for o in out.iter_mut() {
            *o *= inv_norm;
        }
    }
}

pub(crate) fn embed_into_impl<const D: usize>(
    emb: &Embedder<D>,
    text: &str,
    out: &mut [f32; D],
) -> usize {
    out.fill(0.0);
    let mut count = 0usize;

    crate::tokenizer::tokenize_each_impl(emb, text, |token_id| {
        let tid = token_id as usize;
        // Safety: open() validated every slot token_id < vocab_size, row_scales has vocab_size elements,
        // and weights has vocab_size * D elements.
        let scale = unsafe { *emb.row_scales.add(tid) };
        let row = unsafe { std::slice::from_raw_parts(emb.weights.add(tid * D), D) };
        accumulate_row_scalar(out, row, scale);
        count += 1;
    });

    if count > 0 {
        finalize(out, emb.col_scales);
    }
    count
}
