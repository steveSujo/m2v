use crate::embedder::Embedder;

/// Scalar reference row accumulation: `out[i] += (row[i] as f32) * scale`.
pub fn accumulate_row_scalar(out: &mut [f32], row: &[i8], scale: f32) {
    debug_assert_eq!(out.len(), row.len());
    for (o, &w) in out.iter_mut().zip(row.iter()) {
        *o += (w as f32) * scale;
    }
}

/// Dispatches row accumulation to AVX2+FMA on x86_64, NEON on aarch64, or scalar fallback.
#[inline]
pub fn accumulate_row(out: &mut [f32], row: &[i8], scale: f32) {
    debug_assert_eq!(out.len(), row.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: Feature detection confirmed AVX2 and FMA support; out.len() == row.len().
            unsafe { accumulate_row_avx2_fma(out, row, scale) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is mandatory on aarch64; out.len() == row.len().
        unsafe { accumulate_row_neon(out, row, scale) };
        return;
    }

    #[allow(unreachable_code)]
    accumulate_row_scalar(out, row, scale);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_row_avx2_fma(out: &mut [f32], row: &[i8], scale: f32) {
    use std::arch::x86_64::*;

    let len = out.len().min(row.len());
    let scale_vec = _mm256_set1_ps(scale);
    let mut i = 0usize;

    while i + 8 <= len {
        // Safety: i + 8 <= len ensures valid 8-byte read from row and 8-f32 read/write on out.
        let i8x8 = unsafe { _mm_loadl_epi64(row.as_ptr().add(i).cast::<__m128i>()) };
        let i32x8 = _mm256_cvtepi8_epi32(i8x8);
        let f32x8 = _mm256_cvtepi32_ps(i32x8);
        let acc = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        let res = _mm256_fmadd_ps(f32x8, scale_vec, acc);
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), res) };
        i += 8;
    }

    while i < len {
        out[i] += (row[i] as f32) * scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn accumulate_row_neon(out: &mut [f32], row: &[i8], scale: f32) {
    use std::arch::aarch64::*;

    let len = out.len().min(row.len());
    let mut i = 0usize;

    while i + 8 <= len {
        // Safety: i + 8 <= len ensures valid 8-byte read from row and 8-f32 read/write on out.
        let s8x8 = unsafe { vld1_s8(row.as_ptr().add(i)) };
        let s16x8 = vmovl_s8(s8x8);
        let s32_lo = vmovl_s16(vget_low_s16(s16x8));
        let s32_hi = vmovl_s16(vget_high_s16(s16x8));
        let f32_lo = vcvtq_f32_s32(s32_lo);
        let f32_hi = vcvtq_f32_s32(s32_hi);

        let acc_lo = unsafe { vld1q_f32(out.as_ptr().add(i)) };
        let acc_hi = unsafe { vld1q_f32(out.as_ptr().add(i + 4)) };
        let res_lo = vfmaq_n_f32(acc_lo, f32_lo, scale);
        let res_hi = vfmaq_n_f32(acc_hi, f32_hi, scale);

        unsafe {
            vst1q_f32(out.as_mut_ptr().add(i), res_lo);
            vst1q_f32(out.as_mut_ptr().add(i + 4), res_hi);
        }
        i += 8;
    }

    while i < len {
        out[i] += (row[i] as f32) * scale;
        i += 1;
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
        accumulate_row(out, row, scale);
        count += 1;
    });

    if count > 0 {
        finalize(out, emb.col_scales);
    }
    count
}
