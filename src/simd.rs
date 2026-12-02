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
        for (i, o) in out.iter_mut().enumerate() {
            let c = unsafe { std::ptr::read_unaligned(cs_ptr.add(i)) };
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
        let scale = unsafe { std::ptr::read_unaligned(emb.row_scales.add(tid)) };
        let row = unsafe { std::slice::from_raw_parts(emb.weights.add(tid * D), D) };
        accumulate_row(out, row, scale);
        count += 1;
    });

    if count > 0 {
        finalize(out, emb.col_scales);
    }
    count
}

/// Scalar reference dot product for unit-normalized embeddings.
pub fn cosine_scalar<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..D {
        acc += a[i] * b[i];
    }
    acc
}

/// Computes cosine similarity (dot product for L2-normalized vectors) using SIMD dispatch.
///
/// # Examples
///
/// ```
/// let a = [1.0f32, 0.0, 0.0, 0.0];
/// let b = [0.0f32, 1.0, 0.0, 0.0];
/// assert!((m2v::cosine(&a, &a) - 1.0).abs() < 1e-6);
/// assert!(m2v::cosine(&a, &b).abs() < 1e-6);
/// ```
#[inline]
pub fn cosine<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: Feature detection confirmed AVX2 and FMA support; a and b have length D.
            return unsafe { cosine_avx2_fma(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is mandatory on aarch64; a and b have length D.
        return unsafe { cosine_neon(a, b) };
    }

    #[allow(unreachable_code)]
    cosine_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cosine_avx2_fma<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 8 <= D {
        // Safety: i + 8 <= D ensures valid 8-f32 unaligned reads from a and b.
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }

    let hi128 = _mm256_extractf128_ps(acc, 1);
    let lo128 = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let total = _mm_add_ss(sums, shuf2);
    let mut res = _mm_cvtss_f32(total);

    while i < D {
        res += a[i] * b[i];
        i += 1;
    }
    res
}

#[cfg(target_arch = "aarch64")]
unsafe fn cosine_neon<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    use std::arch::aarch64::*;

    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;

    while i + 4 <= D {
        // Safety: i + 4 <= D ensures valid 4-f32 reads from a and b.
        let va = unsafe { vld1q_f32(a.as_ptr().add(i)) };
        let vb = unsafe { vld1q_f32(b.as_ptr().add(i)) };
        acc = vfmaq_f32(acc, va, vb);
        i += 4;
    }

    let mut res = vaddvq_f32(acc);
    while i < D {
        res += a[i] * b[i];
        i += 1;
    }
    res
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_scalar_l2_guard_and_tail() {
        let mut out = [0.0f32; 4];
        let row: [i8; 4] = kani::any();
        let scale: f32 = kani::any();
        kani::assume(scale.is_finite() && scale.abs() <= 100.0);

        accumulate_row_scalar(&mut out, &row, scale);
        finalize::<4>(&mut out, None);

        for x in out {
            assert!(x.is_finite());
        }

        // Degenerate zero-scale / zero-norm case must not divide by zero or produce NaN.
        let mut zero_out = [0.0f32; 4];
        accumulate_row_scalar(&mut zero_out, &row, 0.0);
        finalize::<4>(&mut zero_out, None);
        for x in zero_out {
            assert!(x == 0.0);
        }
    }
}
