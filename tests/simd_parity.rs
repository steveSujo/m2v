use m2v::simd::{accumulate_row, accumulate_row_scalar};

fn lcg_i8(seed: &mut u64) -> i8 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*seed >> 24) as i8).clamp(-127, 127)
}

#[test]
fn simd_matches_scalar_reference() {
    let mut seed = 0x1234_5678_9abc_def0u64;

    // 1. Standard 384-dim (multiple of 8)
    {
        let mut out_simd = vec![0.0f32; 384];
        let mut out_scalar = vec![0.0f32; 384];
        for step in 0..32 {
            let row: Vec<i8> = (0..384).map(|_| lcg_i8(&mut seed)).collect();
            let scale = ((step as f32) - 10.0) * 0.00375;
            accumulate_row(&mut out_simd, &row, scale);
            accumulate_row_scalar(&mut out_scalar, &row, scale);
        }
        for (a, b) in out_simd.iter().zip(out_scalar.iter()) {
            assert!((a - b).abs() < 1e-5, "384-dim mismatch: {a} vs {b}");
        }
    }

    // 2. Non-multiple-of-8 (D = 12) exercises scalar remainder loop
    {
        let mut out_simd = vec![0.0f32; 12];
        let mut out_scalar = vec![0.0f32; 12];
        for step in 0..16 {
            let row: Vec<i8> = (0..12).map(|_| lcg_i8(&mut seed)).collect();
            let scale = ((step as f32) + 1.0) * 0.125;
            accumulate_row(&mut out_simd, &row, scale);
            accumulate_row_scalar(&mut out_scalar, &row, scale);
        }
        for (a, b) in out_simd.iter().zip(out_scalar.iter()) {
            assert!((a - b).abs() < 1e-5, "12-dim mismatch: {a} vs {b}");
        }
    }
}
