//! Exact RoPE forward rotation, inverse rotation, and composed relative shift.
//!
//! Supports `RotateHalf`, `Interleaved`, and `ProportionalHalf` (Gemma 4 proportional RoPE)
//! layouts as well as partial RoPE (`rotary_dim <= head_dim`), leaving `NOPE` dimensions untouched.

use crate::config::RopeLayout;

/// Precomputed inverse RoPE frequencies for one model geometry.
#[derive(Clone, Debug)]
pub struct RopeTable {
    head_dim: usize,
    rotary_dim: usize,
    layout: RopeLayout,
    inv_freq: Vec<f32>,
}

impl RopeTable {
    /// Constructs standard RoPE inverse frequencies `theta^(-2k / rotary_dim) / scale`.
    pub fn new(
        head_dim: usize,
        rotary_dim: usize,
        layout: RopeLayout,
        theta: f32,
        scale: f32,
        custom_inv_freq: Option<&[f32]>,
    ) -> Self {
        assert!(rotary_dim <= head_dim && rotary_dim.is_multiple_of(2));
        let half = rotary_dim / 2;
        let inv_freq = if let Some(custom) = custom_inv_freq {
            assert_eq!(custom.len(), half);
            custom.to_vec()
        } else {
            let mut v = Vec::with_capacity(half);
            let denom = match layout {
                RopeLayout::ProportionalHalf => head_dim as f64,
                RopeLayout::RotateHalf | RopeLayout::Interleaved => rotary_dim as f64,
            };
            let theta64 = f64::from(theta);
            let scale64 = f64::from(scale);
            for k in 0..half {
                let exp = (2 * k) as f64 / denom;
                v.push((1.0 / (theta64.powf(exp) * scale64)) as f32);
            }
            v
        };
        Self {
            head_dim,
            rotary_dim,
            layout,
            inv_freq,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    pub fn layout(&self) -> RopeLayout {
        self.layout
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Precomputes `(sin(pos * inv_freq[k]), cos(pos * inv_freq[k]))` into `sin_out` / `cos_out`.
    #[inline]
    pub fn fill_sin_cos(&self, pos: f32, sin_out: &mut [f32], cos_out: &mut [f32]) {
        let half = self.rotary_dim / 2;
        debug_assert!(sin_out.len() >= half && cos_out.len() >= half);
        if pos == 0.0 {
            sin_out[..half].fill(0.0);
            cos_out[..half].fill(1.0);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if pos.abs() <= 65_536.0 && *ROPE_AVX512 {
            unsafe {
                fill_sin_cos_avx512(pos, &self.inv_freq[..half], &mut sin_out[..half], &mut cos_out[..half]);
            }
            return;
        }
        for k in 0..half {
            let (s, c) = (pos * self.inv_freq[k]).sin_cos();
            sin_out[k] = s;
            cos_out[k] = c;
        }
    }

    /// Rotates `src` into `dst` using precomputed `sin_a` / `cos_a` arrays of length `rotary_dim / 2`.
    #[inline]
    pub fn rotate_with_sc(&self, src: &[f32], dst: &mut [f32], sin_a: &[f32], cos_a: &[f32]) {
        debug_assert_eq!(src.len(), self.head_dim);
        debug_assert_eq!(dst.len(), self.head_dim);
        let half = self.rotary_dim / 2;
        match self.layout {
            RopeLayout::RotateHalf => {
                let (dst_lo, dst_rest) = dst.split_at_mut(half);
                rotate_split_pairs(
                    &src[..half],
                    &src[half..self.rotary_dim],
                    dst_lo,
                    &mut dst_rest[..half],
                    &sin_a[..half],
                    &cos_a[..half],
                );
                if self.rotary_dim < self.head_dim {
                    dst[self.rotary_dim..].copy_from_slice(&src[self.rotary_dim..]);
                }
            }
            RopeLayout::Interleaved => {
                for k in 0..half {
                    let s = sin_a[k];
                    let c = cos_a[k];
                    let i0 = 2 * k;
                    let x0 = src[i0];
                    let x1 = src[i0 + 1];
                    dst[i0] = x0 * c - x1 * s;
                    dst[i0 + 1] = x0 * s + x1 * c;
                }
                if self.rotary_dim < self.head_dim {
                    dst[self.rotary_dim..].copy_from_slice(&src[self.rotary_dim..]);
                }
            }
            RopeLayout::ProportionalHalf => {
                let half_head = self.head_dim / 2;
                let (dst_lo_all, dst_hi_all) = dst.split_at_mut(half_head);
                rotate_split_pairs(
                    &src[..half],
                    &src[half_head..half_head + half],
                    &mut dst_lo_all[..half],
                    &mut dst_hi_all[..half],
                    &sin_a[..half],
                    &cos_a[..half],
                );
                if half < half_head {
                    dst[half..half_head].copy_from_slice(&src[half..half_head]);
                }
                let hi_tail = half_head + half;
                if hi_tail < self.head_dim {
                    dst[hi_tail..].copy_from_slice(&src[hi_tail..]);
                }
            }
        }
    }

    /// Rotates `src` by `pos` (in-place or into `dst`).
    /// Forward rotation uses `angle = +pos * inv_freq[k]`.
    /// Exact inverse rotation uses `pos = -stored_pos`.
    /// Composed shift from `x_stored` to `x_frame` uses `pos = x_frame - x_stored`.
    pub fn rotate(&self, src: &[f32], dst: &mut [f32], pos: f32) {
        debug_assert_eq!(src.len(), self.head_dim);
        debug_assert_eq!(dst.len(), self.head_dim);

        let half = self.rotary_dim / 2;
        match self.layout {
            RopeLayout::RotateHalf => {
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let lo = src[k];
                    let hi = src[k + half];
                    dst[k] = lo * cos_a - hi * sin_a;
                    dst[k + half] = hi * cos_a + lo * sin_a;
                }
                if self.rotary_dim < self.head_dim {
                    dst[self.rotary_dim..].copy_from_slice(&src[self.rotary_dim..]);
                }
            }
            RopeLayout::Interleaved => {
                for (k, &inv_f) in self.inv_freq.iter().enumerate().take(half) {
                    let angle = pos * inv_f;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let i0 = 2 * k;
                    let x0 = src[i0];
                    let x1 = src[i0 + 1];
                    dst[i0] = x0 * cos_a - x1 * sin_a;
                    dst[i0 + 1] = x0 * sin_a + x1 * cos_a;
                }
                if self.rotary_dim < self.head_dim {
                    dst[self.rotary_dim..].copy_from_slice(&src[self.rotary_dim..]);
                }
            }
            RopeLayout::ProportionalHalf => {
                let half_head = self.head_dim / 2;
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let lo = src[k];
                    let hi = src[k + half_head];
                    dst[k] = lo * cos_a - hi * sin_a;
                    dst[k + half_head] = hi * cos_a + lo * sin_a;
                }
                if half < half_head {
                    dst[half..half_head].copy_from_slice(&src[half..half_head]);
                }
                let hi_tail = half_head + half;
                if hi_tail < self.head_dim {
                    dst[hi_tail..].copy_from_slice(&src[hi_tail..]);
                }
            }
        }
    }

    /// Rotates a key vector in place by `pos`.
    pub fn rotate_in_place(&self, vec: &mut [f32], pos: f32) {
        debug_assert_eq!(vec.len(), self.head_dim);
        let half = self.rotary_dim / 2;
        match self.layout {
            RopeLayout::RotateHalf => {
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let lo = vec[k];
                    let hi = vec[k + half];
                    vec[k] = lo * cos_a - hi * sin_a;
                    vec[k + half] = hi * cos_a + lo * sin_a;
                }
            }
            RopeLayout::Interleaved => {
                for (k, &inv_f) in self.inv_freq.iter().enumerate().take(half) {
                    let angle = pos * inv_f;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let i0 = 2 * k;
                    let x0 = vec[i0];
                    let x1 = vec[i0 + 1];
                    vec[i0] = x0 * cos_a - x1 * sin_a;
                    vec[i0 + 1] = x0 * sin_a + x1 * cos_a;
                }
            }
            RopeLayout::ProportionalHalf => {
                let half_head = self.head_dim / 2;
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let lo = vec[k];
                    let hi = vec[k + half_head];
                    vec[k] = lo * cos_a - hi * sin_a;
                    vec[k + half_head] = hi * cos_a + lo * sin_a;
                }
            }
        }
    }

    /// Exact inverse rotation from `stored_pos` back to pre-RoPE position 0.
    #[inline]
    pub fn inverse_rotate(&self, k_post: &[f32], k_pre: &mut [f32], stored_pos: f32) {
        self.rotate(k_post, k_pre, -stored_pos);
    }

    /// Composed shift `R(target_pos - stored_pos)` directly on an already-rotated key.
    #[inline]
    pub fn shift_rotate(&self, k_stored: &[f32], k_frame: &mut [f32], stored_pos: f32, target_pos: f32) {
        self.rotate(k_stored, k_frame, target_pos - stored_pos);
    }
}

#[cfg(target_arch = "x86_64")]
static ROPE_AVX512: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::is_x86_feature_detected!("avx512f"));

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fill_sin_cos_avx512(
    pos: f32,
    inv_freq: &[f32],
    sin_out: &mut [f32],
    cos_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = inv_freq.len();
    let v_pos = _mm512_set1_ps(pos);
    let v_two_over_pi = _mm512_set1_ps(std::f32::consts::FRAC_2_PI);
    // 3-part Cody-Waite pi/2 reduction constants for < 2e-7 accuracy across |x| <= 65536.
    let v_pio2_1 = _mm512_set1_ps(1.5703125_f32);
    let v_pio2_2 = _mm512_set1_ps(4.837_513e-4_f32);
    let v_pio2_3 = _mm512_set1_ps(7.549_79e-8_f32);

    // Cephes minimax polynomials on [-pi/4, pi/4].
    let v_s1 = _mm512_set1_ps(-1.666_665_5e-1_f32);
    let v_s2 = _mm512_set1_ps(8.332_161e-3_f32);
    let v_s3 = _mm512_set1_ps(-1.951_529_6e-4_f32);

    let v_c0 = _mm512_set1_ps(1.0_f32);
    let v_c1 = _mm512_set1_ps(-0.5_f32);
    let v_c2 = _mm512_set1_ps(4.166_664_6e-2_f32);
    let v_c3 = _mm512_set1_ps(-1.388_731_6e-3_f32);
    let v_c4 = _mm512_set1_ps(2.443_315_7e-5_f32);

    let v_sign_bit = _mm512_set1_epi32(i32::MIN);
    let v_one_i = _mm512_set1_epi32(1);
    let v_two_i = _mm512_set1_epi32(2);
    let v_zero_i = _mm512_setzero_si512();

    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_mul_ps(v_pos, unsafe { _mm512_loadu_ps(inv_freq.as_ptr().add(i)) });
        let qf = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, v_two_over_pi));
        let qi = _mm512_cvtps_epi32(qf);

        let r = _mm512_fnmadd_ps(qf, v_pio2_1, x);
        let r = _mm512_fnmadd_ps(qf, v_pio2_2, r);
        let r = _mm512_fnmadd_ps(qf, v_pio2_3, r);
        let r2 = _mm512_mul_ps(r, r);

        // sin_p(r) = r + r * r^2 * (s1 + r^2 * (s2 + r^2 * s3))
        let sp = _mm512_fmadd_ps(r2, v_s3, v_s2);
        let sp = _mm512_fmadd_ps(r2, sp, v_s1);
        let sp = _mm512_fmadd_ps(_mm512_mul_ps(r, r2), sp, r);

        // cos_p(r) = 1 + r^2 * (c1 + r^2 * (c2 + r^2 * (c3 + r^2 * c4)))
        let cp = _mm512_fmadd_ps(r2, v_c4, v_c3);
        let cp = _mm512_fmadd_ps(r2, cp, v_c2);
        let cp = _mm512_fmadd_ps(r2, cp, v_c1);
        let cp = _mm512_fmadd_ps(r2, cp, v_c0);

        // Quadrant selection:
        // q & 1 == 1 swaps sin_p / cos_p
        let swap_mask = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qi, v_one_i), v_zero_i);
        let sin_mag = _mm512_mask_blend_ps(swap_mask, sp, cp);
        let cos_mag = _mm512_mask_blend_ps(swap_mask, cp, sp);

        // sin sign flipped when (q & 2) != 0
        let sin_neg = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qi, v_two_i), v_zero_i);
        // cos sign flipped when ((q + 1) & 2) != 0
        let cos_neg = _mm512_cmpneq_epi32_mask(
            _mm512_and_si512(_mm512_add_epi32(qi, v_one_i), v_two_i),
            v_zero_i,
        );

        let sin_res = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
            _mm512_castps_si512(sin_mag),
            sin_neg,
            _mm512_castps_si512(sin_mag),
            v_sign_bit,
        ));
        let cos_res = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
            _mm512_castps_si512(cos_mag),
            cos_neg,
            _mm512_castps_si512(cos_mag),
            v_sign_bit,
        ));

        unsafe {
            _mm512_storeu_ps(sin_out.as_mut_ptr().add(i), sin_res);
            _mm512_storeu_ps(cos_out.as_mut_ptr().add(i), cos_res);
        }
        i += 16;
    }
    while i < n {
        let (s, c) = (pos * inv_freq[i]).sin_cos();
        sin_out[i] = s;
        cos_out[i] = c;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rotate_split_pairs_avx512(
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    sin_a: &[f32],
    cos_a: &[f32],
) {
    use std::arch::x86_64::*;
    let n = src_lo.len();
    let mut k = 0usize;
    while k + 16 <= n {
        let lo = unsafe { _mm512_loadu_ps(src_lo.as_ptr().add(k)) };
        let hi = unsafe { _mm512_loadu_ps(src_hi.as_ptr().add(k)) };
        let s = unsafe { _mm512_loadu_ps(sin_a.as_ptr().add(k)) };
        let c = unsafe { _mm512_loadu_ps(cos_a.as_ptr().add(k)) };
        let out_lo = _mm512_fnmadd_ps(hi, s, _mm512_mul_ps(lo, c));
        let out_hi = _mm512_fmadd_ps(lo, s, _mm512_mul_ps(hi, c));
        unsafe {
            _mm512_storeu_ps(dst_lo.as_mut_ptr().add(k), out_lo);
            _mm512_storeu_ps(dst_hi.as_mut_ptr().add(k), out_hi);
        }
        k += 16;
    }
    while k < n {
        let s = sin_a[k];
        let c = cos_a[k];
        let lo = src_lo[k];
        let hi = src_hi[k];
        dst_lo[k] = lo * c - hi * s;
        dst_hi[k] = hi * c + lo * s;
        k += 1;
    }
}

#[inline]
fn rotate_split_pairs(
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    sin_a: &[f32],
    cos_a: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    if *ROPE_AVX512 && src_lo.len() >= 16 {
        unsafe {
            rotate_split_pairs_avx512(src_lo, src_hi, dst_lo, dst_hi, sin_a, cos_a);
        }
        return;
    }
    for k in 0..src_lo.len() {
        let s = sin_a[k];
        let c = cos_a[k];
        let lo = src_lo[k];
        let hi = src_hi[k];
        dst_lo[k] = lo * c - hi * s;
        dst_hi[k] = hi * c + lo * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "mismatch at dim {i}: {x} vs {y} (diff {})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn roundtrip_and_composition_rotate_half_partial() {
        let rope = RopeTable::new(16, 12, RopeLayout::RotateHalf, 1_000_000.0, 1.0, None);
        let orig: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let mut post = vec![0.0; 16];
        let mut recovered = vec![0.0; 16];
        let mut shifted = vec![0.0; 16];
        let mut direct = vec![0.0; 16];

        rope.rotate(&orig, &mut post, 42_137.0);
        // NOPE tail [12..16] must be untouched.
        assert_eq!(&orig[12..], &post[12..]);

        rope.inverse_rotate(&post, &mut recovered, 42_137.0);
        assert_close(&orig, &recovered, 1e-4);

        // Composed shift R(812.5 - 42137) * R(42137) == R(812.5).
        rope.shift_rotate(&post, &mut shifted, 42_137.0, 812.5);
        rope.rotate(&orig, &mut direct, 812.5);
        assert_close(&shifted, &direct, 1e-4);
    }

    #[test]
    fn roundtrip_interleaved() {
        let rope = RopeTable::new(8, 8, RopeLayout::Interleaved, 500_000.0, 1.0, None);
        let orig = vec![0.5, -1.2, 0.7, 2.1, -0.3, 0.9, 1.4, -0.8];
        let mut post = vec![0.0; 8];
        let mut back = vec![0.0; 8];

        rope.rotate(&orig, &mut post, 131_072.0);
        rope.inverse_rotate(&post, &mut back, 131_072.0);
        assert_close(&orig, &back, 1e-4);
    }

    #[test]
    fn roundtrip_and_nope_bands_proportional_half() {
        // Gemma 4 global geometry: head_dim=512, rotary_dim=128 (factor=0.25), theta=1e6.
        let rope = RopeTable::new(
            512,
            128,
            RopeLayout::ProportionalHalf,
            1_000_000.0,
            1.0,
            None,
        );
        let orig: Vec<f32> = (0..512).map(|i| (i as f32 * 0.037).sin()).collect();
        let mut post = vec![0.0; 512];
        let mut back = vec![0.0; 512];
        let mut sc_post = vec![0.0; 512];
        let mut sin_a = vec![0.0; 64];
        let mut cos_a = vec![0.0; 64];

        rope.rotate(&orig, &mut post, 9_431.0);
        // NOPE bands [64..256] and [320..512] must be untouched.
        assert_eq!(&orig[64..256], &post[64..256]);
        assert_eq!(&orig[320..512], &post[320..512]);
        // Frequency uses head_dim=512 denominator: inv_freq[1] = 1e6^(-2/512).
        let expected_f1 = (1.0 / 1_000_000.0_f64.powf(2.0 / 512.0)) as f32;
        assert!((rope.inv_freq()[1] - expected_f1).abs() < 1e-6);

        rope.fill_sin_cos(9_431.0, &mut sin_a, &mut cos_a);
        rope.rotate_with_sc(&orig, &mut sc_post, &sin_a, &cos_a);
        assert_close(&post, &sc_post, 1e-6);

        rope.inverse_rotate(&post, &mut back, 9_431.0);
        assert_close(&orig, &back, 1e-4);
    }

    #[test]
    fn fill_sin_cos_simd_matches_libm_within_2e6() {
        let rope = RopeTable::new(256, 64, RopeLayout::RotateHalf, 10_000_000.0, 1.0, None);
        let half = 32usize;
        let mut s = vec![0.0_f32; half];
        let mut c = vec![0.0_f32; half];
        for pos in [-42_317.5_f32, -1000.25, -1.0, 0.0, 1.0, 384.75, 4096.125, 65_000.0] {
            rope.fill_sin_cos(pos, &mut s, &mut c);
            for k in 0..half {
                let (ref_s, ref_c) = (pos * rope.inv_freq()[k]).sin_cos();
                assert!(
                    (s[k] - ref_s).abs() < 2e-6 && (c[k] - ref_c).abs() < 2e-6,
                    "pos={pos} k={k}: got=({},{}) ref=({ref_s},{ref_c})",
                    s[k],
                    c[k]
                );
            }
        }
    }
}
