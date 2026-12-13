//! Exact RoPE forward rotation, inverse rotation, and composed relative shift.
//!
//! Supports both `RotateHalf` and `Interleaved` layouts as well as partial RoPE
//! (`rotary_dim <= head_dim`), leaving trailing `NOPE` dimensions untouched.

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
        assert!(rotary_dim <= head_dim && rotary_dim % 2 == 0);
        let half = rotary_dim / 2;
        let inv_freq = if let Some(custom) = custom_inv_freq {
            assert_eq!(custom.len(), half);
            custom.to_vec()
        } else {
            let mut v = Vec::with_capacity(half);
            let denom = rotary_dim as f64;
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
            }
            RopeLayout::Interleaved => {
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let i0 = 2 * k;
                    let x0 = src[i0];
                    let x1 = src[i0 + 1];
                    dst[i0] = x0 * cos_a - x1 * sin_a;
                    dst[i0 + 1] = x0 * sin_a + x1 * cos_a;
                }
            }
        }

        if self.rotary_dim < self.head_dim {
            dst[self.rotary_dim..].copy_from_slice(&src[self.rotary_dim..]);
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
                for k in 0..half {
                    let angle = pos * self.inv_freq[k];
                    let (sin_a, cos_a) = angle.sin_cos();
                    let i0 = 2 * k;
                    let x0 = vec[i0];
                    let x1 = vec[i0 + 1];
                    vec[i0] = x0 * cos_a - x1 * sin_a;
                    vec[i0 + 1] = x0 * sin_a + x1 * cos_a;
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
}
