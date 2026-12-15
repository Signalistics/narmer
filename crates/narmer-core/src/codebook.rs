//! Online spherical topic codebook built directly from the model's pre-RoPE keys.
//!
//! Tracks distinct topic clusters so the field merger separates cross-topic wells
//! and protects wells near the conversation's active focus while stale topics coarsen first.

/// Fixed-budget online spherical codebook for one `(layer, kv_head)`.
#[derive(Clone, Debug)]
pub struct TopicCodebook {
    dim: usize,
    capacity: usize,
    ema_alpha: f32,
    /// Unit-normalized centroids flattened `[count * dim]`.
    centroids: Vec<f32>,
    /// Number of populated centroids (`<= capacity`).
    count: usize,
    /// Last step each topic was touched or attended.
    last_active: Vec<u64>,
    /// Exponential moving activity weight for focus detection.
    focus_ema: Vec<f32>,
}

impl TopicCodebook {
    pub fn new(dim: usize, capacity: usize, ema_alpha: f32) -> Self {
        let cap = capacity.max(1);
        Self {
            dim,
            capacity: cap,
            ema_alpha: ema_alpha.clamp(0.01, 0.5),
            centroids: Vec::with_capacity(cap * dim),
            count: 0,
            last_active: Vec::with_capacity(cap),
            focus_ema: Vec::with_capacity(cap),
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Assigns `k_pre` to a topic ID, creating a new centroid when under capacity
    /// and similarity is low, or updating the best-matching centroid via EMA.
    pub fn assign_and_update(&mut self, k_pre: &[f32], step: u64) -> u16 {
        debug_assert_eq!(k_pre.len(), self.dim);
        let norm = l2_norm(k_pre);
        if norm <= 1e-8 {
            return 0;
        }
        let inv_norm = 1.0 / norm;
        let mut unit = vec![0.0_f32; self.dim];
        for d in 0..self.dim {
            unit[d] = k_pre[d] * inv_norm;
        }
        self.assign_and_update_unit(&unit, norm, step)
    }

    /// Assigns a pre-normalized unit key `k_unit` (with original L2 norm `k_norm`) to a topic ID.
    pub fn assign_and_update_unit(&mut self, k_unit: &[f32], k_norm: f32, step: u64) -> u16 {
        debug_assert_eq!(k_unit.len(), self.dim);
        if k_norm <= 1e-8 {
            return 0;
        }

        let mut best_id = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        let mut c = 0usize;
        while c + 4 <= self.count {
            let base = c * self.dim;
            let sims = dot_slab_4rows(
                k_unit,
                &self.centroids[base..base + 4 * self.dim],
                self.dim,
            );
            for (k, &dot) in sims.iter().enumerate() {
                if dot > best_sim {
                    best_sim = dot;
                    best_id = c + k;
                }
            }
            c += 4;
        }
        while c < self.count {
            let base = c * self.dim;
            let dot = dot_slice(&self.centroids[base..base + self.dim], k_unit);
            if dot > best_sim {
                best_sim = dot;
                best_id = c;
            }
            c += 1;
        }

        // Seed a new cluster while under budget if the incoming key is sufficiently novel.
        if self.count == 0 || (self.count < self.capacity && best_sim < 0.72) {
            let id = self.count;
            let start = self.centroids.len();
            self.centroids.resize(start + self.dim, 0.0);
            self.centroids[start..start + self.dim].copy_from_slice(k_unit);
            self.last_active.push(step);
            self.focus_ema.push(1.0);
            self.count += 1;
            return id as u16;
        }

        // If full and very novel, recycle the stalest topic centroid.
        if best_sim < 0.35 && self.count == self.capacity {
            let stalest = self
                .last_active
                .iter()
                .enumerate()
                .min_by_key(|&(_, &t)| t)
                .map(|(i, _)| i)
                .unwrap_or(best_id);
            let base = stalest * self.dim;
            self.centroids[base..base + self.dim].copy_from_slice(k_unit);
            self.last_active[stalest] = step;
            self.focus_ema[stalest] = 1.0;
            return stalest as u16;
        }

        // EMA update + re-normalize matched centroid.
        let base = best_id * self.dim;
        let a = self.ema_alpha;
        let one_minus_a = 1.0 - a;
        let mut sq_sum = 0.0_f32;
        for (c, &ku) in self.centroids[base..base + self.dim].iter_mut().zip(k_unit.iter()) {
            let v = one_minus_a * *c + a * ku;
            *c = v;
            sq_sum += v * v;
        }
        let c_norm = sq_sum.sqrt();
        if c_norm > 1e-8 {
            let inv_c = 1.0 / c_norm;
            for c in &mut self.centroids[base..base + self.dim] {
                *c *= inv_c;
            }
        }
        self.last_active[best_id] = step;
        self.focus_ema[best_id] = 0.9 * self.focus_ema[best_id] + 0.1;
        best_id as u16
    }

    /// Boosts topic focus when attention reads a well belonging to `topic_id`.
    pub fn record_focus(&mut self, topic_id: u16, attention_mass: f32, step: u64) {
        let idx = usize::from(topic_id);
        if idx < self.count {
            self.focus_ema[idx] = 0.85 * self.focus_ema[idx] + 0.15 * attention_mass;
            if attention_mass > 0.01 {
                self.last_active[idx] = step;
            }
        }
    }

    /// Decays focus weights across all topics once per turn/flush.
    pub fn decay_focus(&mut self) {
        for f in &mut self.focus_ema {
            *f *= 0.92;
        }
    }

    /// Returns the currently dominant focus topic ID, if any.
    pub fn active_focus_topic(&self) -> Option<u16> {
        self.focus_ema
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .and_then(|(i, &score)| (score > 0.05).then_some(i as u16))
    }

    /// Exact resident memory footprint in bytes.
    pub fn resident_bytes(&self) -> usize {
        self.centroids.capacity() * std::mem::size_of::<f32>()
            + self.last_active.capacity() * std::mem::size_of::<u64>()
            + self.focus_ema.capacity() * std::mem::size_of::<f32>()
    }

    pub(crate) fn snapshot(&self) -> (usize, &[f32], &[u64], &[f32]) {
        (self.count, &self.centroids, &self.last_active, &self.focus_ema)
    }

    pub(crate) fn restore(
        &mut self,
        count: usize,
        centroids: Vec<f32>,
        last_active: Vec<u64>,
        focus_ema: Vec<f32>,
    ) {
        self.count = count.min(self.capacity);
        self.centroids = centroids;
        self.centroids.truncate(self.count * self.dim);
        self.last_active = last_active;
        self.last_active.truncate(self.count);
        self.focus_ema = focus_ema;
        self.focus_ema.truncate(self.count);
    }
}

#[inline]
pub(crate) fn l2_norm(v: &[f32]) -> f32 {
    dot_slice(v, v).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_slice_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    while i + 64 <= n {
        let a0 = unsafe { _mm512_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(i)) };
        acc0 = _mm512_fmadd_ps(a0, b0, acc0);
        let a1 = unsafe { _mm512_loadu_ps(ap.add(i + 16)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(i + 16)) };
        acc1 = _mm512_fmadd_ps(a1, b1, acc1);
        let a2 = unsafe { _mm512_loadu_ps(ap.add(i + 32)) };
        let b2 = unsafe { _mm512_loadu_ps(bp.add(i + 32)) };
        acc2 = _mm512_fmadd_ps(a2, b2, acc2);
        let a3 = unsafe { _mm512_loadu_ps(ap.add(i + 48)) };
        let b3 = unsafe { _mm512_loadu_ps(bp.add(i + 48)) };
        acc3 = _mm512_fmadd_ps(a3, b3, acc3);
        i += 64;
    }
    acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    while i + 16 <= n {
        let av = unsafe { _mm512_loadu_ps(ap.add(i)) };
        let bv = unsafe { _mm512_loadu_ps(bp.add(i)) };
        acc0 = _mm512_fmadd_ps(av, bv, acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc0);
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_slice_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    while i + 32 <= n {
        let a0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        let a1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        let a2 = unsafe { _mm256_loadu_ps(ap.add(i + 16)) };
        let b2 = unsafe { _mm256_loadu_ps(bp.add(i + 16)) };
        acc2 = _mm256_fmadd_ps(a2, b2, acc2);
        let a3 = unsafe { _mm256_loadu_ps(ap.add(i + 24)) };
        let b3 = unsafe { _mm256_loadu_ps(bp.add(i + 24)) };
        acc3 = _mm256_fmadd_ps(a3, b3, acc3);
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        let av = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let bv = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(av, bv, acc0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut sum = _mm_cvtss_f32(s1);
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
static X86_SIMD_LEVEL: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| {
    if std::is_x86_feature_detected!("avx512f") {
        2
    } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        1
    } else {
        0
    }
});

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_slice_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    while i + 16 <= n {
        let a0 = unsafe { vld1q_f32(ap.add(i)) };
        let b0 = unsafe { vld1q_f32(bp.add(i)) };
        acc0 = vfmaq_f32(acc0, a0, b0);
        let a1 = unsafe { vld1q_f32(ap.add(i + 4)) };
        let b1 = unsafe { vld1q_f32(bp.add(i + 4)) };
        acc1 = vfmaq_f32(acc1, a1, b1);
        let a2 = unsafe { vld1q_f32(ap.add(i + 8)) };
        let b2 = unsafe { vld1q_f32(bp.add(i + 8)) };
        acc2 = vfmaq_f32(acc2, a2, b2);
        let a3 = unsafe { vld1q_f32(ap.add(i + 12)) };
        let b3 = unsafe { vld1q_f32(bp.add(i + 12)) };
        acc3 = vfmaq_f32(acc3, a3, b3);
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        let av = unsafe { vld1q_f32(ap.add(i)) };
        let bv = unsafe { vld1q_f32(bp.add(i)) };
        acc0 = vfmaq_f32(acc0, av, bv);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[inline]
pub(crate) fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        match *X86_SIMD_LEVEL {
            2 => return unsafe { dot_slice_avx512(a, b) },
            1 => return unsafe { dot_slice_avx2(a, b) },
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_slice_neon(a, b) };
    }
    #[allow(unreachable_code)]
    {
    let mut acc = [0.0_f32; 8];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
        acc[4] += ac[4] * bc[4];
        acc[5] += ac[5] * bc[5];
        acc[6] += ac[6] * bc[6];
        acc[7] += ac[7] * bc[7];
    }
    let mut rem = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        rem += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_slab_4rows_avx512(q: &[f32], slab: &[f32], dim: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let qp = q.as_ptr();
    let r0 = slab.as_ptr();
    let r1 = unsafe { r0.add(dim) };
    let r2 = unsafe { r0.add(dim * 2) };
    let r3 = unsafe { r0.add(dim * 3) };
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut b0 = _mm512_setzero_ps();
    let mut b1 = _mm512_setzero_ps();
    let mut b2 = _mm512_setzero_ps();
    let mut b3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= dim {
        let qv0 = unsafe { _mm512_loadu_ps(qp.add(i)) };
        let qv1 = unsafe { _mm512_loadu_ps(qp.add(i + 16)) };
        a0 = _mm512_fmadd_ps(qv0, unsafe { _mm512_loadu_ps(r0.add(i)) }, a0);
        b0 = _mm512_fmadd_ps(qv1, unsafe { _mm512_loadu_ps(r0.add(i + 16)) }, b0);
        a1 = _mm512_fmadd_ps(qv0, unsafe { _mm512_loadu_ps(r1.add(i)) }, a1);
        b1 = _mm512_fmadd_ps(qv1, unsafe { _mm512_loadu_ps(r1.add(i + 16)) }, b1);
        a2 = _mm512_fmadd_ps(qv0, unsafe { _mm512_loadu_ps(r2.add(i)) }, a2);
        b2 = _mm512_fmadd_ps(qv1, unsafe { _mm512_loadu_ps(r2.add(i + 16)) }, b2);
        a3 = _mm512_fmadd_ps(qv0, unsafe { _mm512_loadu_ps(r3.add(i)) }, a3);
        b3 = _mm512_fmadd_ps(qv1, unsafe { _mm512_loadu_ps(r3.add(i + 16)) }, b3);
        i += 32;
    }
    a0 = _mm512_add_ps(a0, b0);
    a1 = _mm512_add_ps(a1, b1);
    a2 = _mm512_add_ps(a2, b2);
    a3 = _mm512_add_ps(a3, b3);
    while i + 16 <= dim {
        let qv = unsafe { _mm512_loadu_ps(qp.add(i)) };
        a0 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(r0.add(i)) }, a0);
        a1 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(r1.add(i)) }, a1);
        a2 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(r2.add(i)) }, a2);
        a3 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(r3.add(i)) }, a3);
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    while i < dim {
        let qx = unsafe { *qp.add(i) };
        s0 += qx * unsafe { *r0.add(i) };
        s1 += qx * unsafe { *r1.add(i) };
        s2 += qx * unsafe { *r2.add(i) };
        s3 += qx * unsafe { *r3.add(i) };
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_slab_4rows_avx2(q: &[f32], slab: &[f32], dim: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    }
    let qp = q.as_ptr();
    let r0 = slab.as_ptr();
    let r1 = unsafe { r0.add(dim) };
    let r2 = unsafe { r0.add(dim * 2) };
    let r3 = unsafe { r0.add(dim * 3) };
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= dim {
        let qv = unsafe { _mm256_loadu_ps(qp.add(i)) };
        a0 = _mm256_fmadd_ps(qv, unsafe { _mm256_loadu_ps(r0.add(i)) }, a0);
        a1 = _mm256_fmadd_ps(qv, unsafe { _mm256_loadu_ps(r1.add(i)) }, a1);
        a2 = _mm256_fmadd_ps(qv, unsafe { _mm256_loadu_ps(r2.add(i)) }, a2);
        a3 = _mm256_fmadd_ps(qv, unsafe { _mm256_loadu_ps(r3.add(i)) }, a3);
        i += 8;
    }
    let mut s0 = unsafe { hsum256(a0) };
    let mut s1 = unsafe { hsum256(a1) };
    let mut s2 = unsafe { hsum256(a2) };
    let mut s3 = unsafe { hsum256(a3) };
    while i < dim {
        let qx = unsafe { *qp.add(i) };
        s0 += qx * unsafe { *r0.add(i) };
        s1 += qx * unsafe { *r1.add(i) };
        s2 += qx * unsafe { *r2.add(i) };
        s3 += qx * unsafe { *r3.add(i) };
        i += 1;
    }
    [s0, s1, s2, s3]
}

/// Computes dot products of `q` against 4 contiguous `dim`-wide rows in `slab` (`slab.len() >= 4 * dim`)
/// in a single register-blocked pass over `q`.
#[inline]
pub(crate) fn dot_slab_4rows(q: &[f32], slab: &[f32], dim: usize) -> [f32; 4] {
    debug_assert_eq!(q.len(), dim);
    debug_assert!(slab.len() >= 4 * dim);
    #[cfg(target_arch = "x86_64")]
    {
        match *X86_SIMD_LEVEL {
            2 => return unsafe { dot_slab_4rows_avx512(q, slab, dim) },
            1 => return unsafe { dot_slab_4rows_avx2(q, slab, dim) },
            _ => {}
        }
    }
    [
        dot_slice(q, &slab[..dim]),
        dot_slice(q, &slab[dim..2 * dim]),
        dot_slice(q, &slab[2 * dim..3 * dim]),
        dot_slice(q, &slab[3 * dim..4 * dim]),
    ]
}
