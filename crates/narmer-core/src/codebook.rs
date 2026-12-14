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
        for c in 0..self.count {
            let base = c * self.dim;
            let dot = dot_slice(&self.centroids[base..base + self.dim], k_unit);
            if dot > best_sim {
                best_sim = dot;
                best_id = c;
            }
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
        for d in 0..self.dim {
            let v = one_minus_a * self.centroids[base + d] + a * k_unit[d];
            self.centroids[base + d] = v;
            sq_sum += v * v;
        }
        let c_norm = sq_sum.sqrt();
        if c_norm > 1e-8 {
            let inv_c = 1.0 / c_norm;
            for d in 0..self.dim {
                self.centroids[base + d] *= inv_c;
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
}

#[inline]
pub(crate) fn l2_norm(v: &[f32]) -> f32 {
    dot_slice(v, v).sqrt()
}

#[inline]
pub(crate) fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 8];
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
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
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        rem += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
}
