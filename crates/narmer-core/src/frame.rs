//! Bounded read-position frame mapping (§3.2).
//!
//! Maps an arbitrarily long true token history `L` into a fixed rotary frame
//! `[0, A + S]`, pinning the active query at `A + S` once `L > A + S`.

/// Computed positions for every band in the read frame.
#[derive(Clone, Debug)]
pub struct FramePlan {
    /// True sequence length processed so far.
    pub true_len: u64,
    /// Query position presented to the model.
    pub query_pos: f32,
    /// Start position of the gist band (`g_far`).
    pub gist_far: f32,
    /// End position of the gist band (`g_near`).
    pub gist_near: f32,
    /// Frame position for each gist well (in the input slice's order).
    pub gist_positions: Vec<f32>,
    /// Start position of the contiguous recalled pool (`recalled_len` tokens).
    pub recalled_start: f32,
    /// Start position of the contiguous bridge (`bridge_len` tokens).
    pub bridge_start: f32,
    /// Start position of the contiguous recent window (`window_len` tokens).
    pub window_start: f32,
}

/// Computes the exact read-position frame plan (§3.2).
///
/// Layout when `true_len > anchor_len + frame_span`:
/// - Anchor: `[0, anchor_len - 1]`
/// - Gist wells: `[g_far, g_near]` with age map + minimum-gap spacing pass
/// - Recalled pool: contiguous immediately behind bridge
/// - Bridge: contiguous immediately behind window
/// - Window: contiguous immediately behind query
/// - Query: pinned at `anchor_len + frame_span`
pub fn compute_frame_plan(
    true_len: u64,
    anchor_len: usize,
    frame_span: usize,
    gist_true_positions: &[f64],
    recalled_len: usize,
    bridge_len: usize,
    window_len: usize,
) -> FramePlan {
    let frame_end = (anchor_len + frame_span) as u64;
    let recent_len = bridge_len + window_len;

    if recalled_len == 0 && true_len <= frame_end {
        // Identity map within the frame budget.
        let query_pos = true_len as f32;
        let window_start = (true_len as f32 - window_len as f32).max(anchor_len as f32);
        let bridge_start = (window_start - bridge_len as f32).max(anchor_len as f32);
        let recalled_start = (bridge_start - recalled_len as f32).max(anchor_len as f32);
        let g_far = anchor_len as f32;
        let g_near = (recalled_start - 1.0).max(g_far);
        let gist_positions = gist_true_positions
            .iter()
            .map(|&p| (p as f32).clamp(g_far, g_near))
            .collect();
        return FramePlan {
            true_len,
            query_pos,
            gist_far: g_far,
            gist_near: g_near,
            gist_positions,
            recalled_start,
            bridge_start,
            window_start,
        };
    }

    let query_pos = frame_end as f32;
    let window_start = query_pos - window_len as f32;
    let bridge_start = window_start - bridge_len as f32;
    let recalled_start = bridge_start - recalled_len as f32;

    let g_far = anchor_len as f32;
    let g_near = (recalled_start - 1.0).max(g_far);

    let n = gist_true_positions.len();
    if n == 0 {
        return FramePlan {
            true_len,
            query_pos,
            gist_far: g_far,
            gist_near: g_near,
            gist_positions: Vec::new(),
            recalled_start,
            bridge_start,
            window_start,
        };
    }

    // Age map (§3.2):
    //   a = max(L - p, W + B)
    //   D = max(L - p_old - (W + B), 1)
    //   u = clamp((a - (W + B)) / D, 0, 1)
    //   prov = g_near - u * (g_near - g_far)
    let l = true_len as f64;
    let wb = recent_len as f64;
    let p_old = gist_true_positions
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let d_span = (l - p_old - wb).max(1.0);
    let band = f64::from(g_near - g_far);

    let mut provisional = Vec::with_capacity(n);
    for &p in gist_true_positions {
        let age = (l - p).max(wb);
        let u = ((age - wb) / d_span).clamp(0.0, 1.0);
        let pos = f64::from(g_near) - u * band;
        provisional.push(pos as f32);
    }

    // Minimum-gap spacing pass (§3.2):
    //   gap = min(1, (g_near - g_far) / max(n - 1, 1))
    //   sort by provisional position
    //   x'_i = clamp(prov[i], g_far + i * gap, g_near - (n - 1 - i) * gap)
    //   x_i  = max_{j <= i}(x'_j - j * gap) + i * gap
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        provisional[a]
            .total_cmp(&provisional[b])
            .then_with(|| gist_true_positions[a].total_cmp(&gist_true_positions[b]))
            .then_with(|| a.cmp(&b))
    });

    let gap = if n <= 1 {
        0.0
    } else {
        1.0_f32.min((g_near - g_far) / (n - 1) as f32).max(0.0)
    };

    let mut gist_positions = vec![g_far; n];
    let mut running_max = f32::NEG_INFINITY;
    for (rank, &idx) in order.iter().enumerate() {
        let lo = g_far + (rank as f32) * gap;
        let hi = g_near - ((n - 1 - rank) as f32) * gap;
        let x_prime = provisional[idx].clamp(lo, hi);
        let shifted = x_prime - (rank as f32) * gap;
        if shifted > running_max {
            running_max = shifted;
        }
        gist_positions[idx] = (running_max + (rank as f32) * gap).clamp(g_far, g_near);
    }

    FramePlan {
        true_len,
        query_pos,
        gist_far: g_far,
        gist_near: g_near,
        gist_positions,
        recalled_start,
        bridge_start,
        window_start,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_invariants_at_four_million_tokens() {
        // Simulate 384 wells heavily bunched near the recent edge plus a few ancient ones.
        let l: u64 = 4_000_000;
        let mut true_pos = Vec::with_capacity(384);
        true_pos.push(100.0);
        true_pos.push(50_000.0);
        for i in 0..382 {
            true_pos.push((l - 400 - i) as f64);
        }

        let plan = compute_frame_plan(l, 64, 1007, &true_pos, 128, 32, 256);
        assert_eq!(plan.query_pos, 1071.0);
        assert_eq!(plan.window_start, 815.0);
        assert_eq!(plan.bridge_start, 783.0);
        assert_eq!(plan.recalled_start, 655.0);
        assert_eq!(plan.gist_far, 64.0);
        assert_eq!(plan.gist_near, 654.0);

        let mut sorted: Vec<(f64, f32)> = true_pos
            .iter()
            .copied()
            .zip(plan.gist_positions.iter().copied())
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        let expected_gap = 1.0_f32.min((plan.gist_near - plan.gist_far) / 383.0);
        for &(_, x) in &sorted {
            assert!(x >= plan.gist_far - 1e-4 && x <= plan.gist_near + 1e-4);
        }
        for win in sorted.windows(2) {
            let diff = win[1].1 - win[0].1;
            assert!(
                diff + 1e-3 >= expected_gap,
                "gap violation: {} -> {} (diff {diff}, expected >= {expected_gap})",
                win[0].1,
                win[1].1
            );
        }
    }
}
