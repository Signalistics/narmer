//! Configuration and validation for `narmer`.

use std::fmt;
use std::path::PathBuf;

/// Rotary position embedding memory layout.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RopeLayout {
    /// Split-half convention (`[x_0..x_{d/2-1}, x_{d/2}..x_{d-1}]`), used by Llama, Gemma, Qwen, Mistral.
    #[default]
    RotateHalf = 0,
    /// Interleaved pair convention (`[x_0, x_1, x_2, x_3, ...]`), used by RoFormer, GPT-J, GLM.
    Interleaved = 1,
    /// Proportional split-half convention (`(k, k + head_dim/2)` for `k < rotary_dim/2` with
    /// frequency denominator `head_dim`), used by Gemma 4 full-attention layers.
    ProportionalHalf = 2,
}

/// Operating mode for ablation and baseline comparison.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OperatingMode {
    /// Full two-tier system: fixed-frame semantic field + disk-paged orbital recall.
    #[default]
    FieldAndOrbital = 0,
    /// Tier 1 only: fixed-frame semantic field without orbital recall.
    FieldOnly = 1,
    /// Equal-memory streaming baseline: anchor + recent window only (evicts older tokens).
    StreamingBaseline = 2,
    /// Tier 2 only: exact anchor + recent window + orbital recall without Tier 1 gist merging.
    StreamingAndOrbital = 3,
}

impl OperatingMode {
    /// Returns `true` when Tier 1 pre-RoPE gist merging is enabled.
    #[inline]
    pub const fn uses_gist_field(self) -> bool {
        matches!(self, Self::FieldAndOrbital | Self::FieldOnly)
    }

    /// Returns `true` when Tier 2 orbital memory and recall are enabled.
    #[inline]
    pub const fn uses_orbital(self) -> bool {
        matches!(self, Self::FieldAndOrbital | Self::StreamingAndOrbital)
    }
}

/// Storage / compute residency tier for gist pools and orbital notebooks.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ResidencyTier {
    /// Device VRAM / GPU-accelerated residency (`narmer-gpu` HIP/CUDA).
    Gpu = 0,
    /// Host system RAM residency (lowest CPU latency, zero disk I/O).
    #[default]
    Sysmem = 1,
    /// NVMe / disk-backed residency with spill/reload to minimize host RAM.
    Nvme = 2,
}

impl ResidencyTier {
    /// Parses `"gpu"`/`"vram"`, `"sysmem"`/`"ram"`/`"memory"`, or `"nvme"`/`"disk"`.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gpu" | "vram" => Ok(Self::Gpu),
            "sysmem" | "ram" | "memory" => Ok(Self::Sysmem),
            "nvme" | "disk" => Ok(Self::Nvme),
            other => Err(ConfigError::InvalidResidencyTier(other.to_string())),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Sysmem => "sysmem",
            Self::Nvme => "nvme",
        }
    }
}

/// Configuration validation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    ZeroDimension(&'static str),
    InvalidRotaryDim {
        rotary_dim: usize,
        head_dim: usize,
    },
    InvalidFrameBudget {
        frame_span: usize,
        min_required: usize,
    },
    HostFrameTooSmall {
        frame_ctx: usize,
        min_required: usize,
    },
    InvalidInvFreqLen {
        got: usize,
        expected: usize,
    },
    InvalidWeight(&'static str),
    InvalidResidencyTier(String),
    MissingSpillPath(&'static str),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "configuration field `{name}` must be > 0"),
            Self::InvalidRotaryDim {
                rotary_dim,
                head_dim,
            } => write!(
                f,
                "rotary_dim ({rotary_dim}) must be even and <= head_dim ({head_dim})"
            ),
            Self::InvalidFrameBudget {
                frame_span,
                min_required,
            } => write!(
                f,
                "frame_span ({frame_span}) must be >= active sub-caps + 1 (gist + recalled + bridge + window + 1 = {min_required})"
            ),
            Self::HostFrameTooSmall {
                frame_ctx,
                min_required,
            } => write!(
                f,
                "host frame_ctx ({frame_ctx}) must be >= anchor + active sub-caps + 1 ({min_required})"
            ),
            Self::InvalidInvFreqLen { got, expected } => write!(
                f,
                "custom inv_freq length ({got}) must equal rotary_dim / 2 ({expected})"
            ),
            Self::InvalidWeight(name) => write!(f, "weight `{name}` must be finite and >= 0"),
            Self::InvalidResidencyTier(raw) => {
                write!(
                    f,
                    "invalid residency tier `{raw}` (expected gpu, sysmem, or nvme)"
                )
            }
            Self::MissingSpillPath(what) => {
                write!(f, "{what} requires an NVMe spill path")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Complete configuration for a `NarmerSession`.
#[derive(Clone, Debug)]
pub struct NarmerConfig {
    /// Operating mode (full, field-only, or streaming baseline).
    pub mode: OperatingMode,
    /// Number of global full-attention layers managed by narmer.
    /// Sliding-window and linear/recurrent layers are left untouched by the engine.
    pub num_global_layers: usize,
    /// Number of KV heads per global attention layer.
    pub num_kv_heads: usize,
    /// Total head dimension (`rotary_dim + nope_dim`).
    pub head_dim: usize,
    /// Number of leading dimensions rotated by RoPE (`<= head_dim`, must be even).
    pub rotary_dim: usize,
    /// RoPE layout convention.
    pub rope_layout: RopeLayout,
    /// Base RoPE frequency theta (e.g. `1_000_000.0` for Gemma 4 / Qwen4, `500_000.0` for Llama 3).
    pub rope_theta: f32,
    /// Linear RoPE frequency scaling factor (`1.0` for standard RoPE).
    pub rope_scale: f32,
    /// Optional explicit inverse-frequency table (`len == rotary_dim / 2`) for YaRN/NTK/Gemma4 models.
    pub custom_inv_freq: Option<Vec<f32>>,

    // --- Fixed-frame budgets (positions [0, anchor_cap + frame_span]) ---
    /// Maximum anchor tokens (leading system prompt, never merged or evicted).
    pub anchor_cap: usize,
    /// Span `S` after anchor; query is pinned at `anchor_len + frame_span`.
    /// Default matches ~1,072 total frame slots (`anchor ~64 + span 1,008`).
    pub frame_span: usize,
    /// Maximum gist wells per KV head per global layer.
    pub gist_cap: usize,
    /// Maximum ephemeral rehydrated KV tokens per turn.
    pub recalled_cap: usize,
    /// Batch size of bridge staging buffer between window and gist absorption.
    pub bridge_cap: usize,
    /// Exact recent token window behind the query.
    pub window_cap: usize,

    // --- Merge-cost and maintenance parameters ---
    /// Penalty multiplier on `ln(1 + M_i + M_j)` to prevent runaway heavy centroids.
    pub lambda_mass: f32,
    /// Protection multiplier on attention read EMA `(r_i + r_j)`.
    pub lambda_read: f32,
    /// Cross-topic merge penalty when `topic_i != topic_j`.
    pub lambda_topic: f32,
    /// Extra protection multiplier when either well belongs to the active focus topic.
    pub lambda_focus: f32,
    /// Additive attention logit bias scale: `bias_i = min(mass_bias_alpha * ln(M_i), mass_bias_max)`.
    pub mass_bias_alpha: f32,
    /// Upper cap on per-well additive log-mass bias so ultra-heavy 512K–1M+ gist wells cannot
    /// drown out exact rehydrated Tier-2 KV tokens (`mass = 1`, `bias = 0`).
    pub mass_bias_max: f32,
    /// EMA decay for per-well attention read tracking (`0 < decay < 1`).
    pub read_ema_decay: f32,
    /// Mass ratio above which a heavy well yields content sharpness to a fresh well.
    pub sharpness_mass_ratio: f32,
    /// Attention EMA threshold considered monopolizing a head.
    pub monopoly_ema_threshold: f32,
    /// Consecutive updates above `monopoly_ema_threshold` before releasing/damping the well.
    pub monopoly_max_steps: u32,

    // --- Online topic codebook ---
    /// Number of topic centroids per layer/head.
    pub num_topics: usize,
    /// EMA learning rate when updating matched topic centroids.
    pub topic_ema_alpha: f32,

    // --- Tier 2 Orbital memory & recall ---
    /// Maximum resident RAM bytes for cached orbital record payloads before paging to disk.
    pub orbital_ram_budget_bytes: usize,
    /// Maximum on-disk bytes for paged orbital records.
    pub orbital_disk_budget_bytes: usize,
    /// Surprisal gate threshold (in nats, `-ln p`) for mean statement surprisal.
    pub surprisal_mean_threshold: f32,
    /// Peak token surprisal threshold (in nats) that forces retention even on low-mean statements.
    pub surprisal_peak_threshold: f32,
    /// Maximum preceding context characters stored alongside each orbital record for rehydration.
    pub prev_span_max_chars: usize,
    /// Maximum multi-hop entity/variable graph expansion depth during recall.
    pub recall_max_hops: usize,
    /// Maximum candidate records selected per turn (also bounded by `recalled_cap` tokens).
    pub recall_max_records: usize,
    /// Minimum document token length before treating a user turn as a long document (split body/tail).
    pub long_doc_min_tokens: usize,
    /// Space-Saving heavy-hitters sketch capacity for whole-document frequency summaries.
    pub freq_sketch_capacity: usize,
    /// Reciprocal Rank Fusion smoothing constant `k` when fusing lexical BM25 and semantic recall.
    pub recall_rrf_k: f32,
    /// Relative weight of the lexical BM25 channel in hybrid recall.
    pub recall_lexical_weight: f32,
    /// Relative weight of the dense semantic cosine channel in hybrid recall.
    pub recall_semantic_weight: f32,
    /// Minimum L2-normalized cosine similarity for a semantic candidate to enter hybrid recall.
    pub recall_min_semantic_cosine: f32,
    /// Maximal Marginal Relevance (MMR) diversity trade-off in `(0, 1]` when dense embeddings
    /// are available (`1.0` = pure relevance, `< 1.0` penalizes near-duplicate overlapping chunks).
    pub recall_mmr_lambda: f32,
    /// Minimum marginal-utility MMR score required to keep packing tail chunks once a large
    /// recalled buffer (`recalled_cap >= 2048`) already holds at least 6 chunks and `1,536`
    /// estimated tokens (`<= 0.0` disables early stopping; never triggers on short budgets).
    pub recall_mmr_min_gain: f32,
    /// When true, bypass the surprisal/entity write gate and index every non-empty statement.
    pub orbital_store_all: bool,
    /// Number of prior user turns whose content words enrich ambiguous/referential follow-up
    /// queries at damped weight (`0` disables cross-turn query enrichment).
    pub recall_context_turns: usize,
    /// Maximum number of rehydrated orbital records cached in host RAM across consecutive turns
    /// to avoid redundant scratch-slot KV re-prefills (`0` disables caching).
    pub recall_kv_cache_cap: usize,

    // --- Memory residency tiers (GPU / sysmem / NVMe) ---
    /// Residency tier for Tier 1 gist wells (`Gpu`, `Sysmem`, or `Nvme`).
    pub gist_residency: ResidencyTier,
    /// Residency tier for Tier 2 orbital notebooks & dense scoring (`Gpu`, `Sysmem`, or `Nvme`).
    pub orbital_residency: ResidencyTier,
    /// Optional explicit file path for NVMe gist-pool spill when `gist_residency == ResidencyTier::Nvme`.
    /// When `None`, `NarmerSession::new` derives a sibling `<spill_path>.gist` file.
    pub gist_spill_path: Option<PathBuf>,
    /// When true, Tier 1 NVMe gist spills encode `k_pre` and `v` as BF16 (`NMG2`), halving
    /// spill file size and NVMe bandwidth with negligible accuracy loss.
    pub gist_spill_bf16: bool,
}

impl Default for NarmerConfig {
    fn default() -> Self {
        Self {
            mode: OperatingMode::FieldAndOrbital,
            num_global_layers: 3,
            num_kv_heads: 1,
            head_dim: 512,
            rotary_dim: 512,
            rope_layout: RopeLayout::RotateHalf,
            rope_theta: 1_000_000.0,
            rope_scale: 1.0,
            custom_inv_freq: None,

            anchor_cap: 64,
            frame_span: 1007,
            gist_cap: 384,
            recalled_cap: 192,
            bridge_cap: 32,
            window_cap: 256,

            lambda_mass: 0.35,
            lambda_read: 2.5,
            lambda_topic: 0.60,
            lambda_focus: 0.45,
            mass_bias_alpha: 1.0,
            mass_bias_max: 4.5,
            read_ema_decay: 0.85,
            sharpness_mass_ratio: 1_000_000.0,
            monopoly_ema_threshold: 0.45,
            monopoly_max_steps: 24,

            num_topics: 64,
            topic_ema_alpha: 0.10,

            orbital_ram_budget_bytes: 4 * 1024 * 1024,
            orbital_disk_budget_bytes: 128 * 1024 * 1024,
            surprisal_mean_threshold: 2.8,
            surprisal_peak_threshold: 6.0,
            prev_span_max_chars: 320,
            recall_max_hops: 2,
            recall_max_records: 12,
            long_doc_min_tokens: 1024,
            freq_sketch_capacity: 512,
            recall_rrf_k: 24.0,
            recall_lexical_weight: 1.0,
            recall_semantic_weight: 1.25,
            recall_min_semantic_cosine: 0.22,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            orbital_store_all: false,
            recall_context_turns: 2,
            recall_kv_cache_cap: 64,
            gist_residency: ResidencyTier::Sysmem,
            orbital_residency: ResidencyTier::Nvme,
            gist_spill_path: None,
            gist_spill_bf16: false,
        }
    }
}

impl NarmerConfig {
    /// Preset sized for Gemma 4 E2B (3 global layers, 1 KV head, head_dim=512, 1,072-slot frame).
    pub fn gemma4_e2b() -> Self {
        Self::default()
    }

    /// Preset sized for Qwen4-35B-A3B hybrid (global GQA layers only; Gated DeltaNet layers untouched).
    pub fn qwen4_35b_global(
        num_global_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
    ) -> Self {
        Self {
            num_global_layers,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: 1_000_000.0,
            anchor_cap: 128,
            frame_span: 1919,
            gist_cap: 768,
            recalled_cap: 384,
            bridge_cap: 64,
            window_cap: 512,
            ..Self::default()
        }
    }

    /// Minimum non-anchor frame span required to hold all active sub-caps plus the active query slot
    /// (`active_gist_cap + active_recalled_cap + bridge_cap + window_cap + 1`).
    pub fn min_frame_span(&self) -> usize {
        let gist = if self.mode.uses_gist_field() {
            self.gist_cap
        } else {
            0
        };
        let recalled = if self.mode.uses_orbital() {
            self.recalled_cap
        } else {
            0
        };
        gist.saturating_add(recalled)
            .saturating_add(self.bridge_cap)
            .saturating_add(self.window_cap)
            .saturating_add(1)
    }

    /// Minimum physical KV slots a host engine must allocate to hold `anchor_cap` plus every
    /// active sub-budget (`anchor_cap + active_gist_cap + active_recalled_cap + bridge_cap + window_cap + 1`).
    pub fn min_frame_slots(&self) -> usize {
        self.anchor_cap.saturating_add(self.min_frame_span())
    }

    /// Maximum total positions in the fixed read frame (`anchor_cap + frame_span + 1`).
    pub fn max_frame_slots(&self) -> usize {
        self.anchor_cap + self.frame_span + 1
    }

    /// Validates all configuration invariants and verifies that a host engine's allocated KV
    /// capacity (`frame_ctx`) is large enough to hold `anchor_cap` plus all active sub-caps
    /// without silent buffer/graph truncation.
    pub fn validate_host_frame_ctx(&self, frame_ctx: usize) -> Result<(), ConfigError> {
        self.validate()?;
        let min_required = self.min_frame_slots();
        if frame_ctx < min_required {
            return Err(ConfigError::HostFrameTooSmall {
                frame_ctx,
                min_required,
            });
        }
        Ok(())
    }

    /// Validates all dimensions and invariants. Fails fast at boundaries.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.num_global_layers == 0 {
            return Err(ConfigError::ZeroDimension("num_global_layers"));
        }
        if self.num_kv_heads == 0 {
            return Err(ConfigError::ZeroDimension("num_kv_heads"));
        }
        if self.head_dim == 0 {
            return Err(ConfigError::ZeroDimension("head_dim"));
        }
        if self
            .num_global_layers
            .checked_mul(self.num_kv_heads)
            .and_then(|h| h.checked_mul(self.head_dim))
            .is_none()
        {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        }
        if self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(ConfigError::InvalidRotaryDim {
                rotary_dim: self.rotary_dim,
                head_dim: self.head_dim,
            });
        }
        if self.gist_cap == 0 {
            return Err(ConfigError::ZeroDimension("gist_cap"));
        }
        if self.bridge_cap == 0 {
            return Err(ConfigError::ZeroDimension("bridge_cap"));
        }
        if self.window_cap == 0 {
            return Err(ConfigError::ZeroDimension("window_cap"));
        }
        if self
            .gist_cap
            .checked_add(self.bridge_cap)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(n))
            .is_none()
        {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        }
        let active_gist = if self.mode.uses_gist_field() {
            self.gist_cap
        } else {
            0
        };
        let active_recalled = if self.mode.uses_orbital() {
            self.recalled_cap
        } else {
            0
        };
        let Some(min_required) = active_gist
            .checked_add(active_recalled)
            .and_then(|n| n.checked_add(self.bridge_cap))
            .and_then(|n| n.checked_add(self.window_cap))
            .and_then(|n| n.checked_add(1))
        else {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        };
        if self.frame_span < min_required {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required,
            });
        }
        if self.anchor_cap.checked_add(min_required).is_none() {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        }
        let Some(max_slots) = self
            .anchor_cap
            .checked_add(self.frame_span)
            .and_then(|s| s.checked_add(1))
        else {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        };
        if max_slots
            .checked_mul(self.num_kv_heads)
            .and_then(|n| n.checked_mul(self.head_dim))
            .is_none()
            || self.num_topics.checked_mul(self.head_dim).is_none()
        {
            return Err(ConfigError::InvalidFrameBudget {
                frame_span: self.frame_span,
                min_required: usize::MAX,
            });
        }
        if let Some(ref inv) = self.custom_inv_freq {
            let expected = self.rotary_dim / 2;
            if inv.len() != expected {
                return Err(ConfigError::InvalidInvFreqLen {
                    got: inv.len(),
                    expected,
                });
            }
        }
        for (name, val) in [
            ("rope_theta", self.rope_theta),
            ("rope_scale", self.rope_scale),
            ("lambda_mass", self.lambda_mass),
            ("lambda_read", self.lambda_read),
            ("lambda_topic", self.lambda_topic),
            ("lambda_focus", self.lambda_focus),
            ("mass_bias_alpha", self.mass_bias_alpha),
            ("mass_bias_max", self.mass_bias_max),
            ("monopoly_ema_threshold", self.monopoly_ema_threshold),
            ("surprisal_mean_threshold", self.surprisal_mean_threshold),
            ("surprisal_peak_threshold", self.surprisal_peak_threshold),
            ("recall_rrf_k", self.recall_rrf_k),
            ("recall_lexical_weight", self.recall_lexical_weight),
            ("recall_semantic_weight", self.recall_semantic_weight),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(ConfigError::InvalidWeight(name));
            }
        }
        if !self.read_ema_decay.is_finite()
            || self.read_ema_decay <= 0.0
            || self.read_ema_decay >= 1.0
        {
            return Err(ConfigError::InvalidWeight("read_ema_decay"));
        }
        if !self.sharpness_mass_ratio.is_finite() || self.sharpness_mass_ratio <= 0.0 {
            return Err(ConfigError::InvalidWeight("sharpness_mass_ratio"));
        }
        if !self.topic_ema_alpha.is_finite() || self.topic_ema_alpha <= 0.0 {
            return Err(ConfigError::InvalidWeight("topic_ema_alpha"));
        }
        if self.recall_rrf_k <= 0.0 {
            return Err(ConfigError::InvalidWeight("recall_rrf_k"));
        }
        if !self.recall_min_semantic_cosine.is_finite() {
            return Err(ConfigError::InvalidWeight("recall_min_semantic_cosine"));
        }
        if !self.recall_mmr_lambda.is_finite()
            || self.recall_mmr_lambda <= 0.0
            || self.recall_mmr_lambda > 1.0
        {
            return Err(ConfigError::InvalidWeight("recall_mmr_lambda"));
        }
        if !self.recall_mmr_min_gain.is_finite() || self.recall_mmr_min_gain < 0.0 {
            return Err(ConfigError::InvalidWeight("recall_mmr_min_gain"));
        }
        if self.rope_theta <= 0.0 {
            return Err(ConfigError::InvalidWeight("rope_theta"));
        }
        if self.rope_scale <= 0.0 {
            return Err(ConfigError::InvalidWeight("rope_scale"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_enforces_gist_cap_in_frame_span_budget() {
        let mut cfg = NarmerConfig {
            mode: OperatingMode::FieldAndOrbital,
            anchor_cap: 64,
            frame_span: 1024,
            gist_cap: 768,
            recalled_cap: 512,
            bridge_cap: 64,
            window_cap: 256,
            ..NarmerConfig::default()
        };
        assert_eq!(cfg.min_frame_span(), 768 + 512 + 64 + 256 + 1);
        assert_eq!(cfg.min_frame_slots(), 64 + 768 + 512 + 64 + 256 + 1);
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::InvalidFrameBudget {
                frame_span: 1024,
                min_required: 1601,
            })
        );

        // In StreamingAndOrbital, gist_cap is unused so 512 + 64 + 256 + 1 = 833 <= 1024 succeeds.
        cfg.mode = OperatingMode::StreamingAndOrbital;
        assert_eq!(cfg.min_frame_span(), 512 + 64 + 256 + 1);
        assert_eq!(cfg.min_frame_slots(), 64 + 512 + 64 + 256 + 1);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_host_frame_ctx_rejects_undersized_host_kv_buffer() {
        let cfg = NarmerConfig::default();
        let min_slots = cfg.min_frame_slots();
        assert_eq!(
            min_slots,
            cfg.anchor_cap + cfg.gist_cap + cfg.recalled_cap + cfg.bridge_cap + cfg.window_cap + 1
        );
        assert_eq!(
            cfg.validate_host_frame_ctx(min_slots - 1),
            Err(ConfigError::HostFrameTooSmall {
                frame_ctx: min_slots - 1,
                min_required: min_slots,
            })
        );
        assert!(cfg.validate_host_frame_ctx(min_slots).is_ok());
        assert!(cfg.validate_host_frame_ctx(cfg.max_frame_slots()).is_ok());
    }
}
