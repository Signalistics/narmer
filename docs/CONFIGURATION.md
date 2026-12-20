# Configuration & Tuning Guide

All runtime behavior in `narmer` is controlled by [`NarmerConfig`](../crates/narmer-core/src/config.rs), validated upfront by `NarmerConfig::validate()` (and `AnyZeroCopyField::validate_config()` when using `narmer-gpu`).

---

## Operating Modes (`OperatingMode`)

| Mode | C99 Enum | Tier 1 (KV Gist) | Tier 2 (Orbital Recall) | When to Use |
| --- | --- | :---: | :---: | --- |
| `FieldAndOrbital` *(default)* | `NM_MODE_FIELD_AND_ORBITAL` (`0`) | On | On | **Recommended default for `> 64K` contexts and long multi-turn sessions.** Retains both global gist continuity and verbatim exact recall. |
| `StreamingAndOrbital` | `NM_MODE_STREAMING_AND_ORBITAL` (`3`) | Off | On | Lower per-step compaction work when contexts stay `<= 64K` or when evaluating pure Tier-2 orbital recall without Tier-1 gist merging. |
| `FieldOnly` | `NM_MODE_FIELD_ONLY` (`1`) | On | Off | Pure fixed-frame KV compression with zero text/embedding storage or rehydration overhead. |
| `StreamingBaseline` | `NM_MODE_STREAMING_BASELINE` (`2`) | Off | Off | Equal-memory anchor + sliding-window baseline for ablations. |

---

## Model Geometry & RoPE

Set these fields to match the host model's **global attention layers only** (sliding-window and linear/recurrent layers are not managed by `narmer`):

| Field | Default | Description |
| --- | --- | --- |
| `num_global_layers` | `3` | Count of full global-attention layers (e.g., `10` for Qwen4-35B-A3B, `4` for Gemma 4 E4B, `3` for Gemma 4 E2B). |
| `num_kv_heads` | `1` | KV heads per global layer (per-rank local KV heads under Tensor Parallelism). |
| `head_dim` | `512` | Total head dimension (`rotary_dim + nope_dim`). |
| `rotary_dim` | `512` | Leading dimensions rotated by RoPE (`<= head_dim`, must be even). |
| `rope_layout` | `RotateHalf` | `RotateHalf` (Llama/Qwen/Mistral), `Interleaved` (GPT-J/GLM), or `ProportionalHalf` (Gemma 4 global layers). |
| `rope_theta` | `1_000_000.0` | Base RoPE frequency theta (e.g., `10_000_000.0` for Qwen4, `1_000_000.0` for Gemma 4, `500_000.0` for Llama 3). |
| `rope_scale` | `1.0` | Linear RoPE frequency scaling factor. |
| `custom_inv_freq` | `None` | Optional explicit inverse-frequency table (`len == rotary_dim / 2`) for YaRN/NTK/Gemma 4 schedules. |

Built-in helper constructors: `NarmerConfig::gemma4_e2b()` and `NarmerConfig::qwen4_35b_global(...)`.

---

## Fixed Frame Budgets

Total physical frame slots equal `anchor_cap + frame_span + 1`. `NarmerConfig::validate()` enforces `frame_span >= active_gist_cap + active_recalled_cap + bridge_cap + window_cap + 1` (checked arithmetic, with inactive tier caps excluded in `StreamingAndOrbital`, `FieldOnly`, and `StreamingBaseline`). Host integrators allocating their own KV cache buffer should call `cfg.validate_host_frame_ctx(frame_ctx)` (C ABI: `nm_config_validate_frame_ctx` / `nm_config_min_frame_slots`) before allocation so `frame_ctx >= cfg.min_frame_slots()` is guaranteed upfront.

| Field | Default | Production `10K` Recipe | Description |
| --- | ---: | ---: | --- |
| `anchor_cap` | `64` | `512` | Leading system prompt slots kept exact and never evicted. |
| `frame_span` | `1007` | `9727` | Span after anchor (`max_frame_slots = 10,240` for the `10K` recipe). |
| `gist_cap` | `384` | `512` | Max Tier-1 merged gist wells per KV head (`< 1024` required by `narmer-gpu` `MAX_ZERO_COPY_WELLS`). |
| `recalled_cap` | `192` | `3584` | Max ephemeral Tier-2 rehydrated KV tokens per turn. |
| `bridge_cap` | `32` | `96` | Staging batch size drained from the window into Tier-1 gist wells. |
| `window_cap` | `256` | `512` | Exact recent token window behind the query. |

**Rule of thumb:** Leave enough slack in `frame_span` above `gist_cap + recalled_cap + bridge_cap + window_cap` for your model's maximum generation/thinking length (e.g., `2,048`–`4,096` decode tokens) so a turn does not trigger mid-answer compaction.

---

## Tier-1 Merge & Attention-Bias Parameters

| Field | Default | Description |
| --- | ---: | --- |
| `lambda_mass` | `0.35` | Penalty on `ln(1 + M_i + M_j)` to keep merged wells balanced. |
| `lambda_read` | `2.5` | Protection weight on frequently attended wells (`read_ema`). |
| `lambda_topic` | `0.60` | Penalty against merging wells from different spherical codebook topics. |
| `lambda_focus` | `0.45` | Extra merge protection for wells in the active focus topic. |
| `mass_bias_alpha` | `1.0` | Scale for additive log-mass attention logit bias `min(alpha * ln(M), mass_bias_max)`. |
| `mass_bias_max` | `4.5` | Hard ceiling on per-well log-mass bias so heavy `512K–4M+` gist wells do not drown out exact `mass = 1` recalled tokens. |
| `read_ema_decay` | `0.85` | Exponential moving average decay for attention read feedback. |
| `sharpness_mass_ratio` | `1_000_000.0` | Mass ratio threshold for sharpness handoff. Keep high (`1e6`) unless the host engine feeds live per-slot attention weights via `record_attention_reads`. |
| `monopoly_ema_threshold` | `0.45` | Attention EMA threshold flagging a monopolizing well. |
| `monopoly_max_steps` | `24` | Consecutive steps above `monopoly_ema_threshold` before damping. |
| `num_topics` | `64` | Spherical topic centroids per `(layer, kv_head)`. |
| `topic_ema_alpha` | `0.10` | EMA update rate for matched topic centroids. |

---

## Tier-2 Orbital Memory & Recall Parameters

| Field | Default | Description |
| --- | ---: | --- |
| `orbital_store_all` | `false` | When `true`, bypasses surprisal gating and indexes every non-empty statement/chunk (recommended for document QA and code-repository workloads). |
| `surprisal_mean_threshold` | `2.8` | Mean token surprisal (nats) gate for conversational retention when `orbital_store_all == false`. |
| `surprisal_peak_threshold` | `6.0` | Peak token surprisal (nats) override that forces retention of rare entities/numbers. |
| `prev_span_max_chars` | `320` | Preceding context characters saved with each record for clean rehydration. |
| `recall_max_records` | `12` | Maximum orbital records packed per turn (`12`–`14` for large `recalled_cap = 3584` budgets). |
| `recall_max_hops` | `2` | Maximum multi-hop entity/supersession graph expansion depth. |
| `recall_rrf_k` | `24.0` | RRF rank-smoothing constant when fusing lexical BM25 and dense semantic scores. |
| `recall_lexical_weight` | `1.0` | Weight of the lexical BM25 + identifier channel in hybrid recall. |
| `recall_semantic_weight` | `1.25` | Weight of the dense semantic cosine channel in hybrid recall. |
| `recall_min_semantic_cosine` | `0.22` | Minimum L2-normalized cosine similarity floor for dense recall candidates. |
| `recall_mmr_lambda` | `0.85` | MMR relevance-vs-diversity trade-off in `(0, 1]` (`1.0` disables diversity penalty). |
| `recall_mmr_min_gain` | `0.47` | Marginal-utility early-stop floor on large recall budgets (`recalled_cap >= 2048`, `>= 6` chunks, `>= 1,536` packed tokens). Set `<= 0.0` to disable. |
| `recall_context_turns` | `2` | Prior user turns used to enrich short/referential follow-up queries (`0` disables). |
| `recall_kv_cache_cap` | `64` | Host-RAM LRU capacity for caching per-record rehydrated KV across consecutive turns (`0` disables). |
| `long_doc_min_tokens` | `1024` | Token threshold above which user inputs are treated as long documents (split body/tail). |
| `freq_sketch_capacity` | `512` | Space-Saving heavy-hitters sketch capacity for whole-document frequency summaries. |

---

## Residency Tiers & Memory Budgets

| Field | Default | Description |
| --- | ---: | --- |
| `gist_residency` | `ResidencyTier::Sysmem` | `Gpu` (zero-copy VRAM via `narmer-gpu`), `Sysmem` (host RAM), or `Nvme` (disk-backed cold gist spill). |
| `orbital_residency` | `ResidencyTier::Nvme` | `Gpu` (`DenseScorer`), `Sysmem` (RAM-only), or `Nvme` (RAM cache + disk spill). |
| `orbital_ram_budget_bytes` | `4 MiB` | Max resident host RAM for cached orbital record payloads before paging to disk. |
| `orbital_disk_budget_bytes` | `128 MiB` | Hard cap on disk-paged orbital record storage (oldest/lowest-value evicted first). |
| `gist_spill_path` | `None` | Explicit path for NVMe gist spill (`None` derives `<orbital_spill>.gist`). |
| `gist_spill_bf16` | `false` | Set `true` to store NVMe gist spills in `NMG2` BF16 format (~50% smaller files and I/O). |

---

## Recommended Starting Recipes

### 1. Long-Context Document / Code QA (`64K–4.5M+` tokens, single 24–32 GB GPU)
- **Mode:** `FieldAndOrbital` (or `StreamingAndOrbital` for `<= 64K` only)
- **Frame:** `max_frame_slots = 10,240`, `gist_cap = 512`, `recalled_cap = 3584`, `bridge_cap = 96`, `window_cap = 512`
- **Recall:** `recall_max_records = 14`, `orbital_store_all = true`, chunking `1200` chars / `240` overlap, hybrid `Qwen3-Embedding-0.6B` + BM25
- **Expected global KV footprint (Qwen4-35B-A3B, BF16):** `~31.2 MiB` per slot (fixed regardless of context length).

### 2. Multi-Slot High-Concurrency Serving (`8+` slots, 32–96 GB GPU)
- **Mode:** `FieldAndOrbital` with `narmer-gpu` (`AnyZeroCopyField`)
- **Frame:** `max_frame_slots = 4,096`–`6,144`, `gist_cap = 384`–`512`, `recalled_cap = 1536`–`2048`, `bridge_cap = 64`, `window_cap = 512`
- **Multi-turn speedup:** Keep `recall_kv_cache_cap = 64` enabled so repeated follow-up turns reuse cached rehydrated KV.
- **Cold sessions:** Set `gist_residency = ResidencyTier::Nvme` and `gist_spill_bf16 = true` to swap idle sessions off VRAM/RAM in `NMG2` format.

### 3. Agentic Sessions with Large System Prompts & `<tools>` (`12K–25K+` system tokens)
- Call `commit_system_overflow` (or `commit_system_overflow_with_embedder`) once at session startup when `system_tokens > anchor_cap`.
- Keep the returned compact `[Tool Directory]` pinned in the `anchor` band while full tool schemas live in Tier 2 (`RecordRole::ToolSchema`) and rehydrate on Turn 1 when referenced.
- Enable `save_checkpoint` / `load_checkpoint` (`NMS1`) to persist both the tool directory and inverted tool-schema index across restarts.
