/* narmer C99 ABI header — compatible with Zig (@cImport), C99, and C++.
 * Copyright (c) 2026 Signalistics (MITNC-1.0 / LicenseRef-MITNC-1.0; see LICENSE).
 */

#ifndef NARMER_H
#define NARMER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NmStatus {
    NM_OK = 0,
    NM_ERR_NULL = -1,
    NM_ERR_CONFIG = -2,
    NM_ERR_IO = -3,
    NM_ERR_UTF8 = -4,
    NM_ERR_RANGE = -5,
    NM_ERR_BUFFER_TOO_SMALL = -6,
} NmStatus;

typedef enum NmMode {
    NM_MODE_FIELD_AND_ORBITAL = 0,
    NM_MODE_FIELD_ONLY = 1,
    NM_MODE_STREAMING_BASELINE = 2,
    NM_MODE_STREAMING_AND_ORBITAL = 3,
} NmMode;

typedef enum NmRopeLayout {
    NM_ROPE_ROTATE_HALF = 0,
    NM_ROPE_INTERLEAVED = 1,
    NM_ROPE_PROPORTIONAL_HALF = 2,
} NmRopeLayout;

typedef enum NmResidencyTier {
    NM_RESIDENCY_GPU = 0,
    NM_RESIDENCY_SYSMEM = 1,
    NM_RESIDENCY_NVME = 2,
} NmResidencyTier;

typedef enum NmSlotKind {
    NM_SLOT_ANCHOR = 0,
    NM_SLOT_GIST = 1,
    NM_SLOT_RECALLED = 2,
    NM_SLOT_BRIDGE = 3,
    NM_SLOT_WINDOW = 4,
} NmSlotKind;

typedef enum NmRecordRole {
    NM_ROLE_USER = 0,
    NM_ROLE_ASSISTANT = 1,
    NM_ROLE_TOOL = 2,
    NM_ROLE_DOCUMENT = 3,
    NM_ROLE_SYSTEM = 4,
    NM_ROLE_TOOL_SCHEMA = 5,
} NmRecordRole;

typedef struct NmSession NmSession;

typedef struct NmConfig {
    uint32_t mode;
    size_t num_global_layers;
    size_t num_kv_heads;
    size_t head_dim;
    size_t rotary_dim;
    uint32_t rope_layout;
    float rope_theta;
    float rope_scale;

    size_t anchor_cap;
    size_t frame_span;
    size_t gist_cap;
    size_t recalled_cap;
    size_t bridge_cap;
    size_t window_cap;

    float lambda_mass;
    float lambda_read;
    float lambda_topic;
    float lambda_focus;
    float mass_bias_alpha;
    float mass_bias_max;
    float read_ema_decay;
    float sharpness_mass_ratio;
    float monopoly_ema_threshold;
    uint32_t monopoly_max_steps;

    size_t num_topics;
    float topic_ema_alpha;

    size_t orbital_ram_budget_bytes;
    size_t orbital_disk_budget_bytes;
    float surprisal_mean_threshold;
    float surprisal_peak_threshold;
    size_t prev_span_max_chars;
    size_t recall_max_hops;
    size_t recall_max_records;
    size_t long_doc_min_tokens;
    size_t freq_sketch_capacity;

    float recall_rrf_k;
    float recall_lexical_weight;
    float recall_semantic_weight;
    float recall_min_semantic_cosine;
    float recall_mmr_lambda;
    bool orbital_store_all;
    size_t recall_context_turns;
    size_t recall_kv_cache_cap;

    uint32_t gist_residency;
    uint32_t orbital_residency;
    bool gist_spill_bf16;
} NmConfig;

typedef struct NmFrameMeta {
    size_t total_slots;
    size_t gist_offset;
    size_t gist_count;
    float query_pos;
    float gist_far;
    float gist_near;
    float recalled_start;
    float bridge_start;
    float window_start;
} NmFrameMeta;

typedef struct NmTurnPrep {
    size_t recalled_records;
    size_t rehydrated_tokens;
    bool is_long_document;
} NmTurnPrep;

typedef struct NmRecallConfidence {
    size_t stem_terms;
    size_t oov_stem_terms;
    size_t rare_matched_stem_terms;
    float peak_dense_cos;
    bool needs_query_expansion;
} NmRecallConfidence;

typedef struct NmStats {
    uint64_t true_len;
    uint64_t turns;
    size_t field_resident_bytes_fp16;
    uint64_t gist_spill_bytes;
    bool gist_spilled;
    size_t orbital_ram_bytes;
    size_t orbital_hot_payload_bytes;
    uint64_t orbital_disk_bytes;
    size_t orbital_records;
    uint64_t orbital_evicted_records;
    uint64_t total_merges;
    size_t last_recalled_records;
    size_t last_recalled_tokens;
    uint64_t rehydrate_cache_hits;
} NmStats;

typedef int32_t (*NmChunkCallback)(
    void* user_ctx,
    const char* chunk_utf8,
    size_t chunk_len
);

typedef int32_t (*NmEmitTokenFn)(
    void* emitter_ctx,
    const float* k_post,
    const float* v,
    float rehydrate_pos
);

typedef int32_t (*NmRehydrateCallback)(
    void* user_ctx,
    uint64_t record_id,
    const char* prev_span_utf8,
    const char* statement_utf8,
    uint64_t true_pos,
    int32_t timestamp_day,
    NmEmitTokenFn emit_token,
    void* emitter_ctx
);

NmStatus nm_config_default(NmConfig* out);

NmStatus nm_config_min_frame_slots(const NmConfig* cfg, size_t* out_slots);

NmStatus nm_config_validate_frame_ctx(const NmConfig* cfg, size_t frame_ctx);

NmStatus nm_session_create(
    const NmConfig* cfg,
    const char* spill_path_utf8,
    NmSession** out
);

NmStatus nm_session_create_with_inv_freq(
    const NmConfig* cfg,
    const float* custom_inv_freq,
    size_t custom_inv_freq_len,
    const char* spill_path_utf8,
    NmSession** out
);

void nm_session_destroy(NmSession* session);

NmStatus nm_session_register_sinks(
    NmSession* session,
    const uint32_t* ids,
    size_t count
);

NmStatus nm_session_push_anchor(
    NmSession* session,
    const float* k_post,
    const float* v,
    float stored_pos
);

NmStatus nm_session_push_token(
    NmSession* session,
    const float* k_post,
    const float* v,
    float stored_pos,
    uint32_t token_id
);

NmStatus nm_session_push_token_batch_planar(
    NmSession* session,
    const float* const* layer_ks,
    const float* const* layer_vs,
    const float* stored_positions,
    const uint32_t* token_ids,
    size_t count
);

NmStatus nm_session_flush_bridges(NmSession* session);

NmStatus nm_session_begin_turn(
    NmSession* session,
    const char* user_text_utf8,
    NmRehydrateCallback cb,
    void* user_ctx,
    NmTurnPrep* out
);

NmStatus nm_session_begin_turn_with_embedding(
    NmSession* session,
    const char* user_text_utf8,
    const float* query_embedding,
    size_t embedding_dim,
    NmRehydrateCallback cb,
    void* user_ctx,
    NmTurnPrep* out
);

NmStatus nm_session_recall_confidence(
    const NmSession* session,
    const char* query_text_utf8,
    const float* query_embedding,
    size_t embedding_dim,
    NmRecallConfidence* out
);

NmStatus nm_session_clear_rehydrate_cache(NmSession* session);

NmStatus nm_session_commit_turn_memory(
    NmSession* session,
    const char* turn_text_utf8,
    uint64_t turn_start_true_pos,
    int32_t timestamp_day,
    const float* surprisals,
    size_t surprisal_len,
    bool emit_freq_summary,
    size_t* out_stored
);

NmStatus nm_session_commit_turn_memory_with_role(
    NmSession* session,
    const char* turn_text_utf8,
    uint32_t role,
    uint64_t turn_start_true_pos,
    int32_t timestamp_day,
    const float* surprisals,
    size_t surprisal_len,
    bool emit_freq_summary,
    size_t* out_stored
);

NmStatus nm_session_commit_passage(
    NmSession* session,
    const char* text_utf8,
    const char* prev_span_utf8,
    uint64_t true_pos,
    int32_t timestamp_day,
    const float* embedding,
    size_t embedding_dim,
    uint64_t* out_record_id
);

NmStatus nm_session_commit_summary(
    NmSession* session,
    const char* text_utf8,
    uint64_t true_pos,
    int32_t timestamp_day,
    const float* embedding,
    size_t embedding_dim,
    uint64_t* out_record_id
);

NmStatus nm_session_commit_tool_schema(
    NmSession* session,
    const char* name_utf8,
    const char* schema_json_utf8,
    uint64_t true_pos,
    const float* embedding,
    size_t embedding_dim,
    uint64_t* out_record_id
);

NmStatus nm_session_commit_system_overflow(
    NmSession* session,
    const char* overflow_utf8,
    uint64_t overflow_start_true_pos,
    size_t* out_stored
);

NmStatus nm_session_tool_directory(
    const NmSession* session,
    size_t max_chars,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

NmStatus nm_session_materialize_head(
    const NmSession* session,
    size_t layer,
    size_t kv_head,
    float* out_k_frame,
    float* out_v_frame,
    float* out_attn_bias,
    uint8_t* out_slot_kinds,
    size_t max_slots,
    NmFrameMeta* out_meta
);

NmStatus nm_session_materialize_layers_dense_interleaved(
    const NmSession* session,
    float* const* out_layer_ks,
    float* const* out_layer_vs,
    size_t max_slots,
    size_t* out_slots
);

NmStatus nm_session_record_attention_mass(
    NmSession* session,
    size_t layer,
    size_t kv_head,
    const float* gist_weights,
    size_t count
);

NmStatus nm_session_spill_gist(NmSession* session, uint64_t* out_bytes);
NmStatus nm_session_ensure_gist_resident(NmSession* session);

NmStatus nm_session_save_checkpoint(
    NmSession* session,
    const char* path_utf8,
    uint64_t* out_bytes
);

NmStatus nm_session_load_checkpoint(
    const char* path_utf8,
    const NmConfig* cfg,
    const char* spill_path_utf8,
    NmSession** out
);

NmStatus nm_chunk_document_with_breadcrumbs(
    const char* text_utf8,
    size_t max_chars,
    size_t overlap_chars,
    NmChunkCallback cb,
    void* user_ctx
);

NmStatus nm_profile_structured_document(
    const char* text_utf8,
    char* out_buf,
    size_t out_buf_cap,
    size_t* out_len
);

NmStatus nm_session_stats(const NmSession* session, NmStats* out);

#ifdef __cplusplus
}
#endif

#endif /* NARMER_H */
