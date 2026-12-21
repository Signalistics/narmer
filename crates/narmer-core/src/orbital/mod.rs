//! Tier 2: Disk-paged orbital memory, surprisal write gates, frequency sketch, and recall.

pub mod document;
pub mod freq;
pub mod gate;
pub mod recall;
pub mod store;
pub mod system;

pub use document::{chunk_document_with_breadcrumbs, profile_structured_document};
pub use freq::FrequencySketch;
pub use gate::{
    StatementUnit, extract_content_words, is_followup_only, needs_context_enrichment,
    passes_write_gate, split_long_document, split_statements,
};
pub use recall::{
    DenseScorer, RecallConfidence, RehydrateJob, assess_recall_confidence, format_rehydrate_block,
    fuse_rerank_scores, pack_reranked_jobs, select_candidates_for_rerank,
    select_candidates_with_context, select_candidates_with_scorer, select_for_recall,
    select_for_recall_hybrid, select_for_recall_multi_query,
};
pub use store::{OrbitalRecord, OrbitalStore, RecordMeta, RecordPayload, RecordRole};
pub use system::{
    DEFAULT_SYSTEM_SECTION_CHARS, ParsedToolSchema, SystemOverflowSplit,
    extract_tool_content_words, format_tool_directory, parse_system_overflow,
};
