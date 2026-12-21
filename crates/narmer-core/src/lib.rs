//! `narmer-core`: Engine-agnostic fixed-memory long-context KV field & orbital recall.

mod checkpoint;
pub mod codebook;
mod codec;
pub mod config;
pub mod field;
mod field_spill;
pub mod frame;
pub mod orbital;
pub mod pool;
pub mod rope;
pub mod session;

pub use config::{ConfigError, NarmerConfig, OperatingMode, ResidencyTier, RopeLayout};
pub use field::{
    ExactKv, HeadField, MaterializedFrame, SemanticField, SlotKind, Well, WindowEntry,
};
pub use frame::{FramePlan, compute_frame_plan};
pub use orbital::{
    DEFAULT_SYSTEM_SECTION_CHARS, DenseScorer, FrequencySketch, OrbitalRecord, OrbitalStore,
    ParsedToolSchema, RecallConfidence, RecordMeta, RecordPayload, RecordRole, RehydrateJob,
    StatementUnit, SystemOverflowSplit, assess_recall_confidence, format_rehydrate_block,
    format_tool_directory, parse_system_overflow,
};
pub use rope::RopeTable;
pub use session::{
    NarmerSession, RehydratedToken, Rehydrator, SessionInitError, SessionStats, TurnPrep,
};
