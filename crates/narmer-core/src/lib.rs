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
    DenseScorer, FrequencySketch, OrbitalRecord, OrbitalStore, RecordMeta, RecordPayload,
    RecordRole, RehydrateJob, StatementUnit, format_rehydrate_block,
};
pub use rope::RopeTable;
pub use session::{
    NarmerSession, RehydratedToken, Rehydrator, SessionInitError, SessionStats, TurnPrep,
};
