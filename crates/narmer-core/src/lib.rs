//! `narmer-core`: Engine-agnostic fixed-memory long-context KV field & orbital recall.

pub mod codebook;
pub mod config;
pub mod field;
pub mod frame;
pub mod orbital;
pub mod rope;
pub mod session;

pub use config::{ConfigError, NarmerConfig, OperatingMode, RopeLayout};
pub use field::{ExactKv, HeadField, MaterializedFrame, SemanticField, SlotKind, Well, WindowEntry};
pub use frame::{FramePlan, compute_frame_plan};
pub use orbital::{
    FrequencySketch, OrbitalRecord, OrbitalStore, RecordMeta, RecordPayload, RehydrateJob,
    StatementUnit,
};
pub use rope::RopeTable;
pub use session::{NarmerSession, RehydratedToken, Rehydrator, SessionInitError, SessionStats, TurnPrep};
