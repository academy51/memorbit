//! Long-term memory for AI agents and chat agents, with pluggable storage.
//!
//! ```
//! use memorbit::{Memory, Metadata, Scope};
//!
//! let memory = Memory::in_memory();
//! let sam = Scope::user("sam");
//! memory.add("Allergic to peanuts", &sam, Metadata::new())?;
//! let found = memory.search("Any peanuts in this?", &sam, 5)?;
//! assert_eq!(found[0].record.text, "Allergic to peanuts");
//! # Ok::<(), memorbit::Error>(())
//! ```

mod access;
mod error;
mod learn;
#[cfg(feature = "local-embedder")]
mod local;
mod memory;
mod ranking;
mod store;
pub mod stores;
#[doc(hidden)] // Public only for the stores written in Python.
pub mod words;

pub use access::{Access, AccessCheck, Action};
pub use error::{BoxError, Error, Result};
pub use learn::{Learned, Merged, Message, SkipReason, Skipped};
#[cfg(feature = "local-embedder")]
pub use local::download_model;
pub use memory::{AddOptions, Embedder, Memory, Model, UpdateOptions};
pub use ranking::rank_records;
pub use store::{
    Changes, EmbeddingModel, Metadata, NewText, Record, Revision, Scope, SearchResult, Store,
    Unembedded,
};
