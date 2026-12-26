//! engine_rs: the Rust core of the search engine (Phase 3.5).
//!
//! Reads the segments the Python engine writes (engine_py/segment.py) and will run the search
//! loops (daat / wand / bmw) behind one Python call per query.

pub mod block_cursor;
pub mod blocks;
pub mod cursor;
pub mod delta;
pub mod hnsw;
pub mod scoring;
pub mod search;
pub mod segment;
pub mod topk;
pub mod varint;
pub mod vectors;

#[cfg(feature = "python")]
mod python;
