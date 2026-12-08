pub mod ffi;

/// Configuration thresholds for vector-driven chunk boundary detection.
#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    pub delta_threshold: f32,
    pub min_chunk_size: usize,
    pub max_chunk_size: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            delta_threshold: 25.0,
            min_chunk_size: 128,
            max_chunk_size: 16384,
        }
    }
}
