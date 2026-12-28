use tantivy::schema::Schema;
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::{Index, IndexSettings};

use crate::error::EngineResult;

/// Storage backend abstraction isolating index creation and lifecycle from the query engine.
///
/// Future extensions:
/// - `MmapStorage`: backed by `tantivy::directory::MmapDirectory` on local disk.
/// - `DurableStorage`: wraps `RamStorage` or `MmapStorage` with an append-only Write-Ahead Log
///   (WAL) + periodic segment/document snapshots for fast crash recovery.
pub trait IndexStorage: Send + Sync {
    fn create_index(&self, index_name: &str, schema: Schema) -> EngineResult<Index>;
    fn delete_index(&self, index_name: &str) -> EngineResult<()>;
    fn mode_name(&self) -> &'static str;
}

/// Default zero-disk in-memory storage backed by Tantivy's `RamDirectory` with Zstd level-1
/// docstore compression (significantly lower RAM usage for JSON `_source` blocks than LZ4).
#[derive(Debug, Default)]
pub struct RamStorage;

impl IndexStorage for RamStorage {
    fn create_index(&self, _index_name: &str, schema: Schema) -> EngineResult<Index> {
        let settings = IndexSettings {
            docstore_compression: Compressor::Zstd(ZstdCompressor {
                compression_level: Some(1),
            }),
            ..IndexSettings::default()
        };
        let index = Index::builder()
            .schema(schema)
            .settings(settings)
            .create_in_ram()?;
        Ok(index)
    }

    fn delete_index(&self, _index_name: &str) -> EngineResult<()> {
        Ok(())
    }

    fn mode_name(&self) -> &'static str {
        "in-memory (RamDirectory + Zstd)"
    }
}
