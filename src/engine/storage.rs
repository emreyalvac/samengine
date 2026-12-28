use tantivy::schema::Schema;
use tantivy::Index;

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

/// Default zero-disk in-memory storage backed by Tantivy's `RamDirectory`.
#[derive(Debug, Default)]
pub struct RamStorage;

impl IndexStorage for RamStorage {
    fn create_index(&self, _index_name: &str, schema: Schema) -> EngineResult<Index> {
        Ok(Index::create_in_ram(schema))
    }

    fn delete_index(&self, _index_name: &str) -> EngineResult<()> {
        // Dropping the `Index` frees all in-memory buffers automatically.
        Ok(())
    }

    fn mode_name(&self) -> &'static str {
        "in-memory (RamDirectory)"
    }
}
