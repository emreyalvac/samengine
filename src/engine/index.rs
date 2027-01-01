use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockWriteGuard};

use chrono::Utc;
use fxhash::FxHashMap;
use serde_json::{json, Value};
use tantivy::collector::TopDocs;
use tantivy::query::TermQuery;
use tantivy::schema::{IndexRecordOption, Schema, Value as TantivyValue};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Searcher, TantivyDocument, Term};
use tracing::debug;

use crate::engine::filter_cache::SegmentFilterCache;
use crate::engine::storage::IndexStorage;
use crate::error::{EngineError, EngineResult};
use crate::mapping::{json_to_tantivy_doc, DynamicMode, IndexMapping, SchemaFields};
use crate::vector::VectorStore;

#[derive(Debug, Clone, Copy)]
pub struct DocMeta {
    pub version: u64,
    pub seq_no: u64,
    pub primary_term: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ConcurrencyCheck {
    pub if_seq_no: Option<u64>,
    pub if_primary_term: Option<u64>,
}

enum PendingVectorOp {
    Sync(String, Vec<(String, Vec<f32>)>),
    Delete(String),
}

struct WriterState {
    writer: IndexWriter,
    pending_vector_ops: Vec<PendingVectorOp>,
}

/// Lifecycle state of an index.
pub enum IndexLifecycle {
    Pending {
        dynamic: DynamicMode,
        source_enabled: bool,
    },
    Ready(Arc<IndexRuntime>),
}

/// Active Tantivy runtime for a single index.
///
/// Memory & concurrency optimizations:
/// - `doc_versions` maps exact `Box<str>` `_id`s (zero hash collisions, zero-alloc `&str` lookups,
///   full 64-bit `version` and `seq_no`) to provide O(1) existence/version checks so `_bulk` never
///   runs Tantivy searches or unnecessary `delete_term`s.
/// - Read paths NEVER acquire `writer` mutex and skip `uncommitted_docs` when `dirty == false`.
pub struct IndexRuntime {
    pub name: String,
    pub uuid: String,
    pub schema: Schema,
    pub handles: SchemaFields,
    pub mapping: IndexMapping,
    pub index: Index,
    pub reader: IndexReader,
    pub vectors: VectorStore,
    pub filter_cache: Arc<SegmentFilterCache>,
    pub searchable_write_buffer: bool,
    writer: Mutex<WriterState>,
    uncommitted_docs: RwLock<HashMap<String, Option<String>>>,
    doc_versions: RwLock<FxHashMap<Box<str>, (u64, u64)>>,
    seq_counter: AtomicU64,
    dirty: AtomicBool,
    /// Set when an unstaged `?refresh=false` large bulk wrote docs directly to Tantivy without
    /// staging them in `uncommitted_docs`, cleared on the next commit/refresh.
    has_unstaged_writes: AtomicBool,
    /// Monotonically incremented whenever `reader.reload()` publishes a new segment snapshot.
    /// Used by the query cache for lock-free generation-based invalidation.
    reader_generation: AtomicU64,
}

impl IndexRuntime {
    pub fn create(
        name: String,
        mapping: IndexMapping,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
        searchable_write_buffer: bool,
    ) -> EngineResult<Self> {
        Self::create_with_uuid(
            name,
            uuid::Uuid::new_v4().to_string(),
            mapping,
            storage,
            writer_memory_bytes,
            searchable_write_buffer,
        )
    }

    pub fn create_with_uuid(
        name: String,
        uuid: String,
        mapping: IndexMapping,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
        searchable_write_buffer: bool,
    ) -> EngineResult<Self> {
        let (schema, handles) = mapping.build_tantivy_schema();
        let index = storage.create_index(&name, schema.clone())?;
        // Tantivy requires at least 15 MB per indexing thread.
        let writer_threads = (writer_memory_bytes / 15_000_000).clamp(1, 4);
        let writer = index.writer_with_num_threads(writer_threads, writer_memory_bytes)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        let vectors = VectorStore::from_specs(&mapping.vector_fields);

        Ok(Self {
            name,
            uuid,
            schema,
            handles,
            mapping,
            index,
            reader,
            vectors,
            filter_cache: Arc::new(SegmentFilterCache::new(512)),
            searchable_write_buffer,
            writer: Mutex::new(WriterState {
                writer,
                pending_vector_ops: Vec::new(),
            }),
            uncommitted_docs: RwLock::new(HashMap::new()),
            doc_versions: RwLock::new(FxHashMap::default()),
            seq_counter: AtomicU64::new(0),
            dirty: AtomicBool::new(false),
            has_unstaged_writes: AtomicBool::new(false),
            reader_generation: AtomicU64::new(1),
        })
    }

    fn flush_pending_vectors(&self, ops: &mut Vec<PendingVectorOp>) -> EngineResult<()> {
        if ops.is_empty() {
            return Ok(());
        }
        for op in ops.drain(..) {
            match op {
                PendingVectorOp::Sync(id, vecs) => {
                    self.vectors.sync_doc_vectors(&id, &vecs)?;
                }
                PendingVectorOp::Delete(id) => {
                    self.vectors.delete_doc(&id);
                }
            }
        }
        Ok(())
    }

    fn record_vector_sync(
        &self,
        ws: &mut WriterState,
        id: &str,
        vectors: &[(String, Vec<f32>)],
    ) -> EngineResult<()> {
        if self.vectors.is_empty() {
            return Ok(());
        }
        if self.searchable_write_buffer {
            self.vectors.sync_doc_vectors(id, vectors)?;
        } else {
            // Validate upfront so errors return immediately, but defer visibility until commit.
            self.vectors.validate_vectors(vectors)?;
            ws.pending_vector_ops
                .push(PendingVectorOp::Sync(id.to_string(), vectors.to_vec()));
        }
        Ok(())
    }

    fn record_vector_delete(&self, ws: &mut WriterState, id: &str) {
        if self.vectors.is_empty() {
            return;
        }
        if self.searchable_write_buffer {
            self.vectors.delete_doc(id);
        } else {
            ws.pending_vector_ops
                .push(PendingVectorOp::Delete(id.to_string()));
        }
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Fast single-atomic check whether this index currently has uncommitted changes that must be
    /// overlaid during `_search` / `_count`.
    #[inline]
    pub fn has_searchable_buffer(&self) -> bool {
        self.searchable_write_buffer && self.dirty.load(Ordering::Acquire)
    }

    /// Returns the number of entries currently staged in `uncommitted_docs`.
    #[inline]
    pub fn uncommitted_len(&self) -> usize {
        if !self.dirty.load(Ordering::Acquire) {
            return 0;
        }
        self.uncommitted_docs
            .read()
            .map(|g| g.len())
            .unwrap_or(0)
    }

    /// Returns a snapshot of staged uncommitted documents & tombstones (`None` = deleted).
    pub fn uncommitted_snapshot(&self) -> EngineResult<Vec<(String, Option<String>)>> {
        let guard = self
            .uncommitted_docs
            .read()
            .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
        Ok(guard
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect())
    }

    #[inline]
    pub fn reader_generation(&self) -> u64 {
        self.reader_generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn num_segments(&self) -> usize {
        self.reader.searcher().segment_readers().len()
    }

    #[inline]
    fn reload_reader(&self) -> EngineResult<()> {
        self.reader.reload()?;
        self.reader_generation.fetch_add(1, Ordering::AcqRel);
        let live_segs: Vec<tantivy::SegmentId> = self
            .reader
            .searcher()
            .segment_readers()
            .iter()
            .map(|r| r.segment_id())
            .collect();
        self.filter_cache.retain_segments(&live_segs);
        Ok(())
    }

    #[inline]
    pub fn searcher(&self) -> Searcher {
        self.reader.searcher()
    }

    #[inline]
    pub fn is_system_index(&self) -> bool {
        self.name.starts_with('.')
    }

    #[inline]
    pub fn doc_meta(&self, id: &str) -> Option<DocMeta> {
        let (version, seq_no) = self.doc_versions.read().ok()?.get(id).copied()?;
        Some(DocMeta {
            version,
            seq_no,
            primary_term: 1,
        })
    }

    /// Returns live searchable document count (exact tracked live count when dirty with a fully
    /// staged write buffer; committed Tantivy count when clean or when unstaged bulk writes exist).
    pub fn num_docs(&self) -> u64 {
        if self.has_searchable_buffer() && !self.has_unstaged_writes.load(Ordering::Acquire) {
            if let Ok(g) = self.doc_versions.read() {
                return g.len() as u64;
            }
        }
        self.reader.searcher().num_docs()
    }

    /// Lock-free (writer-free) raw `_source` JSON lookup by `_id` (zero JSON parsing).
    pub fn get_doc_raw_source(&self, id: &str) -> EngineResult<Option<String>> {
        let Some(source_field) = self.handles.source_field else {
            return Ok(None);
        };

        if self.dirty.load(Ordering::Acquire) {
            let pending = self
                .uncommitted_docs
                .read()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            if let Some(entry) = pending.get(id) {
                return Ok(entry.clone());
            }
        }

        let searcher = self.reader.searcher();
        let term = Term::from_field_text(self.handles.id_field, id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(1))?;
        if let Some((_, doc_addr)) = top_docs.into_iter().next() {
            let retrieved: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(raw) = retrieved
                .get_first(source_field)
                .and_then(|v| v.as_str())
            {
                return Ok(Some(raw.to_string()));
            }
        }
        Ok(None)
    }

    /// Returns `Some((raw_source_opt, meta))` without parsing `_source` into `serde_json::Value`.
    pub fn get_doc_raw_with_meta(&self, id: &str) -> EngineResult<Option<(Option<String>, DocMeta)>> {
        if !self.mapping.source_enabled {
            let Some(meta) = self.doc_meta(id) else {
                return Ok(None);
            };
            return Ok(Some((None, meta)));
        }

        let Some(raw) = self.get_doc_raw_source(id)? else {
            return Ok(None);
        };
        let meta = self.doc_meta(id).unwrap_or(DocMeta {
            version: 1,
            seq_no: 0,
            primary_term: 1,
        });
        Ok(Some((Some(raw), meta)))
    }

    /// Lock-free (writer-free) single-document lookup by `_id`.
    /// Returns `Ok(None)` when the document does not exist or `_source` is disabled.
    pub fn get_doc_source(&self, id: &str) -> EngineResult<Option<Value>> {
        let Some(raw) = self.get_doc_raw_source(id)? else {
            return Ok(None);
        };
        Ok(Some(crate::simd::parse_json_str(&raw)?))
    }

    /// Returns `Some((source_opt, meta))` if the document exists. When `_source.enabled == false`,
    /// `source_opt` is `None` while the document still resolves as found.
    pub fn get_doc_with_meta(&self, id: &str) -> EngineResult<Option<(Option<Value>, DocMeta)>> {
        if !self.mapping.source_enabled {
            let Some(meta) = self.doc_meta(id) else {
                return Ok(None);
            };
            return Ok(Some((None, meta)));
        }

        let Some(src) = self.get_doc_source(id)? else {
            return Ok(None);
        };
        let meta = self.doc_meta(id).unwrap_or(DocMeta {
            version: 1,
            seq_no: 0,
            primary_term: 1,
        });
        Ok(Some((Some(src), meta)))
    }

    pub fn doc_exists(&self, id: &str) -> EngineResult<bool> {
        let guard = self
            .doc_versions
            .read()
            .map_err(|_| EngineError::Internal("doc_versions lock poisoned".to_string()))?;
        Ok(guard.contains_key(id))
    }

    fn verify_concurrency(&self, id: &str, check: ConcurrencyCheck) -> EngineResult<()> {
        if check.if_seq_no.is_none() && check.if_primary_term.is_none() {
            return Ok(());
        }
        let Some(cur) = self.doc_meta(id) else {
            return Err(EngineError::VersionConflict(format!(
                "[{}]: version conflict, document does not exist",
                id
            )));
        };
        if let Some(expected_seq) = check.if_seq_no {
            if cur.seq_no != expected_seq {
                return Err(EngineError::VersionConflict(format!(
                    "[{}]: version conflict, required seqNo [{}], current seqNo [{}]",
                    id, expected_seq, cur.seq_no
                )));
            }
        }
        if let Some(expected_term) = check.if_primary_term {
            if cur.primary_term != expected_term {
                return Err(EngineError::VersionConflict(format!(
                    "[{}]: version conflict, required primary term [{}], current primary term [{}]",
                    id, expected_term, cur.primary_term
                )));
            }
        }
        Ok(())
    }

    #[inline]
    fn record_doc_version(&self, id: &str) -> EngineResult<(bool, DocMeta)> {
        let seq_no = self.seq_counter.fetch_add(1, Ordering::Relaxed);
        let mut versions = self
            .doc_versions
            .write()
            .map_err(|_| EngineError::Internal("doc_versions lock poisoned".to_string()))?;
        let (existed, version) = if let Some(entry) = versions.get_mut(id) {
            entry.0 = entry.0.saturating_add(1);
            entry.1 = seq_no;
            (true, entry.0)
        } else {
            versions.insert(id.into(), (1, seq_no));
            (false, 1)
        };
        Ok((
            existed,
            DocMeta {
                version,
                seq_no,
                primary_term: 1,
            },
        ))
    }

    #[inline]
    fn remove_doc_version(&self, id: &str) -> EngineResult<(bool, DocMeta)> {
        let seq_no = self.seq_counter.fetch_add(1, Ordering::Relaxed);
        let mut versions = self
            .doc_versions
            .write()
            .map_err(|_| EngineError::Internal("doc_versions lock poisoned".to_string()))?;
        match versions.remove(id) {
            Some((prev_ver, _)) => Ok((
                true,
                DocMeta {
                    version: prev_ver.saturating_add(1),
                    seq_no,
                    primary_term: 1,
                },
            )),
            None => Ok((
                false,
                DocMeta {
                    version: 1,
                    seq_no,
                    primary_term: 1,
                },
            )),
        }
    }

    pub fn upsert_doc(
        &self,
        id: &str,
        source: &Value,
        refresh_immediately: bool,
    ) -> EngineResult<(bool, DocMeta)> {
        self.upsert_doc_checked(id, source, refresh_immediately, ConcurrencyCheck::default())
    }

    pub fn upsert_doc_checked(
        &self,
        id: &str,
        source: &Value,
        refresh_immediately: bool,
        check: ConcurrencyCheck,
    ) -> EngineResult<(bool, DocMeta)> {
        let need_raw = self.mapping.source_enabled
            || (self.searchable_write_buffer && !refresh_immediately);
        let raw_source = if need_raw {
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?
        } else {
            String::new()
        };
        let (doc, unknown_fields, doc_vectors) =
            json_to_tantivy_doc(id, source, &raw_source, &self.mapping, &self.handles)?;
        if !unknown_fields.is_empty() {
            debug!(
                index = %self.name,
                id = %id,
                ?unknown_fields,
                "unmapped fields preserved in _source"
            );
        }

        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        self.verify_concurrency(id, check)?;
        if !self.vectors.is_empty() {
            self.vectors.validate_vectors(&doc_vectors)?;
        }
        let existed = self
            .doc_versions
            .read()
            .map_err(|_| EngineError::Internal("doc_versions lock poisoned".to_string()))?
            .contains_key(id);

        if existed {
            let id_term = Term::from_field_text(self.handles.id_field, id);
            ws.writer.delete_term(id_term);
        }
        ws.writer.add_document(doc)?;
        self.record_vector_sync(&mut ws, id, &doc_vectors)?;
        let (_, meta) = self.record_doc_version(id)?;

        if refresh_immediately {
            ws.writer.commit()?;
            self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
            self.reload_reader()?;
            self.dirty.store(false, Ordering::Release);
            self.has_unstaged_writes.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            if self.mapping.source_enabled || self.searchable_write_buffer {
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                pending.insert(id.to_string(), Some(raw_source));
            }
            self.dirty.store(true, Ordering::Release);
        }

        Ok((existed, meta))
    }

    pub fn create_doc(
        &self,
        id: &str,
        source: &Value,
        refresh_immediately: bool,
    ) -> EngineResult<DocMeta> {
        let need_raw = self.mapping.source_enabled
            || (self.searchable_write_buffer && !refresh_immediately);
        let raw_source = if need_raw {
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?
        } else {
            String::new()
        };
        let (doc, _, doc_vectors) =
            json_to_tantivy_doc(id, source, &raw_source, &self.mapping, &self.handles)?;

        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        if self.doc_exists(id)? {
            return Err(EngineError::VersionConflict(format!(
                "[{}]: version conflict, document already exists (current version [{}])",
                id,
                self.doc_meta(id).map(|m| m.version).unwrap_or(1)
            )));
        }

        if !self.vectors.is_empty() {
            self.vectors.validate_vectors(&doc_vectors)?;
        }
        ws.writer.add_document(doc)?;
        self.record_vector_sync(&mut ws, id, &doc_vectors)?;
        let (_, meta) = self.record_doc_version(id)?;

        if refresh_immediately {
            ws.writer.commit()?;
            self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
            self.reload_reader()?;
            self.dirty.store(false, Ordering::Release);
            self.has_unstaged_writes.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            if self.mapping.source_enabled || self.searchable_write_buffer {
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                pending.insert(id.to_string(), Some(raw_source));
            }
            self.dirty.store(true, Ordering::Release);
        }

        Ok(meta)
    }

    pub fn partial_update_doc(
        &self,
        id: &str,
        patch_doc: &Value,
        doc_as_upsert: bool,
        refresh_immediately: bool,
        check: ConcurrencyCheck,
    ) -> EngineResult<(bool, DocMeta, Value)> {
        if !self.mapping.source_enabled {
            return Err(EngineError::IllegalArgument(
                "cannot perform partial update when _source is disabled".to_string(),
            ));
        }

        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        self.verify_concurrency(id, check)?;

        let (merged, existed) = match self.get_doc_source(id)? {
            Some(mut existing) => {
                merge_json_objects(&mut existing, patch_doc);
                (existing, true)
            }
            None if doc_as_upsert => (patch_doc.clone(), false),
            None => {
                return Err(EngineError::DocumentMissing(format!(
                    "[{}]: document missing",
                    id
                )));
            }
        };

        let raw_source =
            serde_json::to_string(&merged).map_err(|e| EngineError::Internal(e.to_string()))?;
        let (doc, _, doc_vectors) =
            json_to_tantivy_doc(id, &merged, &raw_source, &self.mapping, &self.handles)?;

        if !self.vectors.is_empty() {
            self.vectors.validate_vectors(&doc_vectors)?;
        }
        if existed {
            let id_term = Term::from_field_text(self.handles.id_field, id);
            ws.writer.delete_term(id_term);
        }
        ws.writer.add_document(doc)?;
        self.record_vector_sync(&mut ws, id, &doc_vectors)?;
        let (_, meta) = self.record_doc_version(id)?;

        if refresh_immediately {
            ws.writer.commit()?;
            self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
            self.reload_reader()?;
            self.dirty.store(false, Ordering::Release);
            self.has_unstaged_writes.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.insert(id.to_string(), Some(raw_source));
            self.dirty.store(true, Ordering::Release);
        }

        Ok((existed, meta, merged))
    }

    pub fn delete_doc(&self, id: &str, refresh_immediately: bool) -> EngineResult<(bool, DocMeta)> {
        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        if !self.doc_exists(id)? {
            let seq_no = self.seq_counter.fetch_add(1, Ordering::Relaxed);
            return Ok((
                false,
                DocMeta {
                    version: 1,
                    seq_no,
                    primary_term: 1,
                },
            ));
        }

        // Stage tombstone before removing from `doc_versions` so concurrent readers never observe
        // a torn state where `doc_exists` is false while `get_doc_raw_source` still sees the doc.
        if !refresh_immediately && (self.mapping.source_enabled || self.searchable_write_buffer) {
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.insert(id.to_string(), None);
            self.dirty.store(true, Ordering::Release);
        }

        let (_, meta) = self.remove_doc_version(id)?;

        let id_term = Term::from_field_text(self.handles.id_field, id);
        ws.writer.delete_term(id_term);
        self.record_vector_delete(&mut ws, id);

        if refresh_immediately {
            ws.writer.commit()?;
            self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
            self.reload_reader()?;
            self.dirty.store(false, Ordering::Release);
            self.has_unstaged_writes.store(false, Ordering::Release);
            let mut pending = self
                .uncommitted_docs
                .write()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            pending.clear();
        } else {
            self.dirty.store(true, Ordering::Release);
        }

        Ok((true, meta))
    }

    /// Execute a batch of bulk mutations under a single writer lock & single `doc_versions` lock.
    pub fn execute_bulk_batch<F, R>(&self, f: F) -> EngineResult<R>
    where
        F: FnOnce(&mut BulkWriterContext<'_>) -> R,
    {
        self.execute_bulk_batch_with_commit(true, f)
    }

    pub fn execute_bulk_batch_with_commit<F, R>(
        &self,
        commit_at_end: bool,
        f: F,
    ) -> EngineResult<R>
    where
        F: FnOnce(&mut BulkWriterContext<'_>) -> R,
    {
        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;
        let versions = self
            .doc_versions
            .write()
            .map_err(|_| EngineError::Internal("doc_versions lock poisoned".to_string()))?;

        let mut ctx = BulkWriterContext {
            runtime: self,
            ws: &mut ws,
            versions,
            commit_at_end,
            staged_docs: HashMap::new(),
            evicted_docs: Vec::new(),
            has_unstaged: false,
            mutated: false,
        };

        let result = f(&mut ctx);
        let mutated = ctx.mutated;
        let has_unstaged = ctx.has_unstaged;
        let staged_docs = std::mem::take(&mut ctx.staged_docs);
        let evicted_docs = std::mem::take(&mut ctx.evicted_docs);
        drop(ctx);

        if commit_at_end {
            if mutated || self.dirty.load(Ordering::Acquire) {
                ws.writer.commit()?;
                self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
                self.reload_reader()?;
                self.dirty.store(false, Ordering::Release);
                self.has_unstaged_writes.store(false, Ordering::Release);
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                pending.clear();
            }
        } else if mutated {
            if has_unstaged {
                self.has_unstaged_writes.store(true, Ordering::Release);
            }
            if (!staged_docs.is_empty() || !evicted_docs.is_empty())
                && (self.mapping.source_enabled || self.searchable_write_buffer)
            {
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                if !evicted_docs.is_empty() && !pending.is_empty() {
                    // Replace previously staged entries with tombstones so an older committed
                    // document cannot resurface while the newer unstaged write awaits refresh.
                    for id in evicted_docs {
                        if let Some(slot) = pending.get_mut(&id) {
                            *slot = None;
                        }
                    }
                }
                pending.extend(staged_docs);
            }
            self.dirty.store(true, Ordering::Release);
        }

        Ok(result)
    }

    pub fn refresh(&self) -> EngineResult<()> {
        if self.dirty.load(Ordering::Acquire) {
            let mut ws = self
                .writer
                .lock()
                .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;
            if self.dirty.load(Ordering::Acquire) {
                ws.writer.commit()?;
                self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
                self.reload_reader()?;
                self.dirty.store(false, Ordering::Release);
                self.has_unstaged_writes.store(false, Ordering::Release);
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                pending.clear();
                return Ok(());
            }
        }
        self.reload_reader()?;
        Ok(())
    }

    pub fn refresh_if_dirty(&self) -> EngineResult<bool> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.refresh()?;
        Ok(true)
    }

    /// Commits pending changes and merges searchable segments down to `max_num_segments`
    /// (default `1`), reducing segment fan-out, search latency, and memory overhead.
    pub fn force_merge(&self, max_num_segments: usize) -> EngineResult<()> {
        let target = max_num_segments.max(1);
        let mut ws = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        if self.dirty.load(Ordering::Acquire) {
            ws.writer.commit()?;
            self.flush_pending_vectors(&mut ws.pending_vector_ops)?;
            // Reload reader BEFORE clearing dirty/uncommitted_docs so readers never lose visibility
            // of freshly committed writes while the merge runs!
            self.reload_reader()?;
            self.dirty.store(false, Ordering::Release);
            self.has_unstaged_writes.store(false, Ordering::Release);
            let mut pending = self
                .uncommitted_docs
                .write()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            pending.clear();
        }

        // Retry cleanly if Tantivy's background merge policy concurrently claimed one of the
        // listed segment IDs right before `writer.merge()` ran.
        for attempt in 0..8 {
            let segment_ids = self.index.searchable_segment_ids()?;
            if segment_ids.len() <= target {
                break;
            }
            let merge_count = segment_ids.len() - target + 1;
            let to_merge = &segment_ids[..merge_count];
            if to_merge.len() < 2 {
                break;
            }
            match ws.writer.merge(to_merge).wait() {
                Ok(_) => {
                    ws.writer.commit()?;
                    break;
                }
                Err(tantivy::TantivyError::InvalidArgument(_)) if attempt + 1 < 8 => {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    continue;
                }
                Err(e) => {
                    return Err(EngineError::Internal(format!("force merge failed: {e}")));
                }
            }
        }

        self.reload_reader()?;
        // Release old pre-merge segment buffers immediately in RamDirectory and compact HNSW tombstones.
        let _ = ws.writer.garbage_collect_files().wait();
        self.vectors.compact();
        Ok(())
    }

    /// Exports a paginated slice of live `(doc_id, raw_source_json)` pairs from committed
    /// segments overlaid with uncommitted writes/deletes. Used by cluster shard rebalancing.
    pub fn export_docs_page(
        &self,
        offset: usize,
        limit: usize,
    ) -> EngineResult<(Vec<(String, String)>, bool)> {
        let Some(sf) = self.handles.source_field else {
            return Ok((Vec::new(), false));
        };
        let snap = if self.dirty.load(Ordering::Acquire) {
            self.uncommitted_snapshot()?
        } else {
            Vec::new()
        };
        let shadowed: std::collections::HashSet<&str> =
            snap.iter().map(|(id, _)| id.as_str()).collect();

        let searcher = self.searcher();
        let mut out = Vec::with_capacity(limit.min(4096));
        let mut seen = 0usize;
        let mut has_more = false;

        'outer: for (seg_ord, seg_reader) in searcher.segment_readers().iter().enumerate() {
            let store_reader = seg_reader
                .get_store_reader(16)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            for doc_id in 0..seg_reader.max_doc() {
                if seg_reader.is_deleted(doc_id) {
                    continue;
                }
                let doc: TantivyDocument = store_reader.get(doc_id)?;
                let Some(id) = doc.get_first(self.handles.id_field).and_then(|v| v.as_str()) else {
                    continue;
                };
                if shadowed.contains(id) {
                    continue;
                }
                let Some(raw) = doc.get_first(sf).and_then(|v| v.as_str()) else {
                    continue;
                };
                if seen >= offset {
                    if out.len() < limit {
                        out.push((id.to_string(), raw.to_string()));
                    } else {
                        has_more = true;
                        break 'outer;
                    }
                }
                seen += 1;
                let _ = seg_ord;
            }
        }

        if !has_more {
            for (id, raw_opt) in snap {
                let Some(raw) = raw_opt else {
                    continue;
                };
                if seen >= offset {
                    if out.len() < limit {
                        out.push((id, raw));
                    } else {
                        has_more = true;
                        break;
                    }
                }
                seen += 1;
            }
        }

        Ok((out, has_more))
    }
}

pub struct BulkWriterContext<'a> {
    runtime: &'a IndexRuntime,
    ws: &'a mut WriterState,
    versions: RwLockWriteGuard<'a, FxHashMap<Box<str>, (u64, u64)>>,
    commit_at_end: bool,
    staged_docs: HashMap<String, Option<String>>,
    evicted_docs: Vec<String>,
    has_unstaged: bool,
    mutated: bool,
}

impl<'a> BulkWriterContext<'a> {
    #[inline]
    pub fn reserve_capacity(&mut self, additional: usize) {
        self.versions.reserve(additional);
    }

    /// Fast O(1) existence check using the locked exact `doc_versions` table (zero Tantivy searches!).
    #[inline]
    fn record_version(&mut self, id: &str) -> (bool, DocMeta) {
        let seq_no = self.runtime.seq_counter.fetch_add(1, Ordering::Relaxed);
        let (existed, version) = if let Some(entry) = self.versions.get_mut(id) {
            entry.0 = entry.0.saturating_add(1);
            entry.1 = seq_no;
            (true, entry.0)
        } else {
            self.versions.insert(id.into(), (1, seq_no));
            (false, 1)
        };
        (
            existed,
            DocMeta {
                version,
                seq_no,
                primary_term: 1,
            },
        )
    }

    pub fn get_current_doc(&self, id: &str) -> EngineResult<Option<Value>> {
        if let Some(entry) = self.staged_docs.get(id) {
            return match entry {
                Some(raw) => Ok(Some(crate::simd::parse_json_str(raw)?)),
                None => Ok(None),
            };
        }
        if !self.versions.contains_key(id) {
            return Ok(None);
        }
        self.runtime.get_doc_source(id)
    }

    /// Fastest bulk write path: accepts a pre-built `TantivyDocument` (built in parallel outside
    /// the writer lock!), checks existence in O(1), skips `delete_term` for new IDs, and appends.
    #[inline]
    pub fn upsert_prebuilt(
        &mut self,
        id: &str,
        doc: TantivyDocument,
        vectors: &[(String, Vec<f32>)],
        stage_raw: Option<&str>,
    ) -> EngineResult<(bool, DocMeta)> {
        if !self.runtime.vectors.is_empty() {
            self.runtime.vectors.validate_vectors(vectors)?;
        }
        let existed = self.versions.contains_key(id);
        if existed {
            let id_term = Term::from_field_text(self.runtime.handles.id_field, id);
            self.ws.writer.delete_term(id_term);
        }
        self.ws.writer.add_document(doc)?;
        self.runtime.record_vector_sync(self.ws, id, vectors)?;
        let (_, meta) = self.record_version(id);
        if !self.commit_at_end {
            if let Some(raw) = stage_raw {
                self.staged_docs.insert(id.to_string(), Some(raw.to_string()));
            } else {
                self.staged_docs.remove(id);
                self.has_unstaged = true;
                if self.runtime.dirty.load(Ordering::Acquire) {
                    self.evicted_docs.push(id.to_string());
                }
            }
        }
        self.mutated = true;
        Ok((existed, meta))
    }

    pub fn create_prebuilt(
        &mut self,
        id: &str,
        doc: TantivyDocument,
        vectors: &[(String, Vec<f32>)],
        stage_raw: Option<&str>,
    ) -> EngineResult<DocMeta> {
        if self.versions.contains_key(id) {
            return Err(EngineError::VersionConflict(format!(
                "[{}]: document already exists",
                id
            )));
        }
        let (_, meta) = self.upsert_prebuilt(id, doc, vectors, stage_raw)?;
        Ok(meta)
    }

    pub fn upsert(&mut self, id: &str, source: &Value) -> EngineResult<(bool, DocMeta)> {
        let raw_source =
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?;
        let (doc, _, vectors) = json_to_tantivy_doc(
            id,
            source,
            &raw_source,
            &self.runtime.mapping,
            &self.runtime.handles,
        )?;
        let stage = if !self.commit_at_end && self.staged_docs.len() < 10_000 {
            Some(raw_source.as_str())
        } else {
            None
        };
        self.upsert_prebuilt(id, doc, &vectors, stage)
    }

    pub fn delete(&mut self, id: &str) -> EngineResult<(bool, DocMeta)> {
        let seq_no = self.runtime.seq_counter.fetch_add(1, Ordering::Relaxed);
        let Some((prev_ver, _)) = self.versions.remove(id) else {
            return Ok((
                false,
                DocMeta {
                    version: 1,
                    seq_no,
                    primary_term: 1,
                },
            ));
        };
        let id_term = Term::from_field_text(self.runtime.handles.id_field, id);
        self.ws.writer.delete_term(id_term);
        self.runtime.record_vector_delete(self.ws, id);
        if !self.commit_at_end {
            self.staged_docs.insert(id.to_string(), None);
        }
        self.mutated = true;
        Ok((
            true,
            DocMeta {
                version: prev_ver.saturating_add(1),
                seq_no,
                primary_term: 1,
            },
        ))
    }
}

/// Wrapper supporting deferred schema initialization on first document write, plus ES metadata.
pub struct ManagedIndex {
    pub name: String,
    pub uuid: String,
    pub creation_date_ms: i64,
    pub settings: RwLock<Value>,
    lifecycle: RwLock<IndexLifecycle>,
}

impl ManagedIndex {
    pub fn new_ready(runtime: IndexRuntime, settings: Option<Value>) -> Self {
        let name = runtime.name.clone();
        let uuid = runtime.uuid.clone();
        let creation_date_ms = Utc::now().timestamp_millis();
        let merged_settings = build_default_settings(&name, &uuid, creation_date_ms, settings);
        Self {
            name,
            uuid,
            creation_date_ms,
            settings: RwLock::new(merged_settings),
            lifecycle: RwLock::new(IndexLifecycle::Ready(Arc::new(runtime))),
        }
    }

    pub fn new_pending(
        name: String,
        dynamic: DynamicMode,
        source_enabled: bool,
        settings: Option<Value>,
    ) -> Self {
        let uuid = uuid::Uuid::new_v4().to_string();
        let creation_date_ms = Utc::now().timestamp_millis();
        let merged_settings = build_default_settings(&name, &uuid, creation_date_ms, settings);
        Self {
            name,
            uuid,
            creation_date_ms,
            settings: RwLock::new(merged_settings),
            lifecycle: RwLock::new(IndexLifecycle::Pending {
                dynamic,
                source_enabled,
            }),
        }
    }

    pub fn settings_json(&self) -> Value {
        self.settings
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| json!({}))
    }

    pub fn update_settings(&self, patch: &Value) {
        if let Ok(mut guard) = self.settings.write() {
            if let Some(patch_obj) = patch.as_object() {
                if let Some(idx_obj) = guard.get_mut("index").and_then(|v| v.as_object_mut()) {
                    for (k, v) in patch_obj {
                        let key = k.strip_prefix("index.").unwrap_or(k);
                        if key == "index" {
                            if let Some(inner) = v.as_object() {
                                for (ik, iv) in inner {
                                    idx_obj.insert(ik.clone(), iv.clone());
                                }
                            }
                        } else {
                            idx_obj.insert(key.to_string(), v.clone());
                        }
                    }
                }
            }
        }
    }

    pub fn runtime_if_ready(&self) -> EngineResult<Option<Arc<IndexRuntime>>> {
        let guard = self
            .lifecycle
            .read()
            .map_err(|_| EngineError::Internal("index lifecycle lock poisoned".to_string()))?;
        match &*guard {
            IndexLifecycle::Pending { .. } => Ok(None),
            IndexLifecycle::Ready(rt) => Ok(Some(Arc::clone(rt))),
        }
    }

    /// Applies an explicit `PUT /_mapping` spec to a `Pending` index (initializing its runtime
    /// immediately if `properties` were supplied, or updating `dynamic`/`_source` defaults).
    /// Returns `Ok(Some(rt))` if the index was already initialized so callers can validate schema
    /// immutability against the existing runtime.
    pub fn apply_mapping_if_pending(
        &self,
        spec: &crate::models::MappingsSpec,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
        searchable_write_buffer: bool,
    ) -> EngineResult<Option<Arc<IndexRuntime>>> {
        if let Some(rt) = self.runtime_if_ready()? {
            return Ok(Some(rt));
        }

        let mut guard = self
            .lifecycle
            .write()
            .map_err(|_| EngineError::Internal("index lifecycle lock poisoned".to_string()))?;
        match &mut *guard {
            IndexLifecycle::Ready(rt) => Ok(Some(Arc::clone(rt))),
            IndexLifecycle::Pending {
                dynamic,
                source_enabled,
            } => {
                let effective_dynamic = if spec.dynamic.is_some() {
                    IndexMapping::dynamic_from_spec(Some(spec))?
                } else {
                    *dynamic
                };
                let effective_source = if spec._source.is_some() {
                    IndexMapping::source_enabled_from_spec(Some(spec))
                } else {
                    *source_enabled
                };
                if let Some(mut mapping) = IndexMapping::from_spec(Some(spec))? {
                    mapping.dynamic = effective_dynamic;
                    mapping.source_enabled = effective_source;
                    let rt = Arc::new(IndexRuntime::create_with_uuid(
                        self.name.clone(),
                        self.uuid.clone(),
                        mapping,
                        storage,
                        writer_memory_bytes,
                        searchable_write_buffer,
                    )?);
                    *guard = IndexLifecycle::Ready(rt);
                } else {
                    *dynamic = effective_dynamic;
                    *source_enabled = effective_source;
                }
                Ok(None)
            }
        }
    }

    pub fn get_or_init_runtime(
        &self,
        first_doc: &Value,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
        searchable_write_buffer: bool,
    ) -> EngineResult<Arc<IndexRuntime>> {
        if let Some(rt) = self.runtime_if_ready()? {
            return Ok(rt);
        }

        let mut guard = self
            .lifecycle
            .write()
            .map_err(|_| EngineError::Internal("index lifecycle lock poisoned".to_string()))?;
        match &*guard {
            IndexLifecycle::Ready(rt) => Ok(Arc::clone(rt)),
            IndexLifecycle::Pending {
                dynamic,
                source_enabled,
            } => {
                let mapping =
                    IndexMapping::infer_from_document(first_doc, *dynamic, *source_enabled)?;
                let rt = Arc::new(IndexRuntime::create_with_uuid(
                    self.name.clone(),
                    self.uuid.clone(),
                    mapping,
                    storage,
                    writer_memory_bytes,
                    searchable_write_buffer,
                )?);
                *guard = IndexLifecycle::Ready(Arc::clone(&rt));
                Ok(rt)
            }
        }
    }
}

fn build_default_settings(
    name: &str,
    uuid: &str,
    creation_date_ms: i64,
    user_settings: Option<Value>,
) -> Value {
    let mut index_obj = serde_json::Map::new();
    index_obj.insert("provided_name".to_string(), json!(name));
    index_obj.insert(
        "creation_date".to_string(),
        json!(creation_date_ms.to_string()),
    );
    index_obj.insert("number_of_shards".to_string(), json!("1"));
    index_obj.insert("number_of_replicas".to_string(), json!("0"));
    index_obj.insert("uuid".to_string(), json!(uuid));
    index_obj.insert("version".to_string(), json!({ "created": "7100299" }));

    if let Some(Value::Object(map)) = user_settings {
        for (k, v) in map {
            if k == "index" {
                if let Value::Object(inner) = v {
                    for (ik, iv) in inner {
                        index_obj.insert(ik, iv);
                    }
                }
            } else {
                let clean = k.strip_prefix("index.").unwrap_or(&k).to_string();
                index_obj.insert(clean, v);
            }
        }
    }

    json!({ "index": Value::Object(index_obj) })
}

pub fn merge_json_objects(target: &mut Value, patch: &Value) {
    if let (Value::Object(t_map), Value::Object(p_map)) = (target, patch) {
        for (k, v) in p_map {
            match (t_map.get_mut(k), v) {
                (Some(existing @ Value::Object(_)), Value::Object(_)) => {
                    merge_json_objects(existing, v);
                }
                _ => {
                    t_map.insert(k.clone(), v.clone());
                }
            }
        }
    }
}
