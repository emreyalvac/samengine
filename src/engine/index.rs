use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use chrono::Utc;
use serde_json::{json, Value};
use tantivy::collector::TopDocs;
use tantivy::query::TermQuery;
use tantivy::schema::{IndexRecordOption, Schema, Value as TantivyValue};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Searcher, TantivyDocument, Term};
use tracing::debug;

use crate::engine::storage::IndexStorage;
use crate::error::{EngineError, EngineResult};
use crate::mapping::{json_to_tantivy_doc, DynamicMode, IndexMapping, SchemaFields};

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

/// Lifecycle state of an index.
///
/// When an index is created without explicit `mappings.properties`, it starts in `Pending`
/// until the first document arrives to infer its immutable Tantivy schema.
pub enum IndexLifecycle {
    Pending { dynamic: DynamicMode },
    Ready(Arc<IndexRuntime>),
}

/// Active Tantivy runtime for a single index.
///
/// Concurrency invariants:
/// - Read paths (`searcher()`, `get_doc_with_meta()`) NEVER acquire `writer` mutex.
/// - `reader` uses `ReloadPolicy::Manual` and exposes lock-free MVCC snapshots.
/// - `uncommitted_docs` provides real-time `GET _doc/{id}` visibility between writes and commits
///   without forcing a `commit()` on every single document write.
pub struct IndexRuntime {
    pub name: String,
    pub schema: Schema,
    pub handles: SchemaFields,
    pub mapping: IndexMapping,
    pub index: Index,
    pub reader: IndexReader,
    writer: Mutex<IndexWriter>,
    uncommitted_docs: RwLock<HashMap<String, Option<String>>>,
    doc_versions: RwLock<HashMap<String, DocMeta>>,
    seq_counter: AtomicU64,
    dirty: AtomicBool,
}

impl IndexRuntime {
    pub fn create(
        name: String,
        mapping: IndexMapping,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
    ) -> EngineResult<Self> {
        let (schema, handles) = mapping.build_tantivy_schema();
        let index = storage.create_index(&name, schema.clone())?;
        let writer = index.writer(writer_memory_bytes)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            name,
            schema,
            handles,
            mapping,
            index,
            reader,
            writer: Mutex::new(writer),
            uncommitted_docs: RwLock::new(HashMap::new()),
            doc_versions: RwLock::new(HashMap::new()),
            seq_counter: AtomicU64::new(0),
            dirty: AtomicBool::new(false),
        })
    }

    pub fn searcher(&self) -> Searcher {
        self.reader.searcher()
    }

    pub fn is_system_index(&self) -> bool {
        self.name.starts_with('.')
    }

    pub fn doc_meta(&self, id: &str) -> Option<DocMeta> {
        self.doc_versions.read().ok()?.get(id).copied()
    }

    pub fn num_docs(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    /// Lock-free (writer-free) single-document lookup by `_id`.
    /// Checks the uncommitted real-time buffer first, then falls back to the latest committed reader.
    pub fn get_doc_source(&self, id: &str) -> EngineResult<Option<Value>> {
        {
            let pending = self
                .uncommitted_docs
                .read()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            if let Some(entry) = pending.get(id) {
                return match entry {
                    Some(raw) => {
                        let parsed: Value = serde_json::from_str(raw)
                            .map_err(|e| EngineError::Internal(e.to_string()))?;
                        Ok(Some(parsed))
                    }
                    None => Ok(None),
                };
            }
        }

        let searcher = self.reader.searcher();
        let term = Term::from_field_text(self.handles.id_field, id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(1))?;
        if let Some((_, doc_addr)) = top_docs.into_iter().next() {
            let retrieved: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(raw) = retrieved
                .get_first(self.handles.source_field)
                .and_then(|v| v.as_str())
            {
                let parsed: Value = serde_json::from_str(raw)
                    .map_err(|e| EngineError::Internal(e.to_string()))?;
                return Ok(Some(parsed));
            }
        }
        Ok(None)
    }

    pub fn get_doc_with_meta(&self, id: &str) -> EngineResult<Option<(Value, DocMeta)>> {
        let Some(src) = self.get_doc_source(id)? else {
            return Ok(None);
        };
        let meta = self.doc_meta(id).unwrap_or(DocMeta {
            version: 1,
            seq_no: 0,
            primary_term: 1,
        });
        Ok(Some((src, meta)))
    }

    pub fn doc_exists(&self, id: &str) -> EngineResult<bool> {
        Ok(self.get_doc_source(id)?.is_some())
    }

    fn verify_concurrency(&self, id: &str, check: ConcurrencyCheck) -> EngineResult<()> {
        if check.if_seq_no.is_none() && check.if_primary_term.is_none() {
            return Ok(());
        }
        let current = self.doc_meta(id);
        let Some(cur) = current else {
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

    fn next_doc_meta(&self, id: &str) -> DocMeta {
        let seq_no = self.seq_counter.fetch_add(1, Ordering::AcqRel);
        let mut versions = self.doc_versions.write().unwrap();
        let prev_ver = versions.get(id).map(|m| m.version).unwrap_or(0);
        let meta = DocMeta {
            version: prev_ver + 1,
            seq_no,
            primary_term: 1,
        };
        versions.insert(id.to_string(), meta);
        meta
    }

    /// Upsert a single document without committing (unless `refresh_immediately` is true).
    /// Returns `(existed, DocMeta)`.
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
        let raw_source =
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?;
        let (doc, unknown_fields) =
            json_to_tantivy_doc(id, source, &raw_source, &self.mapping, &self.handles)?;
        if !unknown_fields.is_empty() {
            debug!(
                index = %self.name,
                id = %id,
                ?unknown_fields,
                "unmapped fields preserved in _source"
            );
        }

        let mut writer = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        self.verify_concurrency(id, check)?;
        let existed = self.doc_exists(id)?;

        let id_term = Term::from_field_text(self.handles.id_field, id);
        writer.delete_term(id_term);
        writer.add_document(doc)?;
        let meta = self.next_doc_meta(id);

        if refresh_immediately {
            writer.commit()?;
            self.reader.reload()?;
            self.dirty.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            self.dirty.store(true, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.insert(id.to_string(), Some(raw_source));
        }

        Ok((existed, meta))
    }

    /// Create-only write (`_create/{id}`). Returns `409 VersionConflict` if document already exists.
    pub fn create_doc(
        &self,
        id: &str,
        source: &Value,
        refresh_immediately: bool,
    ) -> EngineResult<DocMeta> {
        let raw_source =
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?;
        let (doc, _) =
            json_to_tantivy_doc(id, source, &raw_source, &self.mapping, &self.handles)?;

        let mut writer = self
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

        writer.add_document(doc)?;
        let meta = self.next_doc_meta(id);

        if refresh_immediately {
            writer.commit()?;
            self.reader.reload()?;
            self.dirty.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            self.dirty.store(true, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.insert(id.to_string(), Some(raw_source));
        }

        Ok(meta)
    }

    /// Partial update (`POST /{index}/_update/{id}`).
    pub fn partial_update_doc(
        &self,
        id: &str,
        patch_doc: &Value,
        doc_as_upsert: bool,
        refresh_immediately: bool,
        check: ConcurrencyCheck,
    ) -> EngineResult<(bool, DocMeta, Value)> {
        let mut writer = self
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
        let (doc, _) =
            json_to_tantivy_doc(id, &merged, &raw_source, &self.mapping, &self.handles)?;

        let id_term = Term::from_field_text(self.handles.id_field, id);
        writer.delete_term(id_term);
        writer.add_document(doc)?;
        let meta = self.next_doc_meta(id);

        if refresh_immediately {
            writer.commit()?;
            self.reader.reload()?;
            self.dirty.store(false, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.clear();
        } else {
            self.dirty.store(true, Ordering::Release);
            let mut pending = self.uncommitted_docs.write().map_err(|_| {
                EngineError::Internal("uncommitted_docs lock poisoned".to_string())
            })?;
            pending.insert(id.to_string(), Some(raw_source));
        }

        Ok((existed, meta, merged))
    }

    /// Delete a document by `_id`. Returns `(existed, DocMeta)`.
    pub fn delete_doc(&self, id: &str, refresh_immediately: bool) -> EngineResult<(bool, DocMeta)> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        let existed = self.doc_exists(id)?;
        if !existed {
            let meta = DocMeta {
                version: 1,
                seq_no: self.seq_counter.load(Ordering::Acquire),
                primary_term: 1,
            };
            return Ok((false, meta));
        }

        let id_term = Term::from_field_text(self.handles.id_field, id);
        writer.delete_term(id_term);
        let meta = self.next_doc_meta(id);

        if refresh_immediately {
            writer.commit()?;
            self.reader.reload()?;
            self.dirty.store(false, Ordering::Release);
            let mut pending = self
                .uncommitted_docs
                .write()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            pending.clear();
        } else {
            self.dirty.store(true, Ordering::Release);
            let mut pending = self
                .uncommitted_docs
                .write()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            pending.insert(id.to_string(), None);
        }

        Ok((true, meta))
    }

    /// Execute a batch of bulk mutations under a single writer lock and commit once at the end.
    pub fn execute_bulk_batch<F, R>(&self, f: F) -> EngineResult<R>
    where
        F: FnOnce(&mut BulkWriterContext<'_>) -> R,
    {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;

        let mut ctx = BulkWriterContext {
            runtime: self,
            writer: &mut writer,
            staged_docs: HashMap::new(),
            mutated: false,
        };

        let result = f(&mut ctx);
        let mutated = ctx.mutated;

        if mutated || self.dirty.load(Ordering::Acquire) {
            writer.commit()?;
            self.reader.reload()?;
            self.dirty.store(false, Ordering::Release);
            let mut pending = self
                .uncommitted_docs
                .write()
                .map_err(|_| EngineError::Internal("uncommitted_docs lock poisoned".to_string()))?;
            pending.clear();
        }

        Ok(result)
    }

    /// Commit any pending writes and reload the reader snapshot.
    pub fn refresh(&self) -> EngineResult<()> {
        if self.dirty.load(Ordering::Acquire) {
            let mut writer = self
                .writer
                .lock()
                .map_err(|_| EngineError::Internal("writer mutex poisoned".to_string()))?;
            if self.dirty.load(Ordering::Acquire) {
                writer.commit()?;
                self.reader.reload()?;
                self.dirty.store(false, Ordering::Release);
                let mut pending = self.uncommitted_docs.write().map_err(|_| {
                    EngineError::Internal("uncommitted_docs lock poisoned".to_string())
                })?;
                pending.clear();
                return Ok(());
            }
        }
        self.reader.reload()?;
        Ok(())
    }

    /// Background auto-refresh hook: only acquires the writer lock when uncommitted writes exist.
    pub fn refresh_if_dirty(&self) -> EngineResult<bool> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.refresh()?;
        Ok(true)
    }
}

pub struct BulkWriterContext<'a> {
    runtime: &'a IndexRuntime,
    writer: &'a mut IndexWriter,
    staged_docs: HashMap<String, Option<String>>,
    mutated: bool,
}

impl<'a> BulkWriterContext<'a> {
    pub fn get_current_doc(&self, id: &str) -> EngineResult<Option<Value>> {
        if let Some(entry) = self.staged_docs.get(id) {
            return match entry {
                Some(raw) => Ok(Some(
                    serde_json::from_str(raw).map_err(|e| EngineError::Internal(e.to_string()))?,
                )),
                None => Ok(None),
            };
        }
        self.runtime.get_doc_source(id)
    }

    pub fn upsert(&mut self, id: &str, source: &Value) -> EngineResult<(bool, DocMeta)> {
        let existed = self.get_current_doc(id)?.is_some();
        let raw_source =
            serde_json::to_string(source).map_err(|e| EngineError::Internal(e.to_string()))?;
        let (doc, _) = json_to_tantivy_doc(
            id,
            source,
            &raw_source,
            &self.runtime.mapping,
            &self.runtime.handles,
        )?;
        let id_term = Term::from_field_text(self.runtime.handles.id_field, id);
        self.writer.delete_term(id_term);
        self.writer.add_document(doc)?;
        let meta = self.runtime.next_doc_meta(id);
        self.staged_docs.insert(id.to_string(), Some(raw_source));
        self.mutated = true;
        Ok((existed, meta))
    }

    pub fn create(&mut self, id: &str, source: &Value) -> EngineResult<DocMeta> {
        if self.get_current_doc(id)?.is_some() {
            return Err(EngineError::VersionConflict(format!(
                "[{}]: document already exists",
                id
            )));
        }
        let (_, meta) = self.upsert(id, source)?;
        Ok(meta)
    }

    pub fn delete(&mut self, id: &str) -> EngineResult<(bool, DocMeta)> {
        let existed = self.get_current_doc(id)?.is_some();
        if !existed {
            let meta = DocMeta {
                version: 1,
                seq_no: self.runtime.seq_counter.load(Ordering::Acquire),
                primary_term: 1,
            };
            return Ok((false, meta));
        }
        let id_term = Term::from_field_text(self.runtime.handles.id_field, id);
        self.writer.delete_term(id_term);
        let meta = self.runtime.next_doc_meta(id);
        self.staged_docs.insert(id.to_string(), None);
        self.mutated = true;
        Ok((true, meta))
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
        let uuid = uuid::Uuid::new_v4().to_string();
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

    pub fn new_pending(name: String, dynamic: DynamicMode, settings: Option<Value>) -> Self {
        let uuid = uuid::Uuid::new_v4().to_string();
        let creation_date_ms = Utc::now().timestamp_millis();
        let merged_settings = build_default_settings(&name, &uuid, creation_date_ms, settings);
        Self {
            name,
            uuid,
            creation_date_ms,
            settings: RwLock::new(merged_settings),
            lifecycle: RwLock::new(IndexLifecycle::Pending { dynamic }),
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

    /// Returns the active runtime, lazily initializing the Tantivy schema from `first_doc` if the
    /// index was created without explicit `mappings.properties`.
    pub fn get_or_init_runtime(
        &self,
        first_doc: &Value,
        storage: &dyn IndexStorage,
        writer_memory_bytes: usize,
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
            IndexLifecycle::Pending { dynamic } => {
                let mapping = IndexMapping::infer_from_document(first_doc, *dynamic)?;
                let rt = Arc::new(IndexRuntime::create(
                    self.name.clone(),
                    mapping,
                    storage,
                    writer_memory_bytes,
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
    index_obj.insert("creation_date".to_string(), json!(creation_date_ms.to_string()));
    index_obj.insert("number_of_shards".to_string(), json!("1"));
    index_obj.insert("number_of_replicas".to_string(), json!("0"));
    index_obj.insert("uuid".to_string(), json!(uuid));
    index_obj.insert(
        "version".to_string(),
        json!({ "created": "7100299" }),
    );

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
