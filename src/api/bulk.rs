use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value};
use tantivy::TantivyDocument;
use uuid::Uuid;

use crate::engine::{merge_json_objects, Engine};
use crate::error::{EngineError, EngineResult, ErrorBody};
use crate::mapping::raw_json_bytes_to_tantivy_doc;
use crate::models::{BulkItemResult, BulkResponse};
use crate::simd;

#[derive(Debug)]
enum BulkOpKind<'a> {
    Index(&'a [u8]),
    Create(&'a [u8]),
    Update {
        doc: Value,
        doc_as_upsert: bool,
    },
    Delete,
}

impl<'a> BulkOpKind<'a> {
    fn action_name(&self) -> &'static str {
        match self {
            BulkOpKind::Index(_) => "index",
            BulkOpKind::Create(_) => "create",
            BulkOpKind::Update { .. } => "update",
            BulkOpKind::Delete => "delete",
        }
    }
}

#[derive(Debug)]
struct BulkOperation<'a> {
    index: String,
    id: String,
    kind: BulkOpKind<'a>,
}

enum PreparedOp<'a> {
    Index(EngineResult<(TantivyDocument, Vec<(String, Vec<f32>)>)>, &'a [u8]),
    Create(EngineResult<(TantivyDocument, Vec<(String, Vec<f32>)>)>, &'a [u8]),
    Update { doc: &'a Value, doc_as_upsert: bool },
    Delete,
}

/// High-throughput NDJSON (`application/x-ndjson`) bulk processor:
/// - SIMD `memchr` line splitting
/// - Zero-copy `simd_json::BorrowedValue` parsing directly into `TantivyDocument`
/// - Parallel multi-core `TantivyDocument` construction for large batches (`>= 512` ops)
/// - O(1) existence check via packed `FxHashMap<u64, u64>` (skips `delete_term` for new IDs)
pub fn execute_bulk(
    engine: &Arc<Engine>,
    default_index: Option<&str>,
    raw_bytes: &[u8],
    commit_at_end: bool,
) -> EngineResult<BulkResponse> {
    let start = Instant::now();

    if raw_bytes.is_empty() {
        return Err(EngineError::IllegalArgument(
            "bulk request body must not be empty".to_string(),
        ));
    }
    if !raw_bytes.ends_with(b"\n") {
        return Err(EngineError::IllegalArgument(
            "The bulk request must be terminated by a newline [\\n]".to_string(),
        ));
    }

    let ops = parse_ndjson_operations(default_index, raw_bytes)?;

    let mut has_errors = false;
    let mut results: Vec<Option<Map<String, Value>>> = (0..ops.len()).map(|_| None).collect();
    // Resolve aliases to concrete indices BEFORE grouping so mixed alias + concrete-name ops
    // on the same index execute in deterministic input order within a single batch.
    let mut index_order: Vec<String> = Vec::new();
    let mut per_index: HashMap<
        String,
        (
            Arc<crate::engine::ManagedIndex>,
            Vec<(usize, &BulkOperation<'_>)>,
        ),
    > = HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        match engine.get_write_index(&op.index) {
            Ok(managed) => {
                let concrete = managed.name.clone();
                if !per_index.contains_key(&concrete) {
                    index_order.push(concrete.clone());
                }
                per_index
                    .entry(concrete)
                    .or_insert_with(|| (managed, Vec::new()))
                    .1
                    .push((idx, op));
            }
            Err(err) => {
                has_errors = true;
                let err_resp = err.to_error_response();
                results[idx] = Some(wrap_bulk_item(
                    op.kind.action_name(),
                    BulkItemResult {
                        _index: op.index.clone(),
                        _type: "_doc".to_string(),
                        _id: op.id.clone(),
                        _version: None,
                        result: None,
                        _seq_no: None,
                        _primary_term: None,
                        status: err_resp.status,
                        error: Some(ErrorBody {
                            error_type: err_resp.error.error_type.clone(),
                            reason: err_resp.error.reason.clone(),
                        }),
                    },
                ));
            }
        }
    }

    for concrete_name in index_order {
        let Some((managed, indexed_ops)) = per_index.remove(&concrete_name) else {
            continue;
        };

        let runtime_opt = match managed.runtime_if_ready()? {
            Some(rt) => Some(rt),
            None => {
                let first_doc: Option<Value> = indexed_ops.iter().find_map(|(_, op)| match &op.kind {
                    BulkOpKind::Index(raw) | BulkOpKind::Create(raw) => {
                        simd::parse_json_value(raw).ok()
                    }
                    BulkOpKind::Update { doc, .. } => Some(doc.clone()),
                    BulkOpKind::Delete => None,
                });
                match first_doc {
                    Some(doc) => Some(engine.get_or_init_runtime(&concrete_name, &doc)?),
                    None => None,
                }
            }
        };

        let Some(runtime) = runtime_opt else {
            for (pos, op) in indexed_ops {
                results[pos] = Some(wrap_bulk_item(
                    "delete",
                    BulkItemResult {
                        _index: concrete_name.clone(),
                        _type: "_doc".to_string(),
                        _id: op.id.clone(),
                        _version: Some(1),
                        result: Some("not_found".to_string()),
                        _seq_no: Some(0),
                        _primary_term: Some(1),
                        status: 404,
                        error: None,
                    },
                ));
            }
            continue;
        };

        // Pre-build TantivyDocuments OUTSIDE the writer lock (parallelized across cores for
        // batches >= 512 items so SIMD JSON + date/number parsing scales across CPU cores!).
        let prepared: Vec<PreparedOp<'_>> = if indexed_ops.len() >= 512 {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4);
            let chunk_size = (indexed_ops.len() + num_threads - 1) / num_threads;
            let mapping = &runtime.mapping;
            let handles = &runtime.handles;

            std::thread::scope(|s| {
                let mut thread_handles = Vec::with_capacity(num_threads);
                for chunk in indexed_ops.chunks(chunk_size) {
                    thread_handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        for (_, op) in chunk {
                            out.push(prepare_single_op(op, mapping, handles));
                        }
                        out
                    }));
                }
                let mut all = Vec::with_capacity(indexed_ops.len());
                for th in thread_handles {
                    let chunk_out = th.join().map_err(|_| {
                        EngineError::Internal("bulk preparation worker panicked".to_string())
                    })?;
                    all.extend(chunk_out);
                }
                Ok::<_, EngineError>(all)
            })?
        } else {
            indexed_ops
                .iter()
                .map(|(_, op)| prepare_single_op(op, &runtime.mapping, &runtime.handles))
                .collect()
        };

        // Stage uncommitted bulk batches into the searchable write buffer for normal batches
        // (`<= 10,000` ops, bounded at 50k total buffered docs), while keeping massive streaming
        // bulk loads (e.g. 10M docs in 25k chunks) flat in RAM.
        let stage_raw_on_uncommitted = !commit_at_end
            && runtime.searchable_write_buffer
            && indexed_ops.len() <= 10_000
            && runtime.uncommitted_len() + indexed_ops.len() <= 50_000;
        let batch_outcomes = runtime.execute_bulk_batch_with_commit(commit_at_end, |ctx| {
            ctx.reserve_capacity(indexed_ops.len());
            let mut outcomes = Vec::with_capacity(indexed_ops.len());

            for ((pos, op), prep) in indexed_ops.into_iter().zip(prepared.into_iter()) {
                let (item, failed) = match prep {
                    PreparedOp::Index(doc_res, raw_line) => match doc_res {
                        Ok((doc, vectors)) => {
                            let stage = if stage_raw_on_uncommitted {
                                std::str::from_utf8(raw_line).ok()
                            } else {
                                None
                            };
                            match ctx.upsert_prebuilt(&op.id, doc, &vectors, stage) {
                                Ok((existed, meta)) => (
                                    BulkItemResult {
                                        _index: concrete_name.clone(),
                                        _type: "_doc".to_string(),
                                        _id: op.id.clone(),
                                        _version: Some(meta.version),
                                        result: Some(
                                            if existed { "updated" } else { "created" }.to_string(),
                                        ),
                                        _seq_no: Some(meta.seq_no),
                                        _primary_term: Some(meta.primary_term),
                                        status: if existed { 200 } else { 201 },
                                        error: None,
                                    },
                                    false,
                                ),
                                Err(e) => error_item(&concrete_name, &op.id, e),
                            }
                        }
                        Err(e) => error_item(&concrete_name, &op.id, e),
                    },
                    PreparedOp::Create(doc_res, raw_line) => match doc_res {
                        Ok((doc, vectors)) => {
                            let stage = if stage_raw_on_uncommitted {
                                std::str::from_utf8(raw_line).ok()
                            } else {
                                None
                            };
                            match ctx.create_prebuilt(&op.id, doc, &vectors, stage) {
                                Ok(meta) => (
                                    BulkItemResult {
                                        _index: concrete_name.clone(),
                                        _type: "_doc".to_string(),
                                        _id: op.id.clone(),
                                        _version: Some(meta.version),
                                        result: Some("created".to_string()),
                                        _seq_no: Some(meta.seq_no),
                                        _primary_term: Some(meta.primary_term),
                                        status: 201,
                                        error: None,
                                    },
                                    false,
                                ),
                                Err(e) => error_item(&concrete_name, &op.id, e),
                            }
                        }
                        Err(e) => error_item(&concrete_name, &op.id, e),
                    },
                    PreparedOp::Update { doc, doc_as_upsert } => {
                        match ctx.get_current_doc(&op.id) {
                            Ok(Some(mut existing)) => {
                                merge_json_objects(&mut existing, doc);
                                match ctx.upsert(&op.id, &existing) {
                                    Ok((_, meta)) => (
                                        BulkItemResult {
                                            _index: concrete_name.clone(),
                                            _type: "_doc".to_string(),
                                            _id: op.id.clone(),
                                            _version: Some(meta.version),
                                            result: Some("updated".to_string()),
                                            _seq_no: Some(meta.seq_no),
                                            _primary_term: Some(meta.primary_term),
                                            status: 200,
                                            error: None,
                                        },
                                        false,
                                    ),
                                    Err(e) => error_item(&concrete_name, &op.id, e),
                                }
                            }
                            Ok(None) if doc_as_upsert => match ctx.upsert(&op.id, doc) {
                                Ok((_, meta)) => (
                                    BulkItemResult {
                                        _index: concrete_name.clone(),
                                        _type: "_doc".to_string(),
                                        _id: op.id.clone(),
                                        _version: Some(meta.version),
                                        result: Some("created".to_string()),
                                        _seq_no: Some(meta.seq_no),
                                        _primary_term: Some(meta.primary_term),
                                        status: 201,
                                        error: None,
                                    },
                                    false,
                                ),
                                Err(e) => error_item(&concrete_name, &op.id, e),
                            },
                            Ok(None) => (
                                BulkItemResult {
                                    _index: concrete_name.clone(),
                                    _type: "_doc".to_string(),
                                    _id: op.id.clone(),
                                    _version: None,
                                    result: None,
                                    _seq_no: None,
                                    _primary_term: None,
                                    status: 404,
                                    error: Some(ErrorBody {
                                        error_type: "document_missing_exception".to_string(),
                                        reason: format!("[{}]: document missing", op.id),
                                    }),
                                },
                                true,
                            ),
                            Err(e) => error_item(&concrete_name, &op.id, e),
                        }
                    }
                    PreparedOp::Delete => match ctx.delete(&op.id) {
                        Ok((existed, meta)) => (
                            BulkItemResult {
                                _index: concrete_name.clone(),
                                _type: "_doc".to_string(),
                                _id: op.id.clone(),
                                _version: Some(meta.version),
                                result: Some(
                                    if existed { "deleted" } else { "not_found" }.to_string(),
                                ),
                                _seq_no: Some(meta.seq_no),
                                _primary_term: Some(meta.primary_term),
                                status: if existed { 200 } else { 404 },
                                error: None,
                            },
                            false,
                        ),
                        Err(e) => error_item(&concrete_name, &op.id, e),
                    },
                };
                outcomes.push((pos, op.kind.action_name(), item, failed));
            }
            outcomes
        })?;

        for (pos, action_name, item, failed) in batch_outcomes {
            if failed {
                has_errors = true;
            }
            results[pos] = Some(wrap_bulk_item(action_name, item));
        }
    }

    let items = results.into_iter().flatten().collect();
    Ok(BulkResponse {
        took: start.elapsed().as_millis() as u64,
        errors: has_errors,
        items,
    })
}

/// Executes an NDJSON bulk payload directly against a single local physical cluster shard
/// `(index_name, shard_id)` using the same SIMD parser and parallel `TantivyDocument` builder.
pub fn execute_bulk_on_managed_shard(
    engine: &Arc<Engine>,
    index_name: &str,
    shard_id: u32,
    raw_bytes: &[u8],
    commit_at_end: bool,
) -> EngineResult<BulkResponse> {
    let start = Instant::now();
    if raw_bytes.is_empty() {
        return Ok(BulkResponse {
            took: 0,
            errors: false,
            items: Vec::new(),
        });
    }
    if !raw_bytes.ends_with(b"\n") {
        return Err(EngineError::IllegalArgument(
            "The bulk request must be terminated by a newline [\\n]".to_string(),
        ));
    }

    let ops = parse_ndjson_operations(Some(index_name), raw_bytes)?;
    let managed = engine.get_shard(index_name, shard_id).ok_or_else(|| {
        EngineError::IndexNotFound(format!("{index_name}[shard {shard_id}]"))
    })?;

    let mut has_errors = false;
    let mut results: Vec<Option<Map<String, Value>>> = (0..ops.len()).map(|_| None).collect();
    let indexed_ops: Vec<(usize, &BulkOperation<'_>)> = ops.iter().enumerate().collect();

    let runtime_opt = match managed.runtime_if_ready()? {
        Some(rt) => Some(rt),
        None => {
            let first_doc: Option<Value> = indexed_ops.iter().find_map(|(_, op)| match &op.kind {
                BulkOpKind::Index(raw) | BulkOpKind::Create(raw) => {
                    simd::parse_json_value(raw).ok()
                }
                BulkOpKind::Update { doc, .. } => Some(doc.clone()),
                BulkOpKind::Delete => None,
            });
            match first_doc {
                Some(doc) => Some(engine.get_or_init_shard_runtime(index_name, shard_id, &doc)?),
                None => None,
            }
        }
    };

    let Some(runtime) = runtime_opt else {
        for (pos, op) in indexed_ops {
            results[pos] = Some(wrap_bulk_item(
                "delete",
                BulkItemResult {
                    _index: index_name.to_string(),
                    _type: "_doc".to_string(),
                    _id: op.id.clone(),
                    _version: Some(1),
                    result: Some("not_found".to_string()),
                    _seq_no: Some(0),
                    _primary_term: Some(1),
                    status: 404,
                    error: None,
                },
            ));
        }
        return Ok(BulkResponse {
            took: start.elapsed().as_millis() as u64,
            errors: false,
            items: results.into_iter().flatten().collect(),
        });
    };

    let prepared: Vec<PreparedOp<'_>> = if indexed_ops.len() >= 512 {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        let chunk_size = (indexed_ops.len() + num_threads - 1) / num_threads;
        let mapping = &runtime.mapping;
        let handles = &runtime.handles;

        std::thread::scope(|s| {
            let mut thread_handles = Vec::with_capacity(num_threads);
            for chunk in indexed_ops.chunks(chunk_size) {
                thread_handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (_, op) in chunk {
                        out.push(prepare_single_op(op, mapping, handles));
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(indexed_ops.len());
            for th in thread_handles {
                let chunk_out = th.join().map_err(|_| {
                    EngineError::Internal("bulk preparation worker panicked".to_string())
                })?;
                all.extend(chunk_out);
            }
            Ok::<_, EngineError>(all)
        })?
    } else {
        indexed_ops
            .iter()
            .map(|(_, op)| prepare_single_op(op, &runtime.mapping, &runtime.handles))
            .collect()
    };

    let stage_raw_on_uncommitted = !commit_at_end
        && runtime.searchable_write_buffer
        && indexed_ops.len() <= 10_000
        && runtime.uncommitted_len() + indexed_ops.len() <= 50_000;

    let concrete_name = index_name.to_string();
    let batch_outcomes = runtime.execute_bulk_batch_with_commit(commit_at_end, |ctx| {
        ctx.reserve_capacity(indexed_ops.len());
        let mut outcomes = Vec::with_capacity(indexed_ops.len());
        for ((pos, op), prep) in indexed_ops.into_iter().zip(prepared.into_iter()) {
            let (item, failed) = match prep {
                PreparedOp::Index(doc_res, raw_line) => match doc_res {
                    Ok((doc, vectors)) => {
                        let stage = if stage_raw_on_uncommitted {
                            std::str::from_utf8(raw_line).ok()
                        } else {
                            None
                        };
                        match ctx.upsert_prebuilt(&op.id, doc, &vectors, stage) {
                            Ok((existed, meta)) => (
                                BulkItemResult {
                                    _index: concrete_name.clone(),
                                    _type: "_doc".to_string(),
                                    _id: op.id.clone(),
                                    _version: Some(meta.version),
                                    result: Some(
                                        if existed { "updated" } else { "created" }.to_string(),
                                    ),
                                    _seq_no: Some(meta.seq_no),
                                    _primary_term: Some(meta.primary_term),
                                    status: if existed { 200 } else { 201 },
                                    error: None,
                                },
                                false,
                            ),
                            Err(e) => error_item(&concrete_name, &op.id, e),
                        }
                    }
                    Err(e) => error_item(&concrete_name, &op.id, e),
                },
                PreparedOp::Create(doc_res, raw_line) => match doc_res {
                    Ok((doc, vectors)) => {
                        let stage = if stage_raw_on_uncommitted {
                            std::str::from_utf8(raw_line).ok()
                        } else {
                            None
                        };
                        match ctx.create_prebuilt(&op.id, doc, &vectors, stage) {
                            Ok(meta) => (
                                BulkItemResult {
                                    _index: concrete_name.clone(),
                                    _type: "_doc".to_string(),
                                    _id: op.id.clone(),
                                    _version: Some(meta.version),
                                    result: Some("created".to_string()),
                                    _seq_no: Some(meta.seq_no),
                                    _primary_term: Some(meta.primary_term),
                                    status: 201,
                                    error: None,
                                },
                                false,
                            ),
                            Err(e) => error_item(&concrete_name, &op.id, e),
                        }
                    }
                    Err(e) => error_item(&concrete_name, &op.id, e),
                },
                PreparedOp::Update { doc, doc_as_upsert } => match ctx.get_current_doc(&op.id) {
                    Ok(Some(mut existing)) => {
                        merge_json_objects(&mut existing, doc);
                        match ctx.upsert(&op.id, &existing) {
                            Ok((_, meta)) => (
                                BulkItemResult {
                                    _index: concrete_name.clone(),
                                    _type: "_doc".to_string(),
                                    _id: op.id.clone(),
                                    _version: Some(meta.version),
                                    result: Some("updated".to_string()),
                                    _seq_no: Some(meta.seq_no),
                                    _primary_term: Some(meta.primary_term),
                                    status: 200,
                                    error: None,
                                },
                                false,
                            ),
                            Err(e) => error_item(&concrete_name, &op.id, e),
                        }
                    }
                    Ok(None) if doc_as_upsert => match ctx.upsert(&op.id, doc) {
                        Ok((_, meta)) => (
                            BulkItemResult {
                                _index: concrete_name.clone(),
                                _type: "_doc".to_string(),
                                _id: op.id.clone(),
                                _version: Some(meta.version),
                                result: Some("created".to_string()),
                                _seq_no: Some(meta.seq_no),
                                _primary_term: Some(meta.primary_term),
                                status: 201,
                                error: None,
                            },
                            false,
                        ),
                        Err(e) => error_item(&concrete_name, &op.id, e),
                    },
                    Ok(None) => (
                        BulkItemResult {
                            _index: concrete_name.clone(),
                            _type: "_doc".to_string(),
                            _id: op.id.clone(),
                            _version: None,
                            result: None,
                            _seq_no: None,
                            _primary_term: None,
                            status: 404,
                            error: Some(ErrorBody {
                                error_type: "document_missing_exception".to_string(),
                                reason: format!("[{}]: document missing", op.id),
                            }),
                        },
                        true,
                    ),
                    Err(e) => error_item(&concrete_name, &op.id, e),
                },
                PreparedOp::Delete => match ctx.delete(&op.id) {
                    Ok((existed, meta)) => (
                        BulkItemResult {
                            _index: concrete_name.clone(),
                            _type: "_doc".to_string(),
                            _id: op.id.clone(),
                            _version: Some(meta.version),
                            result: Some(
                                if existed { "deleted" } else { "not_found" }.to_string(),
                            ),
                            _seq_no: Some(meta.seq_no),
                            _primary_term: Some(meta.primary_term),
                            status: if existed { 200 } else { 404 },
                            error: None,
                        },
                        false,
                    ),
                    Err(e) => error_item(&concrete_name, &op.id, e),
                },
            };
            outcomes.push((pos, op.kind.action_name(), item, failed));
        }
        outcomes
    })?;

    for (pos, action_name, item, failed) in batch_outcomes {
        if failed {
            has_errors = true;
        }
        results[pos] = Some(wrap_bulk_item(action_name, item));
    }

    Ok(BulkResponse {
        took: start.elapsed().as_millis() as u64,
        errors: has_errors,
        items: results.into_iter().flatten().collect(),
    })
}

#[inline]
fn prepare_single_op<'a>(
    op: &'a BulkOperation<'a>,
    mapping: &crate::mapping::IndexMapping,
    handles: &crate::mapping::SchemaFields,
) -> PreparedOp<'a> {
    match &op.kind {
        BulkOpKind::Index(raw) => {
            PreparedOp::Index(raw_json_bytes_to_tantivy_doc(&op.id, raw, mapping, handles), raw)
        }
        BulkOpKind::Create(raw) => {
            PreparedOp::Create(raw_json_bytes_to_tantivy_doc(&op.id, raw, mapping, handles), raw)
        }
        BulkOpKind::Update { doc, doc_as_upsert } => PreparedOp::Update {
            doc,
            doc_as_upsert: *doc_as_upsert,
        },
        BulkOpKind::Delete => PreparedOp::Delete,
    }
}

fn parse_ndjson_operations<'a>(
    default_index: Option<&str>,
    raw_bytes: &'a [u8],
) -> EngineResult<Vec<BulkOperation<'a>>> {
    let lines = simd::split_ndjson_lines(raw_bytes);
    let mut ops = Vec::with_capacity(lines.len() / 2 + 1);
    let mut i = 0;

    while i < lines.len() {
        let action_line = lines[i];
        if simd::is_all_ascii_whitespace(action_line) {
            return Err(EngineError::IllegalArgument(format!(
                "unexpected blank line at NDJSON line {}",
                i + 1
            )));
        }

        let mut scratch = action_line.to_vec();
        let action_val = simd_json::to_borrowed_value(&mut scratch).map_err(|e| {
            EngineError::QueryParsing(format!(
                "failed to parse bulk action JSON at line {}: {e}",
                i + 1
            ))
        })?;
        let simd_json::BorrowedValue::Object(action_obj) = &action_val else {
            return Err(EngineError::QueryParsing(format!(
                "bulk action at line {} must be a JSON object",
                i + 1
            )));
        };
        if action_obj.len() != 1 {
            return Err(EngineError::QueryParsing(format!(
                "bulk action at line {} must contain exactly one operation key",
                i + 1
            )));
        }

        let (op_name_cow, meta_val) = action_obj.iter().next().unwrap();
        let op_name: &str = op_name_cow.as_ref();
        let simd_json::BorrowedValue::Object(meta_obj) = meta_val else {
            return Err(EngineError::QueryParsing(format!(
                "bulk action metadata at line {} must be a JSON object",
                i + 1
            )));
        };

        let target_index = meta_obj
            .get("_index")
            .and_then(|v| {
                use simd_json::prelude::*;
                v.as_str()
            })
            .or(default_index)
            .ok_or_else(|| {
                EngineError::IllegalArgument(format!(
                    "bulk action at line {} is missing target [_index]",
                    i + 1
                ))
            })?
            .to_string();

        let id_opt = match meta_obj.get("_id") {
            None | Some(simd_json::BorrowedValue::Static(simd_json::StaticNode::Null)) => None,
            Some(v) => {
                use simd_json::prelude::*;
                if let Some(s) = v.as_str() {
                    Some(s.to_string())
                } else if let Some(n) = v.as_i64() {
                    Some(n.to_string())
                } else if let Some(n) = v.as_u64() {
                    Some(n.to_string())
                } else if let Some(b) = v.as_bool() {
                    Some(b.to_string())
                } else {
                    return Err(EngineError::QueryParsing(format!(
                        "bulk action [_id] at line {} must be a scalar value",
                        i + 1
                    )));
                }
            }
        };

        i += 1;

        match op_name {
            "index" | "create" => {
                if i >= lines.len() {
                    return Err(EngineError::IllegalArgument(format!(
                        "bulk [{op_name}] action at line {} is missing its document payload line",
                        i
                    )));
                }
                let doc_line = lines[i];
                if simd::is_all_ascii_whitespace(doc_line) {
                    return Err(EngineError::QueryParsing(format!(
                        "bulk document at line {} must be a JSON object",
                        i + 1
                    )));
                }
                i += 1;

                let id = id_opt.unwrap_or_else(|| Uuid::new_v4().to_string());
                let kind = if op_name == "index" {
                    BulkOpKind::Index(doc_line)
                } else {
                    BulkOpKind::Create(doc_line)
                };
                ops.push(BulkOperation {
                    index: target_index,
                    id,
                    kind,
                });
            }
            "update" => {
                let id = id_opt.ok_or_else(|| {
                    EngineError::IllegalArgument(format!(
                        "bulk [update] action at line {} requires [_id]",
                        i
                    ))
                })?;
                if i >= lines.len() {
                    return Err(EngineError::IllegalArgument(format!(
                        "bulk [update] action at line {} is missing its payload line",
                        i
                    )));
                }
                let payload = simd::parse_json_value(lines[i]).map_err(|e| {
                    EngineError::QueryParsing(format!(
                        "failed to parse bulk update payload at line {}: {e}",
                        i + 1
                    ))
                })?;
                let payload_obj = payload.as_object().ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "bulk update payload at line {} must be a JSON object",
                        i + 1
                    ))
                })?;
                let partial_doc = payload_obj.get("doc").cloned().ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "bulk update payload at line {} must contain a [doc] object",
                        i + 1
                    ))
                })?;
                if !partial_doc.is_object() {
                    return Err(EngineError::QueryParsing(format!(
                        "bulk update [doc] at line {} must be a JSON object",
                        i + 1
                    )));
                }
                let doc_as_upsert = payload_obj
                    .get("doc_as_upsert")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                i += 1;

                ops.push(BulkOperation {
                    index: target_index,
                    id,
                    kind: BulkOpKind::Update {
                        doc: partial_doc,
                        doc_as_upsert,
                    },
                });
            }
            "delete" => {
                let id = id_opt.ok_or_else(|| {
                    EngineError::IllegalArgument(format!(
                        "bulk [delete] action at line {} requires [_id]",
                        i
                    ))
                })?;
                ops.push(BulkOperation {
                    index: target_index,
                    id,
                    kind: BulkOpKind::Delete,
                });
            }
            other => {
                return Err(EngineError::IllegalArgument(format!(
                    "unsupported bulk action [{other}] at line {}; supported actions are: index, create, update, delete",
                    i
                )));
            }
        }
    }

    Ok(ops)
}

fn error_item(index: &str, id: &str, err: EngineError) -> (BulkItemResult, bool) {
    let resp = err.to_error_response();
    (
        BulkItemResult {
            _index: index.to_string(),
            _type: "_doc".to_string(),
            _id: id.to_string(),
            _version: None,
            result: None,
            _seq_no: None,
            _primary_term: None,
            status: resp.status,
            error: Some(resp.error),
        },
        true,
    )
}

fn wrap_bulk_item(action: &str, item: BulkItemResult) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(
        action.to_string(),
        serde_json::to_value(item).unwrap_or(Value::Null),
    );
    map
}
