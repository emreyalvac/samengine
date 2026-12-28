use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value};
use uuid::Uuid;

use crate::engine::{merge_json_objects, Engine};
use crate::error::{EngineError, EngineResult, ErrorBody};
use crate::models::{BulkItemResult, BulkResponse};

#[derive(Debug)]
enum BulkOpKind {
    Index(Value),
    Create(Value),
    Update {
        doc: Value,
        doc_as_upsert: bool,
    },
    Delete,
}

impl BulkOpKind {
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
struct BulkOperation {
    index: String,
    id: String,
    kind: BulkOpKind,
}

/// Parses Elasticsearch NDJSON (`application/x-ndjson`) bulk request body.
///
/// Enforces the Elasticsearch trailing newline rule (`\n`), parses action/payload line pairs for
/// `index`, `create`, and `update`, and single-line actions for `delete`.
pub fn execute_bulk(
    engine: &Arc<Engine>,
    default_index: Option<&str>,
    raw_body: &str,
) -> EngineResult<BulkResponse> {
    let start = Instant::now();

    if raw_body.is_empty() {
        return Err(EngineError::IllegalArgument(
            "bulk request body must not be empty".to_string(),
        ));
    }
    if !raw_body.ends_with('\n') {
        return Err(EngineError::IllegalArgument(
            "The bulk request must be terminated by a newline [\\n]".to_string(),
        ));
    }

    let ops = parse_ndjson_operations(default_index, raw_body)?;

    // Preserve original response ordering while grouping mutations per index so each index
    // performs a single commit + reload at the end of the bulk request.
    let mut results: Vec<Option<Map<String, Value>>> = (0..ops.len()).map(|_| None).collect();
    let mut per_index: HashMap<String, Vec<(usize, &BulkOperation)>> = HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        per_index.entry(op.index.clone()).or_default().push((idx, op));
    }

    let mut has_errors = false;

    for (index_name, indexed_ops) in per_index {
        let managed = match engine.get_index(&index_name) {
            Ok(m) => m,
            Err(err) => {
                has_errors = true;
                let err_resp = err.to_error_response();
                for (pos, op) in indexed_ops {
                    results[pos] = Some(wrap_bulk_item(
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
                continue;
            }
        };

        let concrete_name = managed.name.clone();

        // Ensure runtime is initialized if index is in Pending (deferred schema) state.
        let runtime_opt = match managed.runtime_if_ready()? {
            Some(rt) => Some(rt),
            None => {
                let first_doc = indexed_ops.iter().find_map(|(_, op)| match &op.kind {
                    BulkOpKind::Index(doc) | BulkOpKind::Create(doc) => Some(doc),
                    BulkOpKind::Update { doc, .. } => Some(doc),
                    BulkOpKind::Delete => None,
                });
                match first_doc {
                    Some(doc) => Some(engine.get_or_init_runtime(&concrete_name, doc)?),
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

        let batch_outcomes = runtime.execute_bulk_batch(|ctx| {
            let mut outcomes = Vec::with_capacity(indexed_ops.len());
            for (pos, op) in indexed_ops {
                let (item, failed) = match &op.kind {
                    BulkOpKind::Index(doc) => match ctx.upsert(&op.id, doc) {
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
                    },
                    BulkOpKind::Create(doc) => match ctx.create(&op.id, doc) {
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
                    },
                    BulkOpKind::Update { doc, doc_as_upsert } => {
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
                            Ok(None) if *doc_as_upsert => match ctx.upsert(&op.id, doc) {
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
                    BulkOpKind::Delete => match ctx.delete(&op.id) {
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

fn parse_ndjson_operations(
    default_index: Option<&str>,
    raw_body: &str,
) -> EngineResult<Vec<BulkOperation>> {
    let trimmed = raw_body.strip_suffix('\n').unwrap_or(raw_body);
    let lines: Vec<&str> = trimmed
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    let mut ops = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let action_line = lines[i];
        if action_line.trim().is_empty() {
            return Err(EngineError::IllegalArgument(format!(
                "unexpected blank line at NDJSON line {}",
                i + 1
            )));
        }
        let action_val: Value = serde_json::from_str(action_line).map_err(|e| {
            EngineError::QueryParsing(format!(
                "failed to parse bulk action JSON at line {}: {e}",
                i + 1
            ))
        })?;
        let action_obj = action_val.as_object().ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "bulk action at line {} must be a JSON object",
                i + 1
            ))
        })?;
        if action_obj.len() != 1 {
            return Err(EngineError::QueryParsing(format!(
                "bulk action at line {} must contain exactly one operation key",
                i + 1
            )));
        }

        let (op_name, meta_val) = action_obj.iter().next().unwrap();
        let meta_obj = meta_val.as_object().ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "bulk action metadata at line {} must be a JSON object",
                i + 1
            ))
        })?;

        let target_index = meta_obj
            .get("_index")
            .and_then(|v| v.as_str())
            .or(default_index)
            .ok_or_else(|| {
                EngineError::IllegalArgument(format!(
                    "bulk action at line {} is missing target [_index]",
                    i + 1
                ))
            })?
            .to_string();

        let id_opt = meta_obj
            .get("_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        i += 1;

        match op_name.as_str() {
            "index" | "create" => {
                if i >= lines.len() {
                    return Err(EngineError::IllegalArgument(format!(
                        "bulk [{op_name}] action at line {} is missing its document payload line",
                        i
                    )));
                }
                let doc_line = lines[i];
                let doc: Value = serde_json::from_str(doc_line).map_err(|e| {
                    EngineError::QueryParsing(format!(
                        "failed to parse bulk document JSON at line {}: {e}",
                        i + 1
                    ))
                })?;
                if !doc.is_object() {
                    return Err(EngineError::QueryParsing(format!(
                        "bulk document at line {} must be a JSON object",
                        i + 1
                    )));
                }
                i += 1;

                let id = id_opt.unwrap_or_else(|| Uuid::new_v4().to_string());
                let kind = if op_name == "index" {
                    BulkOpKind::Index(doc)
                } else {
                    BulkOpKind::Create(doc)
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
                let payload_line = lines[i];
                let payload: Value = serde_json::from_str(payload_line).map_err(|e| {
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
