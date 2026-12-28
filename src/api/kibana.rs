use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::{
    body::Bytes,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Map, Value};
use tantivy::collector::Count;

use crate::dsl::query::build_tantivy_query;
use crate::dsl::{execute_multi_search, parse_search_request, empty_search_response};
use crate::engine::{Engine, ManagedIndex};
use crate::error::{EngineError, EngineResult};
use crate::models::{AcknowledgedResponse, ShardsInfo};

fn parse_json_or_empty(bytes: &Bytes) -> EngineResult<Value> {
    if bytes.is_empty() || bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(json!({}));
    }
    serde_json::from_slice(bytes)
        .map_err(|e| EngineError::QueryParsing(format!("invalid JSON body: {e}")))
}

// --- Cluster & Node Info ---

/// `GET /_nodes` and `GET /_nodes/*rest`
pub async fn get_nodes(State(engine): State<Arc<Engine>>) -> Json<Value> {
    let node_id = engine.node_id.clone();
    let mut nodes_map = Map::new();
    nodes_map.insert(
        node_id,
        json!({
            "name": engine.config.node_name,
            "transport_address": "127.0.0.1:9300",
            "host": "127.0.0.1",
            "ip": "127.0.0.1",
            "version": "7.10.2",
            "build_flavor": "oss",
            "build_type": "tar",
            "build_hash": "747e1cc71def077253878a59143c1f785afa92b9",
            "roles": ["master", "data", "ingest"],
            "attributes": {},
            "http": {
                "bound_address": ["0.0.0.0:9200"],
                "publish_address": "127.0.0.1:9200"
            },
            "settings": {
                "cluster": { "name": engine.config.cluster_name },
                "node": { "name": engine.config.node_name }
            }
        }),
    );

    Json(json!({
        "_nodes": { "total": 1, "successful": 1, "failed": 0 },
        "cluster_name": engine.config.cluster_name,
        "nodes": Value::Object(nodes_map)
    }))
}

/// `GET /_cluster/health` and `GET /_cluster/health/:index`
pub async fn cluster_health(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
) -> EngineResult<Json<Value>> {
    let shard_count = match index {
        Some(Path(pat)) => engine.resolve_index_names(&pat).map(|v| v.len()).unwrap_or(0),
        None => engine.list_all_indices().len(),
    };
    Ok(Json(json!({
        "cluster_name": engine.config.cluster_name,
        "status": "green",
        "timed_out": false,
        "number_of_nodes": 1,
        "number_of_data_nodes": 1,
        "active_primary_shards": shard_count,
        "active_shards": shard_count,
        "relocating_shards": 0,
        "initializing_shards": 0,
        "unassigned_shards": 0,
        "delayed_unassigned_shards": 0,
        "number_of_pending_tasks": 0,
        "number_of_in_flight_fetch": 0,
        "task_max_waiting_in_queue_millis": 0,
        "active_shards_percent_as_number": 100.0
    })))
}

/// `GET /_cluster/settings`
pub async fn get_cluster_settings(State(engine): State<Arc<Engine>>) -> Json<Value> {
    Json(engine.get_cluster_settings())
}

/// `PUT /_cluster/settings`
pub async fn put_cluster_settings(
    State(engine): State<Arc<Engine>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let v = parse_json_or_empty(&body)?;
    Ok(Json(engine.update_cluster_settings(&v)))
}

/// `GET /_cluster/state` and `GET /_cluster/state/*rest`
pub async fn cluster_state(State(engine): State<Arc<Engine>>) -> Json<Value> {
    let mut indices_meta = Map::new();
    for idx in engine.list_all_indices() {
        let mapping_json = idx
            .runtime_if_ready()
            .ok()
            .flatten()
            .map(|rt| rt.mapping.to_es_mapping_json())
            .unwrap_or_else(|| json!({ "properties": {} }));
        indices_meta.insert(
            idx.name.clone(),
            json!({
                "state": "open",
                "settings": idx.settings_json(),
                "mappings": mapping_json,
                "aliases": engine.aliases_for_index(&idx.name),
            }),
        );
    }
    Json(json!({
        "cluster_name": engine.config.cluster_name,
        "cluster_uuid": engine.cluster_uuid,
        "version": 1,
        "state_uuid": engine.cluster_uuid,
        "master_node": engine.node_id,
        "metadata": {
            "cluster_uuid": engine.cluster_uuid,
            "indices": Value::Object(indices_meta)
        }
    }))
}

/// `GET /_cluster/stats`
pub async fn cluster_stats(State(engine): State<Arc<Engine>>) -> Json<Value> {
    let indices = engine.list_all_indices();
    let total_docs: u64 = indices
        .iter()
        .filter_map(|i| i.runtime_if_ready().ok().flatten())
        .map(|rt| rt.num_docs())
        .sum();
    Json(json!({
        "_nodes": { "total": 1, "successful": 1, "failed": 0 },
        "cluster_name": engine.config.cluster_name,
        "cluster_uuid": engine.cluster_uuid,
        "status": "green",
        "indices": {
            "count": indices.len(),
            "shards": { "total": indices.len(), "primaries": indices.len() },
            "docs": { "count": total_docs, "deleted": 0 }
        },
        "nodes": {
            "count": { "total": 1, "data": 1, "master": 1 },
            "versions": ["7.10.2"]
        }
    }))
}

// --- Index Metadata, HEAD, Settings, Mapping, Cat ---

fn index_metadata_object(engine: &Engine, idx: &ManagedIndex) -> Value {
    let mut aliases_obj = Map::new();
    for a in engine.aliases_for_index(&idx.name) {
        aliases_obj.insert(a, json!({}));
    }
    let mappings_json = idx
        .runtime_if_ready()
        .ok()
        .flatten()
        .map(|rt| rt.mapping.to_es_mapping_json())
        .unwrap_or_else(|| json!({}));

    json!({
        "aliases": Value::Object(aliases_obj),
        "mappings": mappings_json,
        "settings": idx.settings_json()
    })
}

/// `HEAD /:index`
pub async fn head_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> StatusCode {
    if index.contains('*') || index.contains(',') {
        match engine.resolve_index_names(&index) {
            Ok(v) if !v.is_empty() => StatusCode::OK,
            _ => StatusCode::NOT_FOUND,
        }
    } else if engine.index_or_alias_exists(&index) {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

/// `GET /:index` (supports concrete names, aliases, wildcards, `_all`)
pub async fn get_index_info(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> EngineResult<Json<Value>> {
    let matched = engine.resolve_indices(&index)?;
    let mut out = Map::new();
    for idx in matched {
        out.insert(idx.name.clone(), index_metadata_object(&engine, &idx));
    }
    Ok(Json(Value::Object(out)))
}

/// `GET /_mapping` and `GET /:index/_mapping`
pub async fn get_mapping(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
) -> EngineResult<Json<Value>> {
    let matched = match index {
        Some(Path(pat)) => engine.resolve_indices(&pat)?,
        None => engine.list_all_indices(),
    };
    let mut out = Map::new();
    for idx in matched {
        let mappings = idx
            .runtime_if_ready()?
            .map(|rt| rt.mapping.to_es_mapping_json())
            .unwrap_or_else(|| json!({}));
        out.insert(idx.name.clone(), json!({ "mappings": mappings }));
    }
    Ok(Json(Value::Object(out)))
}

/// `PUT /:index/_mapping` (acknowledges mapping metadata update)
pub async fn put_mapping(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> EngineResult<Json<AcknowledgedResponse>> {
    let _ = engine.resolve_indices(&index)?;
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

/// `GET /_settings` and `GET /:index/_settings`
pub async fn get_settings(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
) -> EngineResult<Json<Value>> {
    let matched = match index {
        Some(Path(pat)) => engine.resolve_indices(&pat)?,
        None => engine.list_all_indices(),
    };
    let mut out = Map::new();
    for idx in matched {
        out.insert(idx.name.clone(), json!({ "settings": idx.settings_json() }));
    }
    Ok(Json(Value::Object(out)))
}

/// `PUT /:index/_settings`
pub async fn put_settings(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    body: Bytes,
) -> EngineResult<Json<AcknowledgedResponse>> {
    let patch = parse_json_or_empty(&body)?;
    let matched = engine.resolve_indices(&index)?;
    for idx in matched {
        idx.update_settings(&patch);
    }
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

/// `GET /_cat/indices` and `GET /_cat/indices/:pattern`
pub async fn cat_indices(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
    Query(params): Query<HashMap<String, String>>,
) -> EngineResult<Response> {
    let matched = match index {
        Some(Path(pat)) => engine.resolve_indices(&pat).unwrap_or_default(),
        None => engine.list_all_indices(),
    };

    let format = params.get("format").map(|s| s.as_str()).unwrap_or("text");
    if format == "json" {
        let rows: Vec<Value> = matched
            .iter()
            .map(|idx| {
                let docs = idx
                    .runtime_if_ready()
                    .ok()
                    .flatten()
                    .map(|rt| rt.num_docs())
                    .unwrap_or(0);
                json!({
                    "health": "green",
                    "status": "open",
                    "index": idx.name,
                    "uuid": idx.uuid,
                    "pri": "1",
                    "rep": "0",
                    "docs.count": docs.to_string(),
                    "docs.deleted": "0",
                    "store.size": "0b",
                    "pri.store.size": "0b"
                })
            })
            .collect();
        return Ok(Json(Value::Array(rows)).into_response());
    }

    let mut lines = Vec::new();
    for idx in matched {
        let docs = idx
            .runtime_if_ready()
            .ok()
            .flatten()
            .map(|rt| rt.num_docs())
            .unwrap_or(0);
        lines.push(format!(
            "green open {} {} 1 0 {} 0 0b 0b",
            idx.name, idx.uuid, docs
        ));
    }
    Ok((StatusCode::OK, lines.join("\n") + "\n").into_response())
}

/// `GET /_cat/templates` and `GET /_cat/templates/:pattern`
pub async fn cat_templates(
    State(engine): State<Arc<Engine>>,
    name: Option<Path<String>>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    let pat = name.as_ref().map(|p| p.0.as_str());
    let templates = engine.get_template(pat);
    let format = params.get("format").map(|s| s.as_str()).unwrap_or("text");
    if format == "json" {
        let rows: Vec<Value> = templates
            .into_iter()
            .map(|(tname, body)| {
                let patterns = body
                    .get("index_patterns")
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "[]".to_string());
                let order = body
                    .get("order")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0)
                    .to_string();
                json!({
                    "name": tname,
                    "index_patterns": patterns,
                    "order": order,
                    "version": body.get("version").cloned().unwrap_or(Value::Null)
                })
            })
            .collect();
        return Json(Value::Array(rows)).into_response();
    }
    let lines: Vec<String> = templates.keys().map(|k| format!("{k} [] 0")).collect();
    (StatusCode::OK, lines.join("\n")).into_response()
}

/// `GET /_cat/aliases` and `GET /_cat/aliases/:pattern`
pub async fn cat_aliases(
    State(engine): State<Arc<Engine>>,
    alias: Option<Path<String>>,
    Query(params): Query<HashMap<String, String>>,
) -> EngineResult<Response> {
    let ap = alias.as_ref().map(|p| p.0.as_str());
    let map = engine.get_aliases_matching(None, ap)?;
    let format = params.get("format").map(|s| s.as_str()).unwrap_or("text");
    if format == "json" {
        let mut rows = Vec::new();
        for (idx, aliases) in map {
            for a in aliases {
                rows.push(json!({ "alias": a, "index": idx }));
            }
        }
        return Ok(Json(Value::Array(rows)).into_response());
    }
    let mut lines = Vec::new();
    for (idx, aliases) in map {
        for a in aliases {
            lines.push(format!("{a} {idx} - - -"));
        }
    }
    Ok((StatusCode::OK, lines.join("\n")).into_response())
}

/// `GET /_cat/health`
pub async fn cat_health(
    State(engine): State<Arc<Engine>>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    let shards = engine.list_all_indices().len();
    if params.get("format").map(|s| s.as_str()) == Some("json") {
        return Json(json!([{
            "cluster": engine.config.cluster_name,
            "status": "green",
            "node.total": "1",
            "node.data": "1",
            "shards": shards.to_string(),
            "pri": shards.to_string()
        }]))
        .into_response();
    }
    (
        StatusCode::OK,
        format!("0 {} green 1 1 {} {} 0 0 0 0 - 100.0%\n", engine.config.cluster_name, shards, shards),
    )
        .into_response()
}

// --- Aliases ---

/// `POST /_aliases`
pub async fn update_aliases(
    State(engine): State<Arc<Engine>>,
    body: Bytes,
) -> EngineResult<Json<AcknowledgedResponse>> {
    let v = parse_json_or_empty(&body)?;
    let actions = v
        .get("actions")
        .and_then(|a| a.as_array())
        .ok_or_else(|| EngineError::QueryParsing("[_aliases] requires [actions] array".to_string()))?;

    for action in actions {
        let obj = action
            .as_object()
            .ok_or_else(|| EngineError::QueryParsing("alias action must be an object".to_string()))?;
        if let Some(add) = obj.get("add").and_then(|x| x.as_object()) {
            let alias = add
                .get("alias")
                .and_then(|x| x.as_str())
                .ok_or_else(|| EngineError::QueryParsing("alias [add] requires [alias]".to_string()))?;
            if let Some(index) = add.get("index").and_then(|x| x.as_str()) {
                engine.add_alias(index, alias)?;
            } else if let Some(indices) = add.get("indices").and_then(|x| x.as_array()) {
                for iv in indices {
                    if let Some(idx_s) = iv.as_str() {
                        engine.add_alias(idx_s, alias)?;
                    }
                }
            }
        } else if let Some(rem) = obj.get("remove").and_then(|x| x.as_object()) {
            let alias = rem
                .get("alias")
                .and_then(|x| x.as_str())
                .ok_or_else(|| EngineError::QueryParsing("alias [remove] requires [alias]".to_string()))?;
            let index = rem.get("index").and_then(|x| x.as_str()).unwrap_or("*");
            engine.remove_alias(index, alias)?;
        } else if let Some(rem_idx) = obj.get("remove_index").and_then(|x| x.as_object()) {
            if let Some(index) = rem_idx.get("index").and_then(|x| x.as_str()) {
                let _ = engine.delete_index(index);
            }
        }
    }

    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

/// `GET /_alias`, `GET /_alias/:alias`, `GET /:index/_alias`, `GET /:index/_alias/:alias`
pub async fn get_aliases(
    State(engine): State<Arc<Engine>>,
    index: Option<&str>,
    alias: Option<&str>,
) -> EngineResult<Response> {
    let map = engine.get_aliases_matching(index, alias)?;
    if alias.is_some() && map.is_empty() {
        let alias_name = alias.unwrap_or("");
        return Ok((
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": format!("alias [{alias_name}] missing"),
                "status": 404
            })),
        )
            .into_response());
    }

    let mut out = Map::new();
    for (idx_name, alias_list) in map {
        let mut a_obj = Map::new();
        for a in alias_list {
            a_obj.insert(a, json!({}));
        }
        out.insert(idx_name, json!({ "aliases": Value::Object(a_obj) }));
    }
    Ok(Json(Value::Object(out)).into_response())
}

pub async fn get_all_aliases(State(engine): State<Arc<Engine>>) -> EngineResult<Response> {
    get_aliases(State(engine), None, None).await
}

pub async fn get_alias_by_name(
    State(engine): State<Arc<Engine>>,
    Path(alias): Path<String>,
) -> EngineResult<Response> {
    get_aliases(State(engine), None, Some(&alias)).await
}

pub async fn get_index_aliases(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> EngineResult<Response> {
    get_aliases(State(engine), Some(&index), None).await
}

pub async fn get_index_alias_by_name(
    State(engine): State<Arc<Engine>>,
    Path((index, alias)): Path<(String, String)>,
) -> EngineResult<Response> {
    get_aliases(State(engine), Some(&index), Some(&alias)).await
}

pub async fn put_index_alias(
    State(engine): State<Arc<Engine>>,
    Path((index, alias)): Path<(String, String)>,
) -> EngineResult<Json<AcknowledgedResponse>> {
    engine.add_alias(&index, &alias)?;
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

pub async fn delete_index_alias(
    State(engine): State<Arc<Engine>>,
    Path((index, alias)): Path<(String, String)>,
) -> EngineResult<Json<AcknowledgedResponse>> {
    engine.remove_alias(&index, &alias)?;
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

pub async fn head_alias(
    State(engine): State<Arc<Engine>>,
    Path(alias): Path<String>,
) -> StatusCode {
    match engine.get_aliases_matching(None, Some(&alias)) {
        Ok(m) if !m.is_empty() => StatusCode::OK,
        _ => StatusCode::NOT_FOUND,
    }
}

// --- Templates ---

pub async fn put_template(
    State(engine): State<Arc<Engine>>,
    Path(name): Path<String>,
    body: Bytes,
) -> EngineResult<Json<AcknowledgedResponse>> {
    let v = parse_json_or_empty(&body)?;
    engine.put_template(&name, v);
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

pub async fn get_templates(
    State(engine): State<Arc<Engine>>,
    name: Option<Path<String>>,
) -> Response {
    let pat = name.as_ref().map(|p| p.0.as_str());
    let map = engine.get_template(pat);
    if pat.is_some() && !pat.unwrap().contains('*') && map.is_empty() {
        return (StatusCode::NOT_FOUND, Json(json!({}))).into_response();
    }
    let out: Map<String, Value> = map.into_iter().collect();
    Json(Value::Object(out)).into_response()
}

pub async fn head_template(
    State(engine): State<Arc<Engine>>,
    Path(name): Path<String>,
) -> StatusCode {
    if engine.get_template(Some(&name)).is_empty() {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::OK
    }
}

pub async fn delete_template(
    State(engine): State<Arc<Engine>>,
    Path(name): Path<String>,
) -> Response {
    if engine.delete_template(&name) {
        Json(AcknowledgedResponse { acknowledged: true }).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": { "type": "index_template_missing_exception", "reason": format!("index_template [{name}] missing") },
                "status": 404
            })),
        )
            .into_response()
    }
}

pub async fn put_index_template(
    State(engine): State<Arc<Engine>>,
    Path(name): Path<String>,
    body: Bytes,
) -> EngineResult<Json<AcknowledgedResponse>> {
    let v = parse_json_or_empty(&body)?;
    engine.put_index_template(&name, v);
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

pub async fn get_index_templates(
    State(engine): State<Arc<Engine>>,
    name: Option<Path<String>>,
) -> Response {
    let pat = name.as_ref().map(|p| p.0.as_str());
    let list = engine.get_index_templates(pat);
    if pat.is_some() && !pat.unwrap().contains('*') && list.is_empty() {
        return (StatusCode::NOT_FOUND, Json(json!({ "index_templates": [] }))).into_response();
    }
    Json(json!({ "index_templates": list })).into_response()
}

pub async fn delete_index_template(
    State(engine): State<Arc<Engine>>,
    Path(name): Path<String>,
) -> Json<AcknowledgedResponse> {
    engine.delete_index_template(&name);
    Json(AcknowledgedResponse { acknowledged: true })
}

// --- Field Caps (Kibana Index Patterns & Discover) ---

/// `GET/POST /_field_caps` and `GET/POST /:index/_field_caps`
pub async fn field_caps(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
    Query(params): Query<HashMap<String, String>>,
) -> EngineResult<Json<Value>> {
    let matched = match index {
        Some(Path(pat)) => engine.resolve_indices(&pat).unwrap_or_default(),
        None => engine.list_all_indices(),
    };

    let field_filter = params.get("fields").map(|s| s.as_str()).unwrap_or("*");
    let field_patterns: Vec<&str> = field_filter
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    let mut index_names = Vec::with_capacity(matched.len());
    let mut fields_map = Map::new();

    for idx in matched {
        index_names.push(Value::String(idx.name.clone()));
        if let Some(rt) = idx.runtime_if_ready()? {
            rt.mapping.collect_field_caps(&mut fields_map);
        }
    }

    if !field_patterns.is_empty() && !field_patterns.contains(&"*") {
        fields_map.retain(|fname, _| {
            field_patterns
                .iter()
                .any(|pat| crate::engine::wildcard_match(pat, fname))
        });
    }

    Ok(Json(json!({
        "indices": Value::Array(index_names),
        "fields": Value::Object(fields_map)
    })))
}

// --- Multi-Get (`_mget`) ---

/// `GET/POST /_mget` and `GET/POST /:index/_mget`
pub async fn mget_handler(
    State(engine): State<Arc<Engine>>,
    default_index: Option<Path<String>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let req = parse_json_or_empty(&body)?;
    let default_idx = default_index.map(|p| p.0);

    let mut requests: Vec<(String, String)> = Vec::new();
    if let Some(docs) = req.get("docs").and_then(|v| v.as_array()) {
        for item in docs {
            let idx = item
                .get("_index")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| default_idx.clone())
                .ok_or_else(|| {
                    EngineError::IllegalArgument("mget item missing [_index]".to_string())
                })?;
            let id = item
                .get("_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| EngineError::IllegalArgument("mget item missing [_id]".to_string()))?
                .to_string();
            requests.push((idx, id));
        }
    } else if let Some(ids) = req.get("ids").and_then(|v| v.as_array()) {
        let idx = default_idx.ok_or_else(|| {
            EngineError::IllegalArgument("mget with [ids] requires target index in URL".to_string())
        })?;
        for id_v in ids {
            if let Some(id) = id_v.as_str() {
                requests.push((idx.clone(), id.to_string()));
            }
        }
    }

    let mut out_docs = Vec::with_capacity(requests.len());
    for (idx_name, id) in requests {
        match engine.get_index(&idx_name) {
            Ok(managed) => {
                let concrete = managed.name.clone();
                let found = match managed.runtime_if_ready()? {
                    Some(rt) => rt.get_doc_with_meta(&id)?,
                    None => None,
                };
                match found {
                    Some((src, meta)) => out_docs.push(json!({
                        "_index": concrete,
                        "_type": "_doc",
                        "_id": id,
                        "_version": meta.version,
                        "_seq_no": meta.seq_no,
                        "_primary_term": meta.primary_term,
                        "found": true,
                        "_source": src
                    })),
                    None => out_docs.push(json!({
                        "_index": concrete,
                        "_type": "_doc",
                        "_id": id,
                        "found": false
                    })),
                }
            }
            Err(_) => out_docs.push(json!({
                "_index": idx_name,
                "_type": "_doc",
                "_id": id,
                "found": false
            })),
        }
    }

    Ok(Json(json!({ "docs": Value::Array(out_docs) })))
}

// --- Multi-Search (`_msearch`) ---

/// `POST /_msearch` and `POST /:index/_msearch`
pub async fn msearch_handler(
    State(engine): State<Arc<Engine>>,
    default_index: Option<Path<String>>,
    Query(params): Query<HashMap<String, String>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let start = Instant::now();
    let total_as_int = params
        .get("rest_total_hits_as_int")
        .map(|s| s.as_str())
        == Some("true");
    let raw = std::str::from_utf8(&body)
        .map_err(|e| EngineError::QueryParsing(format!("msearch body must be UTF-8: {e}")))?;

    let trimmed = raw.strip_suffix('\n').unwrap_or(raw);
    let lines: Vec<&str> = trimmed
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    let default_idx = default_index.map(|p| p.0);
    let mut responses = Vec::new();
    let mut i = 0;

    while i + 1 < lines.len() {
        let header_line = lines[i];
        let body_line = lines[i + 1];
        i += 2;

        if header_line.trim().is_empty() && body_line.trim().is_empty() {
            continue;
        }

        let header: Value = if header_line.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(header_line).map_err(|e| {
                EngineError::QueryParsing(format!("invalid msearch header JSON: {e}"))
            })?
        };
        let search_body: Value = if body_line.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(body_line).map_err(|e| {
                EngineError::QueryParsing(format!("invalid msearch body JSON: {e}"))
            })?
        };

        let target_pattern = match header.get("index") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(","),
            _ => default_idx.clone().unwrap_or_else(|| "*".to_string()),
        };

        let item_resp = match execute_pattern_search(&engine, &target_pattern, Some(&search_body)) {
            Ok(sr) => {
                let mut v = serde_json::to_value(sr)
                    .map_err(|e| EngineError::Internal(e.to_string()))?;
                if total_as_int {
                    convert_total_hits_to_int(&mut v);
                }
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("status".to_string(), json!(200));
                }
                v
            }
            Err(err) => {
                let er = err.to_error_response();
                serde_json::to_value(er).unwrap_or_else(|_| json!({ "status": 400 }))
            }
        };
        responses.push(item_resp);
    }

    Ok(Json(json!({
        "took": start.elapsed().as_millis() as u64,
        "responses": Value::Array(responses)
    })))
}

pub fn convert_total_hits_to_int(search_json: &mut Value) {
    if let Some(hits) = search_json.get_mut("hits").and_then(|v| v.as_object_mut()) {
        if let Some(total_val) = hits.get("total").and_then(|t| t.get("value")).cloned() {
            hits.insert("total".to_string(), total_val);
        }
    }
}

pub fn execute_pattern_search(
    engine: &Engine,
    pattern: &str,
    body_val: Option<&Value>,
) -> EngineResult<crate::models::SearchResponse> {
    let parsed_req = parse_search_request(body_val)?;
    let matched_indices = engine.resolve_indices(pattern)?;
    if matched_indices.is_empty() {
        return Ok(crate::models::SearchResponse {
            took: 0,
            timed_out: false,
            _shards: ShardsInfo {
                total: 0,
                successful: 0,
                skipped: 0,
                failed: 0,
            },
            hits: crate::models::HitsEnvelope {
                total: crate::models::TotalHits {
                    value: 0,
                    relation: "eq".to_string(),
                },
                max_score: None,
                hits: Vec::new(),
            },
            aggregations: None,
        });
    }

    let mut runtimes = Vec::new();
    for idx in &matched_indices {
        if let Some(rt) = idx.runtime_if_ready()? {
            runtimes.push(rt);
        }
    }
    if runtimes.is_empty() {
        return empty_search_response(&parsed_req);
    }
    execute_multi_search(&runtimes, &parsed_req)
}

// --- Count (`_count`) ---

/// `GET/POST /_count` and `GET/POST /:index/_count`
pub async fn count_handler(
    State(engine): State<Arc<Engine>>,
    index: Option<Path<String>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let body_val = if body.is_empty() || body.iter().all(|b| b.is_ascii_whitespace()) {
        None
    } else {
        Some(parse_json_or_empty(&body)?)
    };
    let parsed = parse_search_request(body_val.as_ref())?;
    let matched = match index {
        Some(Path(pat)) => engine.resolve_indices(&pat)?,
        None => engine.list_all_indices(),
    };

    let mut total: usize = 0;
    let mut shards: u32 = 0;
    for idx in matched {
        if let Some(rt) = idx.runtime_if_ready()? {
            let q = build_tantivy_query(&parsed.query, &rt)?;
            let count = rt.searcher().search(&q, &Count)?;
            total += count;
            shards += 1;
        }
    }

    Ok(Json(json!({
        "count": total,
        "_shards": {
            "total": shards.max(1),
            "successful": shards.max(1),
            "skipped": 0,
            "failed": 0
        }
    })))
}

// --- Delete By Query & Reindex ---

/// `POST /:index/_delete_by_query`
pub async fn delete_by_query(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let start = Instant::now();
    let body_val = parse_json_or_empty(&body)?;
    let mut parsed = parse_search_request(Some(&body_val))?;
    parsed.size = 10_000;
    let matched = engine.resolve_indices(&index)?;

    let mut deleted_total: u64 = 0;
    for idx in matched {
        if let Some(rt) = idx.runtime_if_ready()? {
            let sr = crate::dsl::execute_search(&rt, &parsed)?;
            let ids: Vec<String> = sr.hits.hits.into_iter().map(|h| h._id).collect();
            if !ids.is_empty() {
                rt.execute_bulk_batch(|ctx| {
                    for id in &ids {
                        if ctx.delete(id).is_ok() {
                            deleted_total += 1;
                        }
                    }
                })?;
            }
        }
    }

    Ok(Json(json!({
        "took": start.elapsed().as_millis() as u64,
        "timed_out": false,
        "total": deleted_total,
        "deleted": deleted_total,
        "batches": 1,
        "version_conflicts": 0,
        "noops": 0,
        "failures": []
    })))
}

/// `POST /_reindex`
pub async fn reindex_handler(
    State(engine): State<Arc<Engine>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let start = Instant::now();
    let v = parse_json_or_empty(&body)?;
    let src_index = v
        .pointer("/source/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires source.index".to_string()))?;
    let dst_index = v
        .pointer("/dest/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires dest.index".to_string()))?;

    let mut parsed = parse_search_request(None)?;
    parsed.size = 10_000;
    let sr = execute_pattern_search(&engine, src_index, None)?;
    let hits = sr.hits.hits;
    let mut created: u64 = 0;

    if !hits.is_empty() {
        let first_doc = hits[0]._source.clone().unwrap_or_else(|| json!({}));
        let dst_rt = engine.get_or_init_runtime(dst_index, &first_doc)?;
        dst_rt.execute_bulk_batch(|ctx| {
            for h in &hits {
                if let Some(src) = &h._source {
                    if ctx.upsert(&h._id, src).is_ok() {
                        created += 1;
                    }
                }
            }
        })?;
    }

    Ok(Json(json!({
        "took": start.elapsed().as_millis() as u64,
        "timed_out": false,
        "total": created,
        "updated": 0,
        "created": created,
        "deleted": 0,
        "batches": 1,
        "version_conflicts": 0,
        "noops": 0,
        "failures": []
    })))
}

/// `POST /_refresh` and `GET /_refresh`
pub async fn refresh_all(State(engine): State<Arc<Engine>>) -> EngineResult<Json<Value>> {
    engine.refresh_all()?;
    Ok(Json(json!({ "_shards": ShardsInfo::single_ok() })))
}

/// `GET /_search` and `POST /_search` (cluster-wide)
pub async fn search_all(
    State(engine): State<Arc<Engine>>,
    Query(params): Query<HashMap<String, String>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let body_val = if body.is_empty() || body.iter().all(|b| b.is_ascii_whitespace()) {
        None
    } else {
        Some(parse_json_or_empty(&body)?)
    };
    let resp = execute_pattern_search(&engine, "*", body_val.as_ref())?;
    let mut json_val =
        serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
    if params.get("rest_total_hits_as_int").map(|s| s.as_str()) == Some("true") {
        convert_total_hits_to_int(&mut json_val);
    }
    Ok(Json(json_val))
}
