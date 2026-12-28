use std::time::Instant;

use http::StatusCode;
use serde_json::{json, Map, Value};
use tantivy::collector::Count;

use crate::api::http::{ApiRequest, ApiResponse};
use crate::dsl::query::build_tantivy_query;
use crate::dsl::{empty_search_response, execute_multi_search, parse_search_request};
use crate::engine::{Engine, ManagedIndex};
use crate::error::{EngineError, EngineResult};
use crate::models::{AcknowledgedResponse, ShardsInfo};
use crate::simd;

fn parse_json_or_empty(bytes: &[u8]) -> EngineResult<Value> {
    if bytes.is_empty() || simd::is_all_ascii_whitespace(bytes) {
        return Ok(json!({}));
    }
    simd::parse_json_value(bytes)
}

// --- Cluster & Node Info ---

pub fn get_nodes(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let engine = req.engine;
    let mut nodes_map = Map::new();
    nodes_map.insert(
        engine.node_id.clone(),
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

    Ok(req.json_ok(&json!({
        "_nodes": { "total": 1, "successful": 1, "failed": 0 },
        "cluster_name": engine.config.cluster_name,
        "nodes": Value::Object(nodes_map)
    })))
}

pub fn cluster_health(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let shard_count = match req.param("index") {
        Some(pat) => req
            .engine
            .resolve_index_names(pat)
            .map(|v| v.len())
            .unwrap_or(0),
        None => req.engine.list_all_indices().len(),
    };
    Ok(req.json_ok(&json!({
        "cluster_name": req.engine.config.cluster_name,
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

pub fn get_cluster_settings(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    Ok(req.json_ok(&req.engine.get_cluster_settings()))
}

pub fn put_cluster_settings(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let v = parse_json_or_empty(req.body)?;
    Ok(req.json_ok(&req.engine.update_cluster_settings(&v)))
}

pub fn cluster_state(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let engine = req.engine;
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
    Ok(req.json_ok(&json!({
        "cluster_name": engine.config.cluster_name,
        "cluster_uuid": engine.cluster_uuid,
        "version": 1,
        "state_uuid": engine.cluster_uuid,
        "master_node": engine.node_id,
        "metadata": {
            "cluster_uuid": engine.cluster_uuid,
            "indices": Value::Object(indices_meta)
        }
    })))
}

pub fn cluster_stats(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let engine = req.engine;
    let indices = engine.list_all_indices();
    let total_docs: u64 = indices
        .iter()
        .filter_map(|i| i.runtime_if_ready().ok().flatten())
        .map(|rt| rt.num_docs())
        .sum();
    Ok(req.json_ok(&json!({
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
    })))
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

pub fn head_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let exists = if index.contains('*') || index.contains(',') {
        req.engine
            .resolve_index_names(index)
            .is_ok_and(|v| !v.is_empty())
    } else {
        req.engine.index_or_alias_exists(index)
    };
    Ok(ApiResponse::empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

pub fn get_index_info(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let matched = req.engine.resolve_indices(index)?;
    let mut out = Map::new();
    for idx in matched {
        out.insert(idx.name.clone(), index_metadata_object(req.engine, &idx));
    }
    Ok(req.json_ok(&Value::Object(out)))
}

pub fn get_mapping(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let matched = match req.param("index") {
        Some(pat) => req.engine.resolve_indices(pat)?,
        None => req.engine.list_all_indices(),
    };
    let mut out = Map::new();
    for idx in matched {
        let mappings = idx
            .runtime_if_ready()?
            .map(|rt| rt.mapping.to_es_mapping_json())
            .unwrap_or_else(|| json!({}));
        out.insert(idx.name.clone(), json!({ "mappings": mappings }));
    }
    Ok(req.json_ok(&Value::Object(out)))
}

pub fn put_mapping(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let _ = req.engine.resolve_indices(index)?;
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn get_settings(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let matched = match req.param("index") {
        Some(pat) => req.engine.resolve_indices(pat)?,
        None => req.engine.list_all_indices(),
    };
    let mut out = Map::new();
    for idx in matched {
        out.insert(idx.name.clone(), json!({ "settings": idx.settings_json() }));
    }
    Ok(req.json_ok(&Value::Object(out)))
}

pub fn put_settings(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let patch = parse_json_or_empty(req.body)?;
    let matched = req.engine.resolve_indices(index)?;
    for idx in matched {
        idx.update_settings(&patch);
    }
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn cat_indices(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let matched = match req.param("index") {
        Some(pat) => req.engine.resolve_indices(pat).unwrap_or_default(),
        None => req.engine.list_all_indices(),
    };

    if req.query_param("format").as_deref() == Some("json") {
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
        return Ok(req.json_ok(&Value::Array(rows)));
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
    Ok(ApiResponse::text(StatusCode::OK, lines.join("\n") + "\n"))
}

pub fn cat_templates(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let pat = req.param("name");
    let templates = req.engine.get_template(pat);
    if req.query_param("format").as_deref() == Some("json") {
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
        return Ok(req.json_ok(&Value::Array(rows)));
    }
    let lines: Vec<String> = templates.keys().map(|k| format!("{k} [] 0")).collect();
    Ok(ApiResponse::text(StatusCode::OK, lines.join("\n")))
}

pub fn cat_aliases(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let ap = req.param("alias");
    let map = req.engine.get_aliases_matching(None, ap)?;
    if req.query_param("format").as_deref() == Some("json") {
        let mut rows = Vec::new();
        for (idx, aliases) in map {
            for a in aliases {
                rows.push(json!({ "alias": a, "index": idx }));
            }
        }
        return Ok(req.json_ok(&Value::Array(rows)));
    }
    let mut lines = Vec::new();
    for (idx, aliases) in map {
        for a in aliases {
            lines.push(format!("{a} {idx} - - -"));
        }
    }
    Ok(ApiResponse::text(StatusCode::OK, lines.join("\n")))
}

pub fn cat_health(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let shards = req.engine.list_all_indices().len();
    if req.query_param("format").as_deref() == Some("json") {
        return Ok(req.json_ok(&json!([{
            "cluster": req.engine.config.cluster_name,
            "status": "green",
            "node.total": "1",
            "node.data": "1",
            "shards": shards.to_string(),
            "pri": shards.to_string()
        }])));
    }
    Ok(ApiResponse::text(
        StatusCode::OK,
        format!(
            "0 {} green 1 1 {} {} 0 0 0 0 - 100.0%\n",
            req.engine.config.cluster_name, shards, shards
        ),
    ))
}

// --- Aliases ---

pub fn update_aliases(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let v = parse_json_or_empty(req.body)?;
    let actions = v
        .get("actions")
        .and_then(|a| a.as_array())
        .ok_or_else(|| {
            EngineError::QueryParsing("[_aliases] requires [actions] array".to_string())
        })?;

    for action in actions {
        let obj = action
            .as_object()
            .ok_or_else(|| EngineError::QueryParsing("alias action must be an object".to_string()))?;
        if let Some(add) = obj.get("add").and_then(|x| x.as_object()) {
            let alias = add
                .get("alias")
                .and_then(|x| x.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing("alias [add] requires [alias]".to_string())
                })?;
            if let Some(index) = add.get("index").and_then(|x| x.as_str()) {
                req.engine.add_alias(index, alias)?;
            } else if let Some(indices) = add.get("indices").and_then(|x| x.as_array()) {
                for iv in indices {
                    if let Some(idx_s) = iv.as_str() {
                        req.engine.add_alias(idx_s, alias)?;
                    }
                }
            }
        } else if let Some(rem) = obj.get("remove").and_then(|x| x.as_object()) {
            let alias = rem
                .get("alias")
                .and_then(|x| x.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing("alias [remove] requires [alias]".to_string())
                })?;
            let index = rem.get("index").and_then(|x| x.as_str()).unwrap_or("*");
            req.engine.remove_alias(index, alias)?;
        } else if let Some(rem_idx) = obj.get("remove_index").and_then(|x| x.as_object()) {
            if let Some(index) = rem_idx.get("index").and_then(|x| x.as_str()) {
                let _ = req.engine.delete_index(index);
            }
        }
    }

    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn get_aliases(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index");
    let alias = req.param("alias");
    let map = req.engine.get_aliases_matching(index, alias)?;
    if let Some(alias_name) = alias {
        if map.is_empty() {
            return Ok(req.json_status(
                StatusCode::NOT_FOUND,
                &json!({
                    "error": format!("alias [{alias_name}] missing"),
                    "status": 404
                }),
            ));
        }
    }

    let mut out = Map::new();
    for (idx_name, alias_list) in map {
        let mut a_obj = Map::new();
        for a in alias_list {
            a_obj.insert(a, json!({}));
        }
        out.insert(idx_name, json!({ "aliases": Value::Object(a_obj) }));
    }
    Ok(req.json_ok(&Value::Object(out)))
}

pub fn put_index_alias(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let alias = req.param("alias").unwrap_or_default();
    req.engine.add_alias(index, alias)?;
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn delete_index_alias(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let alias = req.param("alias").unwrap_or_default();
    req.engine.remove_alias(index, alias)?;
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn head_alias(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let alias = req.param("alias").unwrap_or_default();
    let exists = req
        .engine
        .get_aliases_matching(None, Some(alias))
        .is_ok_and(|m| !m.is_empty());
    Ok(ApiResponse::empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

// --- Templates ---

pub fn put_template(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let name = req.param("name").unwrap_or_default();
    let v = parse_json_or_empty(req.body)?;
    req.engine.put_template(name, v);
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn get_templates(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let pat = req.param("name");
    let map = req.engine.get_template(pat);
    if let Some(p) = pat {
        if !p.contains('*') && map.is_empty() {
            return Ok(req.json_status(StatusCode::NOT_FOUND, &json!({})));
        }
    }
    let out: Map<String, Value> = map.into_iter().collect();
    Ok(req.json_ok(&Value::Object(out)))
}

pub fn head_template(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let name = req.param("name").unwrap_or_default();
    let exists = !req.engine.get_template(Some(name)).is_empty();
    Ok(ApiResponse::empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

pub fn delete_template(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let name = req.param("name").unwrap_or_default();
    if req.engine.delete_template(name) {
        Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
    } else {
        Ok(req.json_status(
            StatusCode::NOT_FOUND,
            &json!({
                "error": { "type": "index_template_missing_exception", "reason": format!("index_template [{name}] missing") },
                "status": 404
            }),
        ))
    }
}

pub fn put_index_template(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let name = req.param("name").unwrap_or_default();
    let v = parse_json_or_empty(req.body)?;
    req.engine.put_index_template(name, v);
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

pub fn get_index_templates(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let pat = req.param("name");
    let list = req.engine.get_index_templates(pat);
    if let Some(p) = pat {
        if !p.contains('*') && list.is_empty() {
            return Ok(req.json_status(StatusCode::NOT_FOUND, &json!({ "index_templates": [] })));
        }
    }
    Ok(req.json_ok(&json!({ "index_templates": list })))
}

pub fn delete_index_template(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let name = req.param("name").unwrap_or_default();
    req.engine.delete_index_template(name);
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

// --- Field Caps ---

pub fn field_caps(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let matched = match req.param("index") {
        Some(pat) => req.engine.resolve_indices(pat).unwrap_or_default(),
        None => req.engine.list_all_indices(),
    };

    let field_filter = req.query_param("fields").unwrap_or_else(|| "*".to_string());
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

    Ok(req.json_ok(&json!({
        "indices": Value::Array(index_names),
        "fields": Value::Object(fields_map)
    })))
}

// --- Multi-Get (`_mget`) ---

pub fn mget_handler(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let body_val = parse_json_or_empty(req.body)?;
    let default_idx = req.param("index").map(|s| s.to_string());

    let mut requests: Vec<(String, String)> = Vec::new();
    if let Some(docs) = body_val.get("docs").and_then(|v| v.as_array()) {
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
    } else if let Some(ids) = body_val.get("ids").and_then(|v| v.as_array()) {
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
        match req.engine.get_index(&idx_name) {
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

    Ok(req.json_ok(&json!({ "docs": Value::Array(out_docs) })))
}

// --- Multi-Search (`_msearch`, SIMD NDJSON + simd-json) ---

pub fn msearch_handler(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let start = Instant::now();
    let total_as_int = req.query_param("rest_total_hits_as_int").as_deref() == Some("true");
    let lines = simd::split_ndjson_lines(req.body);
    let default_idx = req.param("index").map(|s| s.to_string());
    let mut responses = Vec::with_capacity(lines.len() / 2 + 1);
    let mut i = 0;

    while i + 1 < lines.len() {
        let header_line = lines[i];
        let body_line = lines[i + 1];
        i += 2;

        if simd::is_all_ascii_whitespace(header_line) && simd::is_all_ascii_whitespace(body_line)
        {
            continue;
        }

        let header: Value = if simd::is_all_ascii_whitespace(header_line) {
            json!({})
        } else {
            simd::parse_json_value(header_line)?
        };
        let search_body: Value = if simd::is_all_ascii_whitespace(body_line) {
            json!({})
        } else {
            simd::parse_json_value(body_line)?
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

        let item_resp = match execute_pattern_search(req.engine, &target_pattern, Some(&search_body))
        {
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

    Ok(req.json_ok(&json!({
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

pub fn count_handler(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let body_val = if req.body.is_empty() || simd::is_all_ascii_whitespace(req.body) {
        None
    } else {
        Some(parse_json_or_empty(req.body)?)
    };
    let parsed = parse_search_request(body_val.as_ref())?;
    let matched = match req.param("index") {
        Some(pat) => req.engine.resolve_indices(pat)?,
        None => req.engine.list_all_indices(),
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

    Ok(req.json_ok(&json!({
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

pub fn delete_by_query(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let start = Instant::now();
    let index = req.param("index").unwrap_or_default();
    let body_val = parse_json_or_empty(req.body)?;
    let mut parsed = parse_search_request(Some(&body_val))?;
    parsed.size = 10_000;
    let matched = req.engine.resolve_indices(index)?;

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

    Ok(req.json_ok(&json!({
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

pub fn reindex_handler(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let start = Instant::now();
    let v = parse_json_or_empty(req.body)?;
    let src_index = v
        .pointer("/source/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires source.index".to_string()))?;
    let dst_index = v
        .pointer("/dest/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires dest.index".to_string()))?;

    let sr = execute_pattern_search(req.engine, src_index, None)?;
    let hits = sr.hits.hits;
    let mut created: u64 = 0;

    if !hits.is_empty() {
        let first_doc = hits[0]._source.clone().unwrap_or_else(|| json!({}));
        let dst_rt = req.engine.get_or_init_runtime(dst_index, &first_doc)?;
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

    Ok(req.json_ok(&json!({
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

pub fn refresh_all(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    req.engine.refresh_all()?;
    Ok(req.json_ok(&json!({ "_shards": ShardsInfo::single_ok() })))
}

pub fn search_all(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let body_val = if req.body.is_empty() || simd::is_all_ascii_whitespace(req.body) {
        None
    } else {
        Some(parse_json_or_empty(req.body)?)
    };
    let resp = execute_pattern_search(req.engine, "*", body_val.as_ref())?;
    if req.query_param("rest_total_hits_as_int").as_deref() == Some("true") {
        let mut json_val =
            serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
        convert_total_hits_to_int(&mut json_val);
        Ok(req.json_ok(&json_val))
    } else {
        Ok(req.json_ok(&resp))
    }
}
