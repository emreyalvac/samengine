use std::time::Instant;

use http::StatusCode;
use serde_json::{json, Map, Value};

use crate::api::http::{ApiRequest, ApiResponse};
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
    if let Some(cluster) = req.cluster {
        let nodes = cluster.all_nodes();
        let alive_nodes = nodes.iter().filter(|n| n.alive).count();
        let indices = match req.param("index") {
            Some(pat) => cluster.resolve_active_indices(pat).unwrap_or_default(),
            None => cluster.active_indices(),
        };
        let mut active_primary = 0u32;
        let mut active_total = 0u32;
        let mut unassigned = 0u32;
        for meta in &indices {
            let assigns = cluster.shard_assignments(meta);
            active_primary += assigns.len() as u32;
            for a in &assigns {
                active_total += 1 + a.replicas.len() as u32;
                let expected_reps = meta.number_of_replicas as usize;
                if a.replicas.len() < expected_reps {
                    unassigned += (expected_reps - a.replicas.len()) as u32;
                }
            }
        }
        let status = if unassigned > 0 { "yellow" } else { "green" };
        let pct = if active_total + unassigned == 0 {
            100.0
        } else {
            (active_total as f64 / (active_total + unassigned) as f64) * 100.0
        };
        return Ok(req.json_ok(&json!({
            "cluster_name": req.engine.config.cluster_name,
            "status": status,
            "timed_out": false,
            "number_of_nodes": alive_nodes,
            "number_of_data_nodes": alive_nodes,
            "active_primary_shards": active_primary,
            "active_shards": active_total,
            "relocating_shards": 0,
            "initializing_shards": 0,
            "unassigned_shards": unassigned,
            "delayed_unassigned_shards": 0,
            "number_of_pending_tasks": 0,
            "number_of_in_flight_fetch": 0,
            "task_max_waiting_in_queue_millis": 0,
            "active_shards_percent_as_number": pct,
            "replication": cluster.replicator.stats.snapshot()
        })));
    }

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
    let matched = req.engine.resolve_indices(index)?;
    let spec: crate::models::MappingsSpec = if req.body.is_empty()
        || simd::is_all_ascii_whitespace(req.body)
    {
        crate::models::MappingsSpec::default()
    } else {
        simd::parse_json(req.body)?
    };
    let parsed_new = crate::mapping::IndexMapping::from_spec(Some(&spec))?;
    for idx in &matched {
        if let Some(rt) = req.engine.apply_mapping_to_pending(idx, &spec)? {
            if idx.name.starts_with('.') {
                continue;
            }
            if let Some(ref new_mapping) = parsed_new {
                for (fname, ftype) in &new_mapping.fields {
                    match rt.mapping.field_type(fname) {
                        Some(existing) if existing == *ftype => {}
                        Some(existing) => {
                            return Err(EngineError::IllegalArgument(format!(
                                "mapper [{fname}] of different type, current_type [{}], merged_type [{}]",
                                existing.as_str(),
                                ftype.as_str()
                            )));
                        }
                        None => {
                            return Err(EngineError::IllegalArgument(format!(
                                "cannot add new mapped field [{fname}] to index [{}]: Tantivy schemas are immutable after index creation",
                                idx.name
                            )));
                        }
                    }
                }
                for (vname, vspec) in &new_mapping.vector_fields {
                    match rt.mapping.vector_fields.get(vname) {
                        Some(existing) if existing == vspec => {}
                        Some(_) => {
                            return Err(EngineError::IllegalArgument(format!(
                                "mapper [{vname}] of different dense_vector parameters in index [{}]",
                                idx.name
                            )));
                        }
                        None => {
                            return Err(EngineError::IllegalArgument(format!(
                                "cannot add new dense_vector field [{vname}] to index [{}]: Tantivy schemas are immutable after index creation",
                                idx.name
                            )));
                        }
                    }
                }
            }
        }
    }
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
            let index = rem_idx
                .get("index")
                .and_then(|x| x.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing(
                        "alias [remove_index] requires [index]".to_string(),
                    )
                })?;
            req.engine.delete_index(index)?;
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

    let mut requests: Vec<(String, String, crate::dsl::SourceFilter)> = Vec::new();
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
            let id = match item.get("_id") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => {
                    return Err(EngineError::IllegalArgument(
                        "mget item missing [_id]".to_string(),
                    ));
                }
            };
            let sf = crate::dsl::SourceFilter::parse(item.get("_source"))?;
            requests.push((idx, id, sf));
        }
    } else if let Some(ids) = body_val.get("ids").and_then(|v| v.as_array()) {
        let idx = default_idx.ok_or_else(|| {
            EngineError::IllegalArgument("mget with [ids] requires target index in URL".to_string())
        })?;
        for id_v in ids {
            match id_v {
                Value::String(id) => requests.push((idx.clone(), id.clone(), crate::dsl::SourceFilter::All)),
                Value::Number(n) => requests.push((idx.clone(), n.to_string(), crate::dsl::SourceFilter::All)),
                _ => {}
            }
        }
    }

    let mut out_docs = Vec::with_capacity(requests.len());
    for (idx_name, id, source_filter) in requests {
        match req.engine.get_indices_for_lookup(&idx_name) {
            Ok(candidates) => {
                let mut found_hit = None;
                for managed in &candidates {
                    if let Some(rt) = managed.runtime_if_ready()? {
                        if let Some((src_opt, meta)) = rt.get_doc_with_meta(&id)? {
                            found_hit = Some((managed.name.clone(), src_opt, meta));
                            break;
                        }
                    }
                }
                match found_hit {
                    Some((concrete, src_opt, meta)) => {
                        let mut doc_obj = json!({
                            "_index": concrete,
                            "_type": "_doc",
                            "_id": id,
                            "_version": meta.version,
                            "_seq_no": meta.seq_no,
                            "_primary_term": meta.primary_term,
                            "found": true,
                        });
                        if let Some(src) = src_opt.and_then(|s| source_filter.apply(s)) {
                            if let Some(m) = doc_obj.as_object_mut() {
                                m.insert("_source".to_string(), src);
                            }
                        }
                        out_docs.push(doc_obj);
                    }
                    None => out_docs.push(json!({
                        "_index": candidates[0].name,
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

    if i < lines.len() && !simd::is_all_ascii_whitespace(lines[i]) {
        return Err(EngineError::IllegalArgument(format!(
            "unpaired NDJSON header line at line {} in _msearch request",
            i + 1
        )));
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
    if let Some(cluster) = req.cluster {
        let pattern = req.param("index").unwrap_or("*");
        let (total, shards) = cluster.count(pattern, req.body)?;
        return Ok(req.json_ok(&json!({
            "count": total,
            "_shards": shards
        })));
    }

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
            let count = crate::dsl::count_with_write_buffer(&rt, &parsed.query)?;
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
    let commit = match req.query_param("refresh").as_deref() {
        None | Some("true") | Some("wait_for") | Some("") => true,
        Some("false") => false,
        Some(other) => {
            return Err(EngineError::IllegalArgument(format!(
                "invalid refresh parameter [{other}]; expected true, false, or wait_for"
            )));
        }
    };
    let body_val = parse_json_or_empty(req.body)?;
    let parsed = parse_search_request(Some(&body_val))?;
    let matched = req.engine.resolve_indices(index)?;

    let mut total_matched: u64 = 0;
    let mut deleted_total: u64 = 0;
    let mut failures: Vec<Value> = Vec::new();
    let mut batches: u64 = 0;

    for idx in matched {
        if let Some(rt) = idx.runtime_if_ready()? {
            let docs = crate::dsl::scan_all_matching_docs(&rt, &parsed.query, false, None)?;
            if !docs.is_empty() {
                batches += 1;
                total_matched += docs.len() as u64;
                let idx_name = rt.name.clone();
                rt.execute_bulk_batch_with_commit(commit, |ctx| {
                    for (id, _) in &docs {
                        match ctx.delete(id) {
                            Ok((true, _)) => deleted_total += 1,
                            Ok((false, _)) => {}
                            Err(e) => failures.push(json!({
                                "index": idx_name,
                                "id": id,
                                "cause": e.to_error_response().error,
                                "status": e.status_code().as_u16()
                            })),
                        }
                    }
                })?;
            }
        }
    }

    Ok(req.json_ok(&json!({
        "took": start.elapsed().as_millis() as u64,
        "timed_out": false,
        "total": total_matched,
        "deleted": deleted_total,
        "batches": batches,
        "version_conflicts": 0,
        "noops": 0,
        "failures": failures
    })))
}

pub fn reindex_handler(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let start = Instant::now();
    let commit = match req.query_param("refresh").as_deref() {
        None | Some("true") | Some("wait_for") | Some("") => true,
        Some("false") => false,
        Some(other) => {
            return Err(EngineError::IllegalArgument(format!(
                "invalid refresh parameter [{other}]; expected true, false, or wait_for"
            )));
        }
    };
    let v = parse_json_or_empty(req.body)?;
    let src_index = v
        .pointer("/source/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires source.index".to_string()))?;
    let dst_index = v
        .pointer("/dest/index")
        .and_then(|x| x.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[_reindex] requires dest.index".to_string()))?;
    let src_query = match v.pointer("/source/query") {
        Some(q) => crate::dsl::query::parse_query(q)?,
        None => crate::dsl::query::QueryNode::MatchAll { boost: None },
    };
    let src_filter = crate::dsl::SourceFilter::parse(v.pointer("/source/_source"))?;
    let max_docs = v
        .get("max_docs")
        .and_then(|x| x.as_u64())
        .map(|n| n as usize);
    let op_type_create = match v.pointer("/dest/op_type").and_then(|x| x.as_str()) {
        None | Some("index") => false,
        Some("create") => true,
        Some(other) => {
            return Err(EngineError::IllegalArgument(format!(
                "invalid dest.op_type [{other}]; expected \"index\" or \"create\""
            )));
        }
    };

    let src_indices = req.engine.resolve_indices(src_index)?;
    let mut all_docs: Vec<(String, Value)> = Vec::new();
    let mut remaining = max_docs;

    for idx in &src_indices {
        if remaining == Some(0) {
            break;
        }
        if let Some(rt) = idx.runtime_if_ready()? {
            let scanned = crate::dsl::scan_all_matching_docs(&rt, &src_query, true, remaining)?;
            for (id, src_opt) in scanned {
                if let Some(src) = src_opt.and_then(|s| src_filter.apply(s)) {
                    all_docs.push((id, src));
                    if let Some(ref mut rem) = remaining {
                        *rem = rem.saturating_sub(1);
                        if *rem == 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut created: u64 = 0;
    let mut updated: u64 = 0;
    let mut version_conflicts: u64 = 0;
    let mut failures: Vec<Value> = Vec::new();

    if !all_docs.is_empty() {
        let first_doc = &all_docs[0].1;
        let dst_rt = req.engine.get_or_init_runtime(dst_index, first_doc)?;
        let dst_name = dst_rt.name.clone();
        dst_rt.execute_bulk_batch_with_commit(commit, |ctx| {
            ctx.reserve_capacity(all_docs.len());
            for (id, src) in &all_docs {
                if op_type_create {
                    let raw = serde_json::to_string(src).unwrap_or_default();
                    match crate::mapping::json_to_tantivy_doc(
                        id,
                        src,
                        &raw,
                        &dst_rt.mapping,
                        &dst_rt.handles,
                    )
                    .and_then(|(doc, _, vecs)| ctx.create_prebuilt(id, doc, &vecs, Some(&raw)))
                    {
                        Ok(_) => created += 1,
                        Err(EngineError::VersionConflict(msg)) => {
                            version_conflicts += 1;
                            failures.push(json!({
                                "index": dst_name,
                                "id": id,
                                "cause": { "type": "version_conflict_engine_exception", "reason": msg },
                                "status": 409
                            }));
                        }
                        Err(e) => failures.push(json!({
                            "index": dst_name,
                            "id": id,
                            "cause": e.to_error_response().error,
                            "status": e.status_code().as_u16()
                        })),
                    }
                } else {
                    match ctx.upsert(id, src) {
                        Ok((true, _)) => updated += 1,
                        Ok((false, _)) => created += 1,
                        Err(e) => failures.push(json!({
                            "index": dst_name,
                            "id": id,
                            "cause": e.to_error_response().error,
                            "status": e.status_code().as_u16()
                        })),
                    }
                }
            }
        })?;
    }

    Ok(req.json_ok(&json!({
        "took": start.elapsed().as_millis() as u64,
        "timed_out": false,
        "total": created + updated,
        "updated": updated,
        "created": created,
        "deleted": 0,
        "batches": if all_docs.is_empty() { 0 } else { 1 },
        "version_conflicts": version_conflicts,
        "noops": 0,
        "failures": failures
    })))
}

pub fn refresh_all(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    req.engine.refresh_all()?;
    Ok(req.json_ok(&json!({ "_shards": ShardsInfo::single_ok() })))
}

pub fn search_all(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    crate::api::handlers::execute_cached_search_response(req, "*")
}
