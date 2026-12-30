use std::sync::Arc;

use http::StatusCode;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::api::bulk::execute_bulk;
use crate::api::http::{ApiRequest, ApiResponse};
use crate::api::kibana::convert_total_hits_to_int;
use crate::dsl::{
    empty_search_response, execute_multi_search, execute_search_compact_json, parse_search_request,
};
use crate::engine::cache::QueryCache;
use crate::engine::ConcurrencyCheck;
use crate::error::{EngineError, EngineResult};
use crate::models::{
    AcknowledgedResponse, CreateIndexRequest, CreateIndexResponse, DeleteDocResponse,
    GetDocResponse, IndexDocResponse, NodeInfoResponse, RefreshResponse, ShardsInfo, VersionInfo,
};
use crate::simd;

#[derive(Debug, Deserialize, Default)]
struct WriteQueryParams {
    #[serde(default)]
    refresh: Option<String>,
    #[serde(default)]
    op_type: Option<String>,
    #[serde(default)]
    if_seq_no: Option<u64>,
    #[serde(default)]
    if_primary_term: Option<u64>,
    #[serde(default)]
    _source: Option<String>,
    #[serde(default)]
    _source_includes: Option<String>,
    #[serde(default)]
    _source_excludes: Option<String>,
}

impl WriteQueryParams {
    fn from_req(req: &ApiRequest<'_>) -> Self {
        req.query
            .and_then(|q| serde_urlencoded::from_str(q).ok())
            .unwrap_or_default()
    }

    fn should_refresh(&self) -> EngineResult<bool> {
        match self.refresh.as_deref() {
            None | Some("false") => Ok(false),
            Some("true") | Some("wait_for") | Some("") => Ok(true),
            Some(other) => Err(EngineError::IllegalArgument(format!(
                "invalid refresh parameter [{other}]; expected true, false, or wait_for"
            ))),
        }
    }

    fn concurrency_check(&self) -> ConcurrencyCheck {
        ConcurrencyCheck {
            if_seq_no: self.if_seq_no,
            if_primary_term: self.if_primary_term,
        }
    }
}

fn parse_optional_json<T: serde::de::DeserializeOwned + Default>(bytes: &[u8]) -> EngineResult<T> {
    if bytes.is_empty() || simd::is_all_ascii_whitespace(bytes) {
        return Ok(T::default());
    }
    simd::parse_json(bytes)
}

fn parse_required_json_value(bytes: &[u8]) -> EngineResult<Value> {
    if bytes.is_empty() || simd::is_all_ascii_whitespace(bytes) {
        return Err(EngineError::QueryParsing(
            "request body must contain a JSON object".to_string(),
        ));
    }
    simd::parse_json_value(bytes)
}

/// `GET /` and `HEAD /`
pub fn root_info(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let resp = NodeInfoResponse {
        name: req.engine.config.node_name.clone(),
        cluster_name: req.engine.config.cluster_name.clone(),
        cluster_uuid: req.engine.cluster_uuid.clone(),
        version: VersionInfo {
            number: "7.10.2".to_string(),
            build_flavor: "oss".to_string(),
            build_type: "tar".to_string(),
            build_hash: "747e1cc71def077253878a59143c1f785afa92b9".to_string(),
            build_date: "2021-01-13T00:42:12.435326Z".to_string(),
            build_snapshot: false,
            lucene_version: "8.7.0".to_string(),
            minimum_wire_compatibility_version: "6.8.0".to_string(),
            minimum_index_compatibility_version: "6.0.0-beta1".to_string(),
            storage_mode: req.engine.storage_mode().to_string(),
            engine: "sam_engine (tantivy + monoio + simd)".to_string(),
        },
        tagline: "You Know, for Search".to_string(),
    };
    Ok(req.json_ok(&resp))
}

/// `PUT /{index}`
pub fn create_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default().to_string();
    let create_req: CreateIndexRequest = parse_optional_json(req.body)?;
    req.engine.create_index(&index, create_req)?;
    Ok(req.json_ok(&CreateIndexResponse {
        acknowledged: true,
        shards_acknowledged: true,
        index,
    }))
}

/// `DELETE /{index}`
pub fn delete_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    req.engine.delete_index(index)?;
    Ok(req.json_ok(&AcknowledgedResponse { acknowledged: true }))
}

/// `PUT /{index}/_doc/{id}` and `POST /{index}/_doc/{id}`
pub fn upsert_doc_with_id(req: &ApiRequest<'_>, force_create: bool) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default().to_string();
    upsert_doc_inner(req, index, id, force_create)
}

/// `POST /{index}/_doc` (auto-generates UUID `_id`)
pub fn create_doc_auto_id(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = Uuid::new_v4().to_string();
    upsert_doc_inner(req, index, id, false)
}

fn upsert_doc_inner(
    req: &ApiRequest<'_>,
    index: &str,
    id: String,
    force_create: bool,
) -> EngineResult<ApiResponse> {
    let params = WriteQueryParams::from_req(req);
    let refresh = params.should_refresh()?;
    let source = parse_required_json_value(req.body)?;
    let runtime = req.engine.get_or_init_runtime(index, &source)?;
    let concrete_name = runtime.name.clone();

    if force_create || params.op_type.as_deref() == Some("create") {
        let meta = runtime.create_doc(&id, &source, refresh)?;
        return Ok(req.json_status(
            StatusCode::CREATED,
            &IndexDocResponse {
                _index: concrete_name,
                _type: "_doc".to_string(),
                _id: id,
                _version: meta.version,
                result: "created".to_string(),
                _shards: ShardsInfo::single_ok(),
                _seq_no: meta.seq_no,
                _primary_term: meta.primary_term,
            },
        ));
    }

    let (existed, meta) =
        runtime.upsert_doc_checked(&id, &source, refresh, params.concurrency_check())?;

    let (status, result) = if existed {
        (StatusCode::OK, "updated")
    } else {
        (StatusCode::CREATED, "created")
    };

    Ok(req.json_status(
        status,
        &IndexDocResponse {
            _index: concrete_name,
            _type: "_doc".to_string(),
            _id: id,
            _version: meta.version,
            result: result.to_string(),
            _shards: ShardsInfo::single_ok(),
            _seq_no: meta.seq_no,
            _primary_term: meta.primary_term,
        },
    ))
}

/// `POST /{index}/_update/{id}`
pub fn update_doc_with_id(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default().to_string();
    let params = WriteQueryParams::from_req(req);
    let refresh = params.should_refresh()?;

    let payload = parse_required_json_value(req.body)?;
    let obj = payload.as_object().ok_or_else(|| {
        EngineError::QueryParsing("update body must be a JSON object".to_string())
    })?;
    let patch_doc = obj.get("doc").ok_or_else(|| {
        EngineError::QueryParsing("update body must contain a [doc] object".to_string())
    })?;
    let doc_as_upsert = obj
        .get("doc_as_upsert")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let runtime = req.engine.get_or_init_runtime(index, patch_doc)?;
    let concrete_name = runtime.name.clone();
    let (existed, meta, merged_source) = runtime.partial_update_doc(
        &id,
        patch_doc,
        doc_as_upsert,
        refresh,
        params.concurrency_check(),
    )?;

    let (status, result) = if existed {
        (StatusCode::OK, "updated")
    } else {
        (StatusCode::CREATED, "created")
    };

    let mut resp = json!({
        "_index": concrete_name,
        "_type": "_doc",
        "_id": id,
        "_version": meta.version,
        "result": result,
        "_shards": ShardsInfo::single_ok(),
        "_seq_no": meta.seq_no,
        "_primary_term": meta.primary_term
    });

    let wants_source = params
        ._source
        .as_deref()
        .map(|s| s != "false")
        .unwrap_or(false)
        || params._source_includes.is_some()
        || params._source_excludes.is_some()
        || obj.get("_source").is_some_and(|v| v != &Value::Bool(false))
        || obj.contains_key("_source_includes");

    if wants_source {
        if let Some(m) = resp.as_object_mut() {
            m.insert(
                "get".to_string(),
                json!({
                    "_seq_no": meta.seq_no,
                    "_primary_term": meta.primary_term,
                    "found": true,
                    "_source": merged_source
                }),
            );
        }
    }

    Ok(req.json_status(status, &resp))
}

/// `GET /{index}/_doc/{id}`
pub fn get_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default();
    let managed = req.engine.get_index(index)?;
    let concrete_name = &managed.name;

    // Fast path for compact responses (`?pretty=false`): splice raw stored `_source` JSON
    // directly into the response buffer without parsing or re-serializing `serde_json::Value`.
    if !req.pretty {
        let found = match managed.runtime_if_ready()? {
            Some(rt) => rt.get_doc_raw_with_meta(id)?,
            None => None,
        };
        let mut ibuf = itoa::Buffer::new();
        match found {
            Some((raw_opt, meta)) => {
                let extra = raw_opt.as_ref().map_or(0, |s| s.len() + 12);
                let mut out = Vec::with_capacity(140 + concrete_name.len() + id.len() + extra);
                out.extend_from_slice(b"{\"_index\":");
                crate::dsl::write_json_str(&mut out, concrete_name);
                out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                crate::dsl::write_json_str(&mut out, id);
                out.extend_from_slice(b",\"_version\":");
                out.extend_from_slice(ibuf.format(meta.version).as_bytes());
                out.extend_from_slice(b",\"_seq_no\":");
                out.extend_from_slice(ibuf.format(meta.seq_no).as_bytes());
                out.extend_from_slice(b",\"_primary_term\":");
                out.extend_from_slice(ibuf.format(meta.primary_term).as_bytes());
                out.extend_from_slice(b",\"found\":true");
                if let Some(raw) = raw_opt {
                    out.extend_from_slice(b",\"_source\":");
                    out.extend_from_slice(raw.trim().as_bytes());
                }
                out.push(b'}');
                return Ok(ApiResponse::raw_json(StatusCode::OK, out));
            }
            None => {
                let mut out = Vec::with_capacity(96 + concrete_name.len() + id.len());
                out.extend_from_slice(b"{\"_index\":");
                crate::dsl::write_json_str(&mut out, concrete_name);
                out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                crate::dsl::write_json_str(&mut out, id);
                out.extend_from_slice(b",\"found\":false}");
                return Ok(ApiResponse::raw_json(StatusCode::NOT_FOUND, out));
            }
        }
    }

    let found = match managed.runtime_if_ready()? {
        Some(rt) => rt.get_doc_with_meta(id)?,
        None => None,
    };

    match found {
        Some((src_opt, meta)) => Ok(req.json_status(
            StatusCode::OK,
            &GetDocResponse {
                _index: concrete_name.clone(),
                _type: "_doc".to_string(),
                _id: id.to_string(),
                _version: Some(meta.version),
                _seq_no: Some(meta.seq_no),
                _primary_term: Some(meta.primary_term),
                found: true,
                _source: src_opt,
            },
        )),
        None => Ok(req.json_status(
            StatusCode::NOT_FOUND,
            &GetDocResponse {
                _index: concrete_name.clone(),
                _type: "_doc".to_string(),
                _id: id.to_string(),
                _version: None,
                _seq_no: None,
                _primary_term: None,
                found: false,
                _source: None,
            },
        )),
    }
}

/// `HEAD /{index}/_doc/{id}`
pub fn head_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default();
    let Ok(managed) = req.engine.get_index(index) else {
        return Ok(ApiResponse::empty(StatusCode::NOT_FOUND));
    };
    let status = match managed.runtime_if_ready() {
        Ok(Some(rt)) if rt.doc_exists(id).unwrap_or(false) => StatusCode::OK,
        _ => StatusCode::NOT_FOUND,
    };
    Ok(ApiResponse::empty(status))
}

/// `GET /{index}/_doc/{id}/_source`
pub fn get_doc_source_only(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default();
    let managed = req.engine.get_index(index)?;
    let found = match managed.runtime_if_ready()? {
        Some(rt) => rt.get_doc_source(id)?,
        None => None,
    };
    match found {
        Some(src) => Ok(req.json_ok(&src)),
        None => Err(EngineError::DocumentMissing(format!("[{id}]: document missing"))),
    }
}

/// `DELETE /{index}/_doc/{id}`
pub fn delete_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default().to_string();
    let params = WriteQueryParams::from_req(req);
    let refresh = params.should_refresh()?;

    let managed = req.engine.get_index(index)?;
    let concrete_name = managed.name.clone();
    let (deleted, meta) = match managed.runtime_if_ready()? {
        Some(rt) => rt.delete_doc(&id, refresh)?,
        None => (
            false,
            crate::engine::DocMeta {
                version: 1,
                seq_no: 0,
                primary_term: 1,
            },
        ),
    };

    let (status, result) = if deleted {
        (StatusCode::OK, "deleted")
    } else {
        (StatusCode::NOT_FOUND, "not_found")
    };

    Ok(req.json_status(
        status,
        &DeleteDocResponse {
            _index: concrete_name,
            _type: "_doc".to_string(),
            _id: id,
            _version: meta.version,
            result: result.to_string(),
            _shards: ShardsInfo::single_ok(),
            _seq_no: meta.seq_no,
            _primary_term: meta.primary_term,
        },
    ))
}

/// `POST /{index}/_refresh` and `GET /{index}/_refresh`
pub fn refresh_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    req.engine.refresh_index(index)?;
    Ok(req.json_ok(&RefreshResponse {
        _shards: ShardsInfo::single_ok(),
    }))
}

fn parse_max_num_segments(req: &ApiRequest<'_>) -> EngineResult<usize> {
    match req.query_param("max_num_segments") {
        None => Ok(1),
        Some(raw) => {
            let n = raw.parse::<usize>().map_err(|_| {
                EngineError::IllegalArgument(format!(
                    "invalid max_num_segments [{raw}]; expected positive integer"
                ))
            })?;
            if n == 0 {
                return Err(EngineError::IllegalArgument(
                    "max_num_segments must be >= 1".to_string(),
                ));
            }
            Ok(n)
        }
    }
}

/// `POST /{index}/_forcemerge`
pub fn force_merge_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let max_segments = parse_max_num_segments(req)?;
    let merged = req.engine.force_merge_index(index, max_segments)?.max(1);
    Ok(req.json_ok(&RefreshResponse {
        _shards: ShardsInfo {
            total: merged,
            successful: merged,
            skipped: 0,
            failed: 0,
        },
    }))
}

/// `POST /_forcemerge`
pub fn force_merge_all(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let max_segments = parse_max_num_segments(req)?;
    let merged = req.engine.force_merge_all(max_segments)?;
    Ok(req.json_ok(&RefreshResponse {
        _shards: ShardsInfo {
            total: merged,
            successful: merged,
            skipped: 0,
            failed: 0,
        },
    }))
}

/// `POST /{index}/_bulk`
pub fn bulk_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let commit = req.query_param("refresh").as_deref() != Some("false");
    let resp = execute_bulk(req.engine, Some(index), req.body, commit)?;
    Ok(req.json_ok(&resp))
}

/// `POST /_bulk`
pub fn bulk_global(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let commit = req.query_param("refresh").as_deref() != Some("false");
    let resp = execute_bulk(req.engine, None, req.body, commit)?;
    Ok(req.json_ok(&resp))
}

/// `POST /{index}/_search` and `GET /{index}/_search`
pub fn search_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    execute_cached_search_response(req, index)
}

/// Unified search executor with:
/// 1. Segment-generation-aware query cache (sub-millisecond hits on unchanged readers)
/// 2. Zero-`Value` direct JSON serialization (`execute_search_compact_json`) for single-index
///    compact searches (`?pretty=false`), splicing raw stored `_source` verbatim.
pub fn execute_cached_search_response(
    req: &ApiRequest<'_>,
    pattern: &str,
) -> EngineResult<ApiResponse> {
    let total_as_int = req.query_param("rest_total_hits_as_int").as_deref() == Some("true");
    let flags: u8 = (u8::from(req.pretty)) | (u8::from(total_as_int) << 1);

    let matched_indices = req.engine.resolve_indices(pattern)?;
    let mut runtimes = Vec::with_capacity(matched_indices.len());
    for idx in &matched_indices {
        if let Some(rt) = idx.runtime_if_ready()? {
            runtimes.push(rt);
        }
    }

    let cache = &req.engine.query_cache;
    let any_dirty = runtimes.iter().any(|rt| rt.is_dirty());
    let can_cache = !runtimes.is_empty() && !any_dirty && cache.is_cacheable(req.body);
    let (generations, cache_hash) = if can_cache {
        let mut gens: Vec<(String, u64)> = Vec::with_capacity(runtimes.len());
        for rt in &runtimes {
            gens.push((rt.name.clone(), rt.reader_generation()));
        }
        let h = QueryCache::compute_key_hash(pattern, &gens, req.body, flags);
        if let Some(cached) = cache.get(h, pattern, &gens, req.body, flags) {
            return Ok(ApiResponse::raw_json(StatusCode::OK, (*cached).clone()));
        }
        (gens, Some(h))
    } else {
        (Vec::new(), None)
    };

    let body_val: Option<Value> = if req.body.is_empty() || simd::is_all_ascii_whitespace(req.body)
    {
        None
    } else {
        Some(simd::parse_json_value(req.body)?)
    };
    let parsed_req = parse_search_request(body_val.as_ref())?;

    if matched_indices.is_empty() {
        let empty = crate::models::SearchResponse {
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
        };
        return Ok(req.json_ok(&empty));
    }

    if runtimes.is_empty() {
        let resp = empty_search_response(&parsed_req)?;
        return Ok(req.json_ok(&resp));
    }

    // Fast path: single-index compact JSON directly into Vec<u8> (zero intermediate Value trees!)
    let bytes: Vec<u8> = if runtimes.len() == 1 && !req.pretty {
        execute_search_compact_json(&runtimes[0], &parsed_req, total_as_int)?
    } else {
        let resp = execute_multi_search(&runtimes, &parsed_req)?;
        if total_as_int {
            let mut json_val =
                serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
            convert_total_hits_to_int(&mut json_val);
            let mut out = if req.pretty {
                serde_json::to_vec_pretty(&json_val)
            } else {
                serde_json::to_vec(&json_val)
            }
            .map_err(|e| EngineError::Internal(e.to_string()))?;
            if req.pretty {
                out.push(b'\n');
            }
            out
        } else {
            let mut out = if req.pretty {
                serde_json::to_vec_pretty(&resp)
            } else {
                serde_json::to_vec(&resp)
            }
            .map_err(|e| EngineError::Internal(e.to_string()))?;
            if req.pretty {
                out.push(b'\n');
            }
            out
        }
    };

    if let Some(h) = cache_hash {
        cache.insert(
            h,
            pattern.to_string(),
            generations,
            req.body.to_vec(),
            flags,
            Arc::new(bytes.clone()),
        );
    }

    Ok(ApiResponse::raw_json(StatusCode::OK, bytes))
}
