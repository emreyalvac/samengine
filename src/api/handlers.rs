use std::sync::Arc;

use http::StatusCode;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::api::bulk::execute_bulk;
use crate::api::http::{ApiRequest, ApiResponse};
use crate::api::kibana::convert_total_hits_to_int;
use crate::cluster::topology::DurabilityLevel;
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
    routing: Option<String>,
    #[serde(default)]
    durability: Option<String>,
    #[serde(default)]
    replication: Option<String>,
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

    fn durability_override(&self) -> EngineResult<Option<DurabilityLevel>> {
        match self.durability.as_deref().or(self.replication.as_deref()) {
            Some(raw) => Ok(Some(DurabilityLevel::parse_str(raw)?)),
            None => Ok(None),
        }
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
    if let Some(cluster) = req.cluster {
        cluster.create_index(&index, create_req)?;
    } else {
        req.engine.create_index(&index, create_req)?;
    }
    Ok(req.json_ok(&CreateIndexResponse {
        acknowledged: true,
        shards_acknowledged: true,
        index,
    }))
}

/// `DELETE /{index}`
pub fn delete_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    if let Some(cluster) = req.cluster {
        cluster.delete_index(index)?;
    } else {
        req.engine.delete_index(index)?;
    }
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

    if let Some(cluster) = req.cluster {
        let durability = params.durability_override()?;
        let raw_source =
            serde_json::to_string(&source).map_err(|e| EngineError::Internal(e.to_string()))?;
        let is_create = force_create || params.op_type.as_deref() == Some("create");
        let (status_u16, resp) = cluster.upsert_or_create_doc(
            index,
            &id,
            params.routing.as_deref(),
            &source,
            &raw_source,
            is_create,
            refresh,
            params.concurrency_check(),
            durability,
        )?;
        let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::OK);
        return Ok(req.json_status(status, &resp));
    }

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

    // Avoid freezing a pending index's schema when `doc_as_upsert` is false and the index has no docs.
    if !doc_as_upsert {
        let managed = req.engine.get_write_index(index)?;
        if managed.runtime_if_ready()?.is_none() {
            return Err(EngineError::DocumentMissing(format!(
                "[{id}]: document missing"
            )));
        }
    }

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

    let body_source = obj.get("_source");
    let body_source_false = body_source == Some(&Value::Bool(false));
    let query_source_false = params._source.as_deref() == Some("false");
    let wants_source = !body_source_false
        && !query_source_false
        && (params._source.is_some()
            || params._source_includes.is_some()
            || params._source_excludes.is_some()
            || body_source.is_some()
            || obj.contains_key("_source_includes")
            || obj.contains_key("_source_excludes"));

    if wants_source {
        let filtered_source = if runtime.is_system_index() {
            merged_source
        } else {
            let filter = build_update_source_filter(&params, obj)?;
            filter.apply(merged_source).unwrap_or_else(|| json!({}))
        };
        if let Some(m) = resp.as_object_mut() {
            m.insert(
                "get".to_string(),
                json!({
                    "_seq_no": meta.seq_no,
                    "_primary_term": meta.primary_term,
                    "found": true,
                    "_source": filtered_source
                }),
            );
        }
    }

    Ok(req.json_status(status, &resp))
}

fn push_string_or_array(target: &mut Vec<String>, val: &Value) {
    match val {
        Value::String(s) => {
            target.extend(
                s.split(',')
                    .map(|p| p.trim())
                    .filter(|p| !p.is_empty())
                    .map(|p| p.to_string()),
            );
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        target.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
}

fn build_update_source_filter(
    params: &WriteQueryParams,
    body_obj: &serde_json::Map<String, Value>,
) -> EngineResult<crate::dsl::SourceFilter> {
    let base = build_source_filter_from_params(
        params._source.as_deref(),
        params._source_includes.as_deref(),
        params._source_excludes.as_deref(),
    );
    let mut includes = Vec::new();
    let mut excludes = Vec::new();
    match base {
        crate::dsl::SourceFilter::None => return Ok(crate::dsl::SourceFilter::None),
        crate::dsl::SourceFilter::All => {}
        crate::dsl::SourceFilter::Filtered {
            includes: inc,
            excludes: exc,
        } => {
            includes.extend(inc);
            excludes.extend(exc);
        }
    }
    if let Some(bs) = body_obj.get("_source") {
        match crate::dsl::SourceFilter::parse(Some(bs))? {
            crate::dsl::SourceFilter::None => return Ok(crate::dsl::SourceFilter::None),
            crate::dsl::SourceFilter::All => {}
            crate::dsl::SourceFilter::Filtered {
                includes: inc,
                excludes: exc,
            } => {
                includes.extend(inc);
                excludes.extend(exc);
            }
        }
    }
    if let Some(bi) = body_obj.get("_source_includes") {
        push_string_or_array(&mut includes, bi);
    }
    if let Some(be) = body_obj.get("_source_excludes") {
        push_string_or_array(&mut excludes, be);
    }
    if includes.is_empty() && excludes.is_empty() {
        Ok(crate::dsl::SourceFilter::All)
    } else {
        Ok(crate::dsl::SourceFilter::Filtered { includes, excludes })
    }
}

fn build_source_filter_from_params(
    source_param: Option<&str>,
    includes_param: Option<&str>,
    excludes_param: Option<&str>,
) -> crate::dsl::SourceFilter {
    if source_param == Some("false") {
        return crate::dsl::SourceFilter::None;
    }
    let mut includes: Vec<String> = Vec::new();
    let mut excludes: Vec<String> = Vec::new();
    if let Some(sp) = source_param {
        if sp != "true" && !sp.is_empty() {
            includes.extend(
                sp.split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
            );
        }
    }
    if let Some(inc) = includes_param {
        includes.extend(
            inc.split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string()),
        );
    }
    if let Some(exc) = excludes_param {
        excludes.extend(
            exc.split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string()),
        );
    }
    if includes.is_empty() && excludes.is_empty() {
        crate::dsl::SourceFilter::All
    } else {
        crate::dsl::SourceFilter::Filtered { includes, excludes }
    }
}

/// `GET /{index}/_doc/{id}`
pub fn get_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default();
    let params = WriteQueryParams::from_req(req);
    let source_filter = build_source_filter_from_params(
        params._source.as_deref(),
        params._source_includes.as_deref(),
        params._source_excludes.as_deref(),
    );

    if let Some(cluster) = req.cluster {
        let has_source_filter = !matches!(source_filter, crate::dsl::SourceFilter::All);
        let (concrete_name, hit) =
            cluster.get_doc_raw_with_meta(index, id, params.routing.as_deref())?;
        // Zero-Value raw `_source` splice fast path for compact responses (`?pretty=false`)
        if !req.pretty && !has_source_filter {
            let mut ibuf = itoa::Buffer::new();
            return match hit {
                Some((raw_opt, meta)) => {
                    let extra = raw_opt.as_ref().map_or(0, |s| s.len() + 12);
                    let mut out = Vec::with_capacity(140 + concrete_name.len() + id.len() + extra);
                    out.extend_from_slice(b"{\"_index\":");
                    crate::dsl::write_json_str(&mut out, &concrete_name);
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
                    Ok(ApiResponse::raw_json(StatusCode::OK, out))
                }
                None => {
                    let mut out = Vec::with_capacity(96 + concrete_name.len() + id.len());
                    out.extend_from_slice(b"{\"_index\":");
                    crate::dsl::write_json_str(&mut out, &concrete_name);
                    out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                    crate::dsl::write_json_str(&mut out, id);
                    out.extend_from_slice(b",\"found\":false}");
                    Ok(ApiResponse::raw_json(StatusCode::NOT_FOUND, out))
                }
            };
        }
        return match hit {
            Some((raw_opt, meta)) => {
                let parsed_opt = match raw_opt {
                    Some(raw) => {
                        let v: Value = simd::parse_json_str(&raw)?;
                        source_filter.apply(v)
                    }
                    None => None,
                };
                Ok(req.json_status(
                    StatusCode::OK,
                    &GetDocResponse {
                        _index: concrete_name,
                        _type: "_doc".to_string(),
                        _id: id.to_string(),
                        _version: Some(meta.version),
                        _seq_no: Some(meta.seq_no),
                        _primary_term: Some(meta.primary_term),
                        found: true,
                        _source: parsed_opt,
                    },
                ))
            }
            None => Ok(req.json_status(
                StatusCode::NOT_FOUND,
                &GetDocResponse {
                    _index: concrete_name,
                    _type: "_doc".to_string(),
                    _id: id.to_string(),
                    _version: None,
                    _seq_no: None,
                    _primary_term: None,
                    found: false,
                    _source: None,
                },
            )),
        };
    }

    let candidates = req.engine.get_indices_for_lookup(index)?;
    let has_source_filter = !matches!(source_filter, crate::dsl::SourceFilter::All);

    // Fast path for compact responses (`?pretty=false`) without `_source` projection:
    // splice raw stored `_source` JSON directly without parsing into `serde_json::Value`.
    if !req.pretty && !has_source_filter {
        let mut hit: Option<(String, Option<String>, crate::engine::DocMeta)> = None;
        for managed in &candidates {
            if let Some(rt) = managed.runtime_if_ready()? {
                if let Some((raw_opt, meta)) = rt.get_doc_raw_with_meta(id)? {
                    hit = Some((managed.name.clone(), raw_opt, meta));
                    break;
                }
            }
        }
        let mut ibuf = itoa::Buffer::new();
        match hit {
            Some((concrete_name, raw_opt, meta)) => {
                let extra = raw_opt.as_ref().map_or(0, |s| s.len() + 12);
                let mut out = Vec::with_capacity(140 + concrete_name.len() + id.len() + extra);
                out.extend_from_slice(b"{\"_index\":");
                crate::dsl::write_json_str(&mut out, &concrete_name);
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
                let concrete_name = &candidates[0].name;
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

    let mut hit: Option<(String, Option<Value>, crate::engine::DocMeta)> = None;
    for managed in &candidates {
        if let Some(rt) = managed.runtime_if_ready()? {
            if let Some((src_opt, meta)) = rt.get_doc_with_meta(id)? {
                let filtered = src_opt.and_then(|s| source_filter.apply(s));
                hit = Some((managed.name.clone(), filtered, meta));
                break;
            }
        }
    }

    match hit {
        Some((concrete_name, src_opt, meta)) => Ok(req.json_status(
            StatusCode::OK,
            &GetDocResponse {
                _index: concrete_name,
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
                _index: candidates[0].name.clone(),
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
    if let Some(cluster) = req.cluster {
        let params = WriteQueryParams::from_req(req);
        let exists = cluster
            .get_doc_raw_with_meta(index, id, params.routing.as_deref())
            .ok()
            .is_some_and(|(_, hit)| hit.is_some());
        return Ok(ApiResponse::empty(if exists {
            StatusCode::OK
        } else {
            StatusCode::NOT_FOUND
        }));
    }
    let Ok(candidates) = req.engine.get_indices_for_lookup(index) else {
        return Ok(ApiResponse::empty(StatusCode::NOT_FOUND));
    };
    let exists = candidates.iter().any(|managed| {
        managed
            .runtime_if_ready()
            .ok()
            .flatten()
            .is_some_and(|rt| rt.doc_exists(id).unwrap_or(false))
    });
    Ok(ApiResponse::empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

/// `GET /{index}/_doc/{id}/_source`
pub fn get_doc_source_only(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default();
    let candidates = req.engine.get_indices_for_lookup(index)?;
    let params = WriteQueryParams::from_req(req);
    let source_filter = build_source_filter_from_params(
        params._source.as_deref(),
        params._source_includes.as_deref(),
        params._source_excludes.as_deref(),
    );
    for managed in &candidates {
        if let Some(rt) = managed.runtime_if_ready()? {
            if let Some(src) = rt.get_doc_source(id)? {
                let filtered = source_filter.apply(src).unwrap_or_else(|| json!({}));
                return Ok(req.json_ok(&filtered));
            }
        }
    }
    Err(EngineError::DocumentMissing(format!("[{id}]: document missing")))
}

/// `DELETE /{index}/_doc/{id}`
pub fn delete_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let id = req.param("id").unwrap_or_default().to_string();
    let params = WriteQueryParams::from_req(req);
    let refresh = params.should_refresh()?;

    if let Some(cluster) = req.cluster {
        let durability = params.durability_override()?;
        let (status_u16, resp) =
            cluster.delete_doc(index, &id, params.routing.as_deref(), refresh, durability)?;
        let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::OK);
        return Ok(req.json_status(status, &resp));
    }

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
    if let Some(cluster) = req.cluster {
        let shards = cluster.refresh_indices(index)?;
        return Ok(req.json_ok(&RefreshResponse { _shards: shards }));
    }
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
    if let Some(cluster) = req.cluster {
        let shards = cluster.force_merge_indices(index, max_segments)?;
        return Ok(req.json_ok(&RefreshResponse { _shards: shards }));
    }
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

fn parse_bulk_refresh(req: &ApiRequest<'_>) -> EngineResult<bool> {
    match req.query_param("refresh").as_deref() {
        None | Some("true") | Some("wait_for") | Some("") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(EngineError::IllegalArgument(format!(
            "invalid refresh parameter [{other}]; expected true, false, or wait_for"
        ))),
    }
}

/// `POST /{index}/_bulk`
pub fn bulk_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    let commit = parse_bulk_refresh(req)?;
    if let Some(cluster) = req.cluster {
        let durability = match req
            .query_param("durability")
            .or_else(|| req.query_param("replication"))
        {
            Some(raw) => Some(DurabilityLevel::parse_str(&raw)?),
            None => None,
        };
        let resp = cluster.execute_bulk(Some(index), req.body, commit, durability)?;
        return Ok(req.json_ok(&resp));
    }
    let resp = execute_bulk(req.engine, Some(index), req.body, commit)?;
    Ok(req.json_ok(&resp))
}

/// `POST /_bulk`
pub fn bulk_global(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let commit = parse_bulk_refresh(req)?;
    if let Some(cluster) = req.cluster {
        let durability = match req
            .query_param("durability")
            .or_else(|| req.query_param("replication"))
        {
            Some(raw) => Some(DurabilityLevel::parse_str(&raw)?),
            None => None,
        };
        let resp = cluster.execute_bulk(None, req.body, commit, durability)?;
        return Ok(req.json_ok(&resp));
    }
    let resp = execute_bulk(req.engine, None, req.body, commit)?;
    Ok(req.json_ok(&resp))
}

/// `POST /{index}/_search` and `GET /{index}/_search`
pub fn search_index(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let index = req.param("index").unwrap_or_default();
    execute_cached_search_response(req, index)
}

fn serialize_search_response(
    resp: &crate::models::SearchResponse,
    pretty: bool,
    total_as_int: bool,
) -> EngineResult<Vec<u8>> {
    let mut out = if total_as_int {
        let mut json_val =
            serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
        convert_total_hits_to_int(&mut json_val);
        if pretty {
            serde_json::to_vec_pretty(&json_val)
        } else {
            serde_json::to_vec(&json_val)
        }
    } else if pretty {
        serde_json::to_vec_pretty(resp)
    } else {
        serde_json::to_vec(resp)
    }
    .map_err(|e| EngineError::Internal(e.to_string()))?;
    if pretty {
        out.push(b'\n');
    }
    Ok(out)
}

/// Builds a synthetic search JSON body from Elasticsearch URI search query params
/// (`?q=...&from=...&size=...&sort=...&_source=...`) when the HTTP body is empty.
fn uri_search_body_if_present(req: &ApiRequest<'_>) -> EngineResult<Option<Value>> {
    let q_param = req.query_param("q");
    let from_param = req.query_param("from");
    let size_param = req.query_param("size");
    let sort_param = req.query_param("sort");
    let source_param = req.query_param("_source");
    let source_inc = req.query_param("_source_includes");
    let source_exc = req.query_param("_source_excludes");
    let df_param = req.query_param("df");

    if q_param.is_none()
        && from_param.is_none()
        && size_param.is_none()
        && sort_param.is_none()
        && source_param.is_none()
        && source_inc.is_none()
        && source_exc.is_none()
    {
        return Ok(None);
    }

    let mut obj = serde_json::Map::new();
    if let Some(q) = q_param {
        let mut qs = serde_json::Map::new();
        qs.insert("query".to_string(), Value::String(q));
        if let Some(df) = df_param {
            qs.insert("default_field".to_string(), Value::String(df));
        }
        obj.insert("query".to_string(), json!({ "query_string": Value::Object(qs) }));
    }
    if let Some(f) = from_param {
        let n = f.parse::<u64>().map_err(|_| {
            EngineError::QueryParsing(format!("invalid [from] query parameter [{f}]"))
        })?;
        obj.insert("from".to_string(), json!(n));
    }
    if let Some(s) = size_param {
        let n = s.parse::<u64>().map_err(|_| {
            EngineError::QueryParsing(format!("invalid [size] query parameter [{s}]"))
        })?;
        obj.insert("size".to_string(), json!(n));
    }
    if let Some(sort_s) = sort_param {
        let clauses: Vec<Value> = sort_s
            .split(',')
            .map(|part| part.trim())
            .filter(|part| !part.is_empty())
            .map(|part| {
                if let Some((field, dir)) = part.split_once(':') {
                    json!({ field: dir })
                } else {
                    Value::String(part.to_string())
                }
            })
            .collect();
        if !clauses.is_empty() {
            obj.insert("sort".to_string(), Value::Array(clauses));
        }
    }
    if source_param.as_deref() == Some("false") {
        obj.insert("_source".to_string(), Value::Bool(false));
    } else if source_inc.is_some() || source_exc.is_some() {
        let mut inc_list: Vec<Value> = Vec::new();
        if let Some(sp) = source_param {
            if sp != "true" && !sp.is_empty() {
                inc_list.extend(
                    sp.split(',')
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .map(|s| Value::String(s.to_string())),
                );
            }
        }
        if let Some(inc) = source_inc {
            inc_list.extend(
                inc.split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| Value::String(s.to_string())),
            );
        }
        let mut sf = serde_json::Map::new();
        if !inc_list.is_empty() {
            sf.insert("includes".to_string(), Value::Array(inc_list));
        }
        if let Some(exc) = source_exc {
            let list: Vec<Value> = exc
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| Value::String(s.to_string()))
                .collect();
            sf.insert("excludes".to_string(), Value::Array(list));
        }
        obj.insert("_source".to_string(), Value::Object(sf));
    } else if let Some(sp) = source_param {
        if sp != "true" {
            let list: Vec<Value> = sp
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| Value::String(s.to_string()))
                .collect();
            obj.insert("_source".to_string(), Value::Array(list));
        }
    }

    Ok(Some(Value::Object(obj)))
}

/// Unified search executor with:
/// 1. Segment-generation + UUID-aware query cache (with post-search TOCTOU verification)
/// 2. Zero-`Value` direct JSON serialization (`execute_search_compact_json`) for single-index
///    compact searches (`?pretty=false`), splicing raw stored `_source` verbatim.
pub fn execute_cached_search_response(
    req: &ApiRequest<'_>,
    pattern: &str,
) -> EngineResult<ApiResponse> {
    let total_as_int = req.query_param("rest_total_hits_as_int").as_deref() == Some("true");
    let flags: u8 = (u8::from(req.pretty)) | (u8::from(total_as_int) << 1);

    let body_is_empty = req.body.is_empty() || simd::is_all_ascii_whitespace(req.body);
    let uri_body_val = if body_is_empty {
        uri_search_body_if_present(req)?
    } else {
        None
    };

    if let Some(cluster) = req.cluster {
        let body_val: Option<Value> = if body_is_empty {
            uri_body_val
        } else {
            Some(simd::parse_json_value(req.body)?)
        };
        let parsed_req = parse_search_request(body_val.as_ref())?;
        let resp = cluster.search(pattern, body_val.as_ref(), &parsed_req)?;
        let bytes = serialize_search_response(&resp, req.pretty, total_as_int)?;
        return Ok(ApiResponse::raw_json(StatusCode::OK, bytes));
    }
    let uri_key_bytes: Option<Vec<u8>> = uri_body_val
        .as_ref()
        .and_then(|v| serde_json::to_vec(v).ok());
    let cache_body_bytes: &[u8] = match &uri_key_bytes {
        Some(v) => v.as_slice(),
        None => req.body,
    };

    let matched_indices = req.engine.resolve_indices(pattern)?;
    let mut runtimes = Vec::with_capacity(matched_indices.len());
    for idx in &matched_indices {
        if let Some(rt) = idx.runtime_if_ready()? {
            runtimes.push(rt);
        }
    }

    let cache = &req.engine.query_cache;
    let any_dirty = runtimes.iter().any(|rt| rt.is_dirty());
    let can_cache = !runtimes.is_empty() && !any_dirty && cache.is_cacheable(cache_body_bytes);
    let (generations, cache_hash) = if can_cache {
        let mut gens: Vec<(String, u64)> = Vec::with_capacity(runtimes.len());
        for rt in &runtimes {
            gens.push((rt.uuid.clone(), rt.reader_generation()));
        }
        let h = QueryCache::compute_key_hash(pattern, &gens, cache_body_bytes, flags);
        if let Some(cached) = cache.get(h, pattern, &gens, cache_body_bytes, flags) {
            return Ok(ApiResponse::raw_json(StatusCode::OK, (*cached).clone()));
        }
        (gens, Some(h))
    } else {
        (Vec::new(), None)
    };

    let body_val: Option<Value> = if body_is_empty {
        uri_body_val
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
        let bytes = serialize_search_response(&empty, req.pretty, total_as_int)?;
        return Ok(ApiResponse::raw_json(StatusCode::OK, bytes));
    }

    if runtimes.is_empty() {
        let resp = empty_search_response(&parsed_req)?;
        let bytes = serialize_search_response(&resp, req.pretty, total_as_int)?;
        return Ok(ApiResponse::raw_json(StatusCode::OK, bytes));
    }

    // Fast path: single-index compact JSON directly into Vec<u8> (zero intermediate Value trees!)
    let bytes: Vec<u8> = if runtimes.len() == 1 && !req.pretty {
        execute_search_compact_json(&runtimes[0], &parsed_req, total_as_int)?
    } else {
        let resp = execute_multi_search(&runtimes, &parsed_req)?;
        serialize_search_response(&resp, req.pretty, total_as_int)?
    };

    // Post-search TOCTOU guard: only cache if every runtime remained clean at the exact
    // same reader_generation we sampled before running the query.
    if let Some(h) = cache_hash {
        let still_valid = runtimes
            .iter()
            .zip(&generations)
            .all(|(rt, (_, expected_gen))| !rt.is_dirty() && rt.reader_generation() == *expected_gen);
        if still_valid {
            cache.insert(
                h,
                pattern.to_string(),
                generations,
                cache_body_bytes.to_vec(),
                flags,
                Arc::new(bytes.clone()),
            );
        }
    }

    Ok(ApiResponse::raw_json(StatusCode::OK, bytes))
}
