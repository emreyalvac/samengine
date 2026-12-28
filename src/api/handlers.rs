use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use serde::Deserialize;
use serde_json::Value;
use uuid::Uuid;

use crate::api::bulk::execute_bulk;
use crate::api::kibana::execute_pattern_search;
use crate::engine::{ConcurrencyCheck, Engine};
use crate::error::{EngineError, EngineResult};
use crate::models::{
    AcknowledgedResponse, BulkResponse, CreateIndexRequest, CreateIndexResponse, DeleteDocResponse,
    GetDocResponse, IndexDocResponse, NodeInfoResponse, RefreshResponse, ShardsInfo, VersionInfo,
};

#[derive(Debug, Deserialize, Default)]
pub struct WriteQueryParams {
    #[serde(default)]
    pub refresh: Option<String>,
    #[serde(default)]
    pub op_type: Option<String>,
    #[serde(default)]
    pub if_seq_no: Option<u64>,
    #[serde(default)]
    pub if_primary_term: Option<u64>,
    #[serde(default)]
    pub _source: Option<String>,
    #[serde(default)]
    pub _source_includes: Option<String>,
    #[serde(default)]
    pub _source_excludes: Option<String>,
}

impl WriteQueryParams {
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

fn parse_optional_json<T: serde::de::DeserializeOwned + Default>(bytes: &Bytes) -> EngineResult<T> {
    if bytes.is_empty() || bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(T::default());
    }
    serde_json::from_slice(bytes)
        .map_err(|e| EngineError::QueryParsing(format!("invalid JSON body: {e}")))
}

fn parse_required_json_value(bytes: &Bytes) -> EngineResult<Value> {
    if bytes.is_empty() || bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Err(EngineError::QueryParsing(
            "request body must contain a JSON object".to_string(),
        ));
    }
    serde_json::from_slice(bytes)
        .map_err(|e| EngineError::QueryParsing(format!("invalid JSON body: {e}")))
}

/// `GET /` — Reports Elasticsearch 7.10.2 OSS wire-compatible version info for Kibana OSS 7.10.2.
pub async fn root_info(State(engine): State<Arc<Engine>>) -> Json<NodeInfoResponse> {
    Json(NodeInfoResponse {
        name: engine.config.node_name.clone(),
        cluster_name: engine.config.cluster_name.clone(),
        cluster_uuid: engine.cluster_uuid.clone(),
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
            storage_mode: engine.storage_mode().to_string(),
            engine: "sam_engine (tantivy)".to_string(),
        },
        tagline: "You Know, for Search".to_string(),
    })
}

/// `PUT /{index}`
pub async fn create_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    body: Bytes,
) -> EngineResult<Json<CreateIndexResponse>> {
    let req: CreateIndexRequest = parse_optional_json(&body)?;
    engine.create_index(&index, req)?;
    Ok(Json(CreateIndexResponse {
        acknowledged: true,
        shards_acknowledged: true,
        index,
    }))
}

/// `DELETE /{index}`
pub async fn delete_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> EngineResult<Json<AcknowledgedResponse>> {
    engine.delete_index(&index)?;
    Ok(Json(AcknowledgedResponse { acknowledged: true }))
}

/// `PUT /{index}/_doc/{id}` and `POST /{index}/_doc/{id}`
pub async fn upsert_doc_with_id(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
    Query(params): Query<WriteQueryParams>,
    body: Bytes,
) -> EngineResult<(StatusCode, Json<IndexDocResponse>)> {
    let refresh = params.should_refresh()?;
    let source = parse_required_json_value(&body)?;
    let runtime = engine.get_or_init_runtime(&index, &source)?;
    let concrete_name = runtime.name.clone();

    if params.op_type.as_deref() == Some("create") {
        let meta = runtime.create_doc(&id, &source, refresh)?;
        return Ok((
            StatusCode::CREATED,
            Json(IndexDocResponse {
                _index: concrete_name,
                _type: "_doc".to_string(),
                _id: id,
                _version: meta.version,
                result: "created".to_string(),
                _shards: ShardsInfo::single_ok(),
                _seq_no: meta.seq_no,
                _primary_term: meta.primary_term,
            }),
        ));
    }

    let (existed, meta) =
        runtime.upsert_doc_checked(&id, &source, refresh, params.concurrency_check())?;

    let (status, result) = if existed {
        (StatusCode::OK, "updated")
    } else {
        (StatusCode::CREATED, "created")
    };

    Ok((
        status,
        Json(IndexDocResponse {
            _index: concrete_name,
            _type: "_doc".to_string(),
            _id: id,
            _version: meta.version,
            result: result.to_string(),
            _shards: ShardsInfo::single_ok(),
            _seq_no: meta.seq_no,
            _primary_term: meta.primary_term,
        }),
    ))
}

/// `PUT /{index}/_create/{id}` and `POST /{index}/_create/{id}`
pub async fn create_doc_with_id(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
    Query(mut params): Query<WriteQueryParams>,
    body: Bytes,
) -> EngineResult<(StatusCode, Json<IndexDocResponse>)> {
    params.op_type = Some("create".to_string());
    upsert_doc_with_id(State(engine), Path((index, id)), Query(params), body).await
}

/// `POST /{index}/_update/{id}`
pub async fn update_doc_with_id(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
    Query(params): Query<WriteQueryParams>,
    body: Bytes,
) -> EngineResult<(StatusCode, Json<Value>)> {
    let refresh = params.should_refresh()?;
    let payload = parse_required_json_value(&body)?;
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

    let runtime = engine.get_or_init_runtime(&index, patch_doc)?;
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

    let mut resp = serde_json::json!({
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
                serde_json::json!({
                    "_seq_no": meta.seq_no,
                    "_primary_term": meta.primary_term,
                    "found": true,
                    "_source": merged_source
                }),
            );
        }
    }

    Ok((status, Json(resp)))
}

/// `POST /{index}/_doc` (auto-generates UUID `_id`)
pub async fn create_doc_auto_id(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    Query(params): Query<WriteQueryParams>,
    body: Bytes,
) -> EngineResult<(StatusCode, Json<IndexDocResponse>)> {
    let id = Uuid::new_v4().to_string();
    upsert_doc_with_id(State(engine), Path((index, id)), Query(params), body).await
}

/// `GET /{index}/_doc/{id}`
pub async fn get_doc(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
) -> EngineResult<(StatusCode, Json<GetDocResponse>)> {
    let managed = engine.get_index(&index)?;
    let concrete_name = managed.name.clone();
    let found = match managed.runtime_if_ready()? {
        Some(rt) => rt.get_doc_with_meta(&id)?,
        None => None,
    };

    match found {
        Some((src, meta)) => Ok((
            StatusCode::OK,
            Json(GetDocResponse {
                _index: concrete_name,
                _type: "_doc".to_string(),
                _id: id,
                _version: Some(meta.version),
                _seq_no: Some(meta.seq_no),
                _primary_term: Some(meta.primary_term),
                found: true,
                _source: Some(src),
            }),
        )),
        None => Ok((
            StatusCode::NOT_FOUND,
            Json(GetDocResponse {
                _index: concrete_name,
                _type: "_doc".to_string(),
                _id: id,
                _version: None,
                _seq_no: None,
                _primary_term: None,
                found: false,
                _source: None,
            }),
        )),
    }
}

/// `HEAD /{index}/_doc/{id}`
pub async fn head_doc(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
) -> StatusCode {
    let Ok(managed) = engine.get_index(&index) else {
        return StatusCode::NOT_FOUND;
    };
    match managed.runtime_if_ready() {
        Ok(Some(rt)) if rt.doc_exists(&id).unwrap_or(false) => StatusCode::OK,
        _ => StatusCode::NOT_FOUND,
    }
}

/// `GET /{index}/_doc/{id}/_source`
pub async fn get_doc_source_only(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
) -> EngineResult<(StatusCode, Json<Value>)> {
    let managed = engine.get_index(&index)?;
    let found = match managed.runtime_if_ready()? {
        Some(rt) => rt.get_doc_source(&id)?,
        None => None,
    };
    match found {
        Some(src) => Ok((StatusCode::OK, Json(src))),
        None => Err(EngineError::DocumentMissing(format!("[{id}]: document missing"))),
    }
}

/// `DELETE /{index}/_doc/{id}`
pub async fn delete_doc(
    State(engine): State<Arc<Engine>>,
    Path((index, id)): Path<(String, String)>,
    Query(params): Query<WriteQueryParams>,
) -> EngineResult<(StatusCode, Json<DeleteDocResponse>)> {
    let refresh = params.should_refresh()?;
    let managed = engine.get_index(&index)?;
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

    Ok((
        status,
        Json(DeleteDocResponse {
            _index: concrete_name,
            _type: "_doc".to_string(),
            _id: id,
            _version: meta.version,
            result: result.to_string(),
            _shards: ShardsInfo::single_ok(),
            _seq_no: meta.seq_no,
            _primary_term: meta.primary_term,
        }),
    ))
}

/// `POST /{index}/_refresh` (and `GET /{index}/_refresh`)
pub async fn refresh_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
) -> EngineResult<Json<RefreshResponse>> {
    engine.refresh_index(&index)?;
    Ok(Json(RefreshResponse {
        _shards: ShardsInfo::single_ok(),
    }))
}

/// `POST /{index}/_bulk`
pub async fn bulk_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    body: Bytes,
) -> EngineResult<Json<BulkResponse>> {
    let body_str = std::str::from_utf8(&body)
        .map_err(|e| EngineError::QueryParsing(format!("bulk body must be valid UTF-8: {e}")))?;
    let resp = execute_bulk(&engine, Some(&index), body_str)?;
    Ok(Json(resp))
}

/// `POST /_bulk`
pub async fn bulk_global(
    State(engine): State<Arc<Engine>>,
    body: Bytes,
) -> EngineResult<Json<BulkResponse>> {
    let body_str = std::str::from_utf8(&body)
        .map_err(|e| EngineError::QueryParsing(format!("bulk body must be valid UTF-8: {e}")))?;
    let resp = execute_bulk(&engine, None, body_str)?;
    Ok(Json(resp))
}

/// `POST /{index}/_search` and `GET /{index}/_search`
pub async fn search_index(
    State(engine): State<Arc<Engine>>,
    Path(index): Path<String>,
    Query(params): Query<std::collections::HashMap<String, String>>,
    body: Bytes,
) -> EngineResult<Json<Value>> {
    let body_val: Option<Value> = if body.is_empty() || body.iter().all(|b| b.is_ascii_whitespace())
    {
        None
    } else {
        let v: Value = serde_json::from_slice(&body)
            .map_err(|e| EngineError::QueryParsing(format!("invalid search JSON body: {e}")))?;
        Some(v)
    };

    let resp = execute_pattern_search(&engine, &index, body_val.as_ref())?;
    let mut json_val =
        serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
    if params.get("rest_total_hits_as_int").map(|s| s.as_str()) == Some("true") {
        crate::api::kibana::convert_total_hits_to_int(&mut json_val);
    }
    Ok(Json(json_val))
}
