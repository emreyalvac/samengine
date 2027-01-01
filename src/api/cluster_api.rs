//! Internal inter-pod RPC handlers (`/_internal/*`) and cluster topology/rebalance endpoints.

use http::StatusCode;
use serde_json::{json, Value};

use crate::api::http::{ApiRequest, ApiResponse};
use crate::cluster::topology::{ClusterIndexMeta, DurabilityLevel};
use crate::cluster::ClusterCoordinator;
use crate::dsl::parse_search_request;
use crate::engine::ConcurrencyCheck;
use crate::error::{EngineError, EngineResult};
use crate::models::{RefreshResponse, ShardsInfo};
use crate::simd;

fn require_cluster<'a>(req: &'a ApiRequest<'a>) -> EngineResult<&'a ClusterCoordinator> {
    req.cluster.ok_or_else(|| {
        EngineError::IllegalArgument("cluster mode is not enabled on this node".to_string())
    })
}

fn parse_shard_param(req: &ApiRequest<'_>) -> EngineResult<u32> {
    let raw = req.param("shard").unwrap_or_default();
    raw.parse::<u32>()
        .map_err(|_| EngineError::IllegalArgument(format!("invalid shard id [{raw}]")))
}

/// `GET /_internal/ping` — heartbeat + index metadata gossip + hosted shard list.
pub fn internal_ping(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    if let (Some(from_id), Some(from_addr)) =
        (req.query_param("from_id"), req.query_param("from_addr"))
    {
        cluster.note_peer_alive(from_id, from_addr);
    }
    let payload = cluster.build_ping_payload();
    Ok(ApiResponse::json(StatusCode::OK, &payload, false))
}

/// `PUT /_internal/meta/index/{index}` — receives pushed `ClusterIndexMeta` (create or tombstone delete).
pub fn internal_put_index_meta(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let meta: ClusterIndexMeta = simd::parse_json(req.body)?;
    cluster.apply_index_meta_locally(meta, true)?;
    Ok(ApiResponse::json(
        StatusCode::OK,
        &json!({ "acknowledged": true }),
        false,
    ))
}

/// `PUT /_internal/shard/{index}/{shard}/_doc/{id}` — local shard upsert (replica sync or direct write).
pub fn internal_shard_upsert_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let id = req.param("id").unwrap_or_default();
    let refresh = req.query_param("refresh").as_deref() == Some("true");

    let route = cluster.get_route(index)?;
    let source: Value = simd::parse_json_value(req.body)?;
    if req.engine.get_shard(&route.meta.name, shard_id).is_none() {
        req.engine.create_or_ensure_shard(
            &route.meta.name,
            shard_id,
            route.meta.create_request.clone(),
        )?;
    }
    let rt = req
        .engine
        .get_or_init_shard_runtime(&route.meta.name, shard_id, &source)?;
    let (existed, doc_meta) =
        rt.upsert_doc_checked(id, &source, refresh, ConcurrencyCheck::default())?;

    let status = if existed {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    let mut ib = itoa::Buffer::new();
    let mut out = Vec::with_capacity(128 + route.meta.name.len() + id.len());
    out.extend_from_slice(b"{\"_index\":");
    crate::dsl::write_json_str(&mut out, &route.meta.name);
    out.extend_from_slice(b",\"_id\":");
    crate::dsl::write_json_str(&mut out, id);
    out.extend_from_slice(b",\"_version\":");
    out.extend_from_slice(ib.format(doc_meta.version).as_bytes());
    out.extend_from_slice(b",\"_seq_no\":");
    out.extend_from_slice(ib.format(doc_meta.seq_no).as_bytes());
    out.extend_from_slice(b",\"_primary_term\":");
    out.extend_from_slice(ib.format(doc_meta.primary_term).as_bytes());
    out.extend_from_slice(if existed {
        b",\"result\":\"updated\"}"
    } else {
        b",\"result\":\"created\"}"
    });
    Ok(ApiResponse::raw_json(status, out))
}

/// `DELETE /_internal/shard/{index}/{shard}/_doc/{id}` — local shard delete (replica sync).
pub fn internal_shard_delete_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let id = req.param("id").unwrap_or_default();
    let refresh = req.query_param("refresh").as_deref() == Some("true");

    let _ = cluster.get_index_meta(index)?;
    let (deleted, doc_meta) = match req.engine.get_shard(index, shard_id) {
        Some(managed) => match managed.runtime_if_ready()? {
            Some(rt) => rt.delete_doc(id, refresh)?,
            None => (
                false,
                crate::engine::DocMeta {
                    version: 1,
                    seq_no: 0,
                    primary_term: 1,
                },
            ),
        },
        None => (
            false,
            crate::engine::DocMeta {
                version: 1,
                seq_no: 0,
                primary_term: 1,
            },
        ),
    };
    let status = if deleted {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    };
    Ok(ApiResponse::json(
        status,
        &json!({
            "_index": index,
            "_id": id,
            "_version": doc_meta.version,
            "result": if deleted { "deleted" } else { "not_found" }
        }),
        false,
    ))
}

/// `GET /_internal/shard/{index}/{shard}/_doc/{id}` — direct point lookup on a local shard
/// using zero-`Value` raw `_source` splicing.
pub fn internal_shard_get_doc(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let _cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let id = req.param("id").unwrap_or_default();

    let hit = match req.engine.get_shard(index, shard_id) {
        Some(managed) => match managed.runtime_if_ready()? {
            Some(rt) => rt.get_doc_raw_with_meta(id)?,
            None => None,
        },
        None => None,
    };

    let mut ibuf = itoa::Buffer::new();
    match hit {
        Some((raw_opt, meta)) => {
            let extra = raw_opt.as_ref().map_or(0, |s| s.len() + 12);
            let mut out = Vec::with_capacity(140 + index.len() + id.len() + extra);
            out.extend_from_slice(b"{\"_index\":");
            crate::dsl::write_json_str(&mut out, index);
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
            let mut out = Vec::with_capacity(96 + index.len() + id.len());
            out.extend_from_slice(b"{\"_index\":");
            crate::dsl::write_json_str(&mut out, index);
            out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
            crate::dsl::write_json_str(&mut out, id);
            out.extend_from_slice(b",\"found\":false}");
            Ok(ApiResponse::raw_json(StatusCode::NOT_FOUND, out))
        }
    }
}

/// `POST /_internal/shard/{index}/{shard}/_bulk` — executes shard-scoped NDJSON bulk locally,
/// and when `?replicate=true` is set (primary forward), also replicates to shard replicas.
pub fn internal_shard_bulk(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let refresh = req.query_param("refresh").as_deref() == Some("true");
    let replicate = req.query_param("replicate").as_deref() == Some("true");
    let durability_override = match req
        .query_param("durability")
        .or_else(|| req.query_param("replication"))
    {
        Some(raw) => Some(DurabilityLevel::parse_str(&raw)?),
        None => None,
    };

    let meta = cluster.get_index_meta(index)?;
    let resp = cluster.execute_local_shard_bulk(&meta, shard_id, req.body, refresh)?;

    if replicate {
        let durability = durability_override.unwrap_or(meta.default_durability);
        let assignments = cluster.shard_assignments(&meta);
        if let Some(a) = assignments.into_iter().find(|x| x.shard_id == shard_id) {
            let _ = cluster.replicator.replicate_bulk(
                &a.replicas,
                &meta.name,
                shard_id,
                req.body,
                resp.items.len() as u64,
                refresh,
                durability,
            )?;
        }
    }

    Ok(ApiResponse::json(StatusCode::OK, &resp, false))
}

/// `POST /_internal/shard/{index}/{shard}/_search` — local shard search for scatter-gather.
pub fn internal_shard_search(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let body_val: Option<Value> = if req.body.is_empty() || simd::is_all_ascii_whitespace(req.body)
    {
        None
    } else {
        Some(simd::parse_json_value(req.body)?)
    };
    let parsed = parse_search_request(body_val.as_ref())?;
    let resp = cluster.execute_local_shard_search(index, shard_id, &parsed)?;
    Ok(ApiResponse::json(StatusCode::OK, &resp, false))
}

/// `POST /_internal/shard/{index}/{shard}/_count` — local shard count for scatter-gather.
pub fn internal_shard_count(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let body_val: Option<Value> = if req.body.is_empty() || simd::is_all_ascii_whitespace(req.body)
    {
        None
    } else {
        Some(simd::parse_json_value(req.body)?)
    };
    let parsed = parse_search_request(body_val.as_ref())?;
    let count = cluster.execute_local_shard_count(index, shard_id, &parsed.query)?;
    Ok(ApiResponse::json(
        StatusCode::OK,
        &json!({ "count": count, "_shards": ShardsInfo::single_ok() }),
        false,
    ))
}

/// `POST /_internal/shard/{index}/{shard}/_refresh`
pub fn internal_shard_refresh(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let _cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    if let Some(m) = req.engine.get_shard(index, shard_id) {
        if let Some(rt) = m.runtime_if_ready()? {
            rt.refresh()?;
        }
    }
    Ok(ApiResponse::json(
        StatusCode::OK,
        &RefreshResponse {
            _shards: ShardsInfo::single_ok(),
        },
        false,
    ))
}

/// `POST /_internal/shard/{index}/{shard}/_forcemerge`
pub fn internal_shard_forcemerge(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let _cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let max_segments = req
        .query_param("max_num_segments")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    if let Some(m) = req.engine.get_shard(index, shard_id) {
        if let Some(rt) = m.runtime_if_ready()? {
            rt.force_merge(max_segments)?;
        }
    }
    Ok(ApiResponse::json(
        StatusCode::OK,
        &RefreshResponse {
            _shards: ShardsInfo::single_ok(),
        },
        false,
    ))
}

/// `GET /_internal/shard/{index}/{shard}/_export?offset=0&limit=2000`
pub fn internal_shard_export(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    let index = req.param("index").unwrap_or_default();
    let shard_id = parse_shard_param(req)?;
    let offset = req
        .query_param("offset")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let limit = req
        .query_param("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2000)
        .clamp(1, 10_000);
    let page = cluster.export_local_shard_page(index, shard_id, offset, limit)?;
    Ok(ApiResponse::json(StatusCode::OK, &page, false))
}

/// `GET /_cluster/topology` — live multi-pod membership, shard placements, and replication stats.
pub fn cluster_topology(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    if let Some(cluster) = req.cluster {
        return Ok(req.json_ok(&cluster.topology_json()));
    }
    Ok(req.json_ok(&json!({
        "mode": "standalone",
        "node_id": req.engine.config.node_name,
        "nodes": [{
            "node_id": req.engine.config.node_name,
            "alive": true
        }]
    })))
}

/// `POST /_cluster/rebalance` — forces an immediate heartbeat poll + shard rebalance pass.
pub fn cluster_rebalance(req: &ApiRequest<'_>) -> EngineResult<ApiResponse> {
    let cluster = require_cluster(req)?;
    cluster.poll_peers_once();
    let (shards_moved, docs_moved) = cluster.run_rebalance_pass();
    Ok(req.json_ok(&json!({
        "acknowledged": true,
        "transferred_shards": shards_moved,
        "transferred_docs": docs_moved,
        "stats": cluster.stats_view()
    })))
}
