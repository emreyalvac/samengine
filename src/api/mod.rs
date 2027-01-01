pub mod auth;
pub mod bulk;
pub mod cluster_api;
pub mod compression;
pub mod handlers;
pub mod http;
pub mod kibana;
pub mod metrics;
pub mod server;

use std::sync::Arc;
use std::time::Instant;

use ::http::{Method, StatusCode};
use matchit::Router as RadixRouter;
use tracing::{debug, warn};

use crate::api::auth::AuthConfig;
use crate::api::http::{percent_decode, ApiRequest, ApiResponse, RequestHeaders};
use crate::api::metrics::{MetricRoute, MetricsRegistry};
use crate::cluster::ClusterCoordinator;
use crate::engine::Engine;
use crate::error::EngineResult;

#[derive(Debug, Clone, Copy)]
enum RouteId {
    Root,
    Metrics,
    Nodes,
    ClusterHealth,
    ClusterHealthIndex,
    ClusterSettings,
    ClusterState,
    ClusterStats,
    ClusterTopology,
    ClusterRebalance,
    InternalPing,
    InternalMetaIndex,
    InternalShardDoc,
    InternalShardBulk,
    InternalShardSearch,
    InternalShardCount,
    InternalShardRefresh,
    InternalShardForceMerge,
    InternalShardExport,
    CatRoot,
    CatIndices,
    CatIndicesPattern,
    CatTemplates,
    CatTemplatesName,
    CatAliases,
    CatAliasesName,
    CatHealth,
    MappingAll,
    SettingsAll,
    FieldCapsAll,
    Aliases,
    AliasAll,
    AliasByName,
    TemplateAll,
    TemplateByName,
    IndexTemplateAll,
    IndexTemplateByName,
    BulkGlobal,
    MSearchGlobal,
    MGetGlobal,
    SearchGlobal,
    CountGlobal,
    RefreshGlobal,
    ForceMergeGlobal,
    Reindex,
    IndexRoot,
    IndexMapping,
    IndexMappingDoc,
    IndexSettings,
    IndexAliasAll,
    IndexAliasByName,
    IndexFieldCaps,
    IndexDocAuto,
    IndexDocById,
    IndexDocSource,
    IndexCreateById,
    IndexUpdateById,
    IndexBulk,
    IndexRefresh,
    IndexForceMerge,
    IndexSearch,
    IndexMSearch,
    IndexMGet,
    IndexCount,
    IndexDeleteByQuery,
}

impl RouteId {
    #[inline]
    fn metric_route(self) -> MetricRoute {
        match self {
            RouteId::Metrics => MetricRoute::Metrics,
            RouteId::SearchGlobal
            | RouteId::IndexSearch
            | RouteId::MSearchGlobal
            | RouteId::IndexMSearch
            | RouteId::CountGlobal
            | RouteId::IndexCount => MetricRoute::Search,
            RouteId::BulkGlobal | RouteId::IndexBulk => MetricRoute::Bulk,
            RouteId::IndexDocAuto
            | RouteId::IndexDocById
            | RouteId::IndexDocSource
            | RouteId::IndexCreateById
            | RouteId::IndexUpdateById
            | RouteId::MGetGlobal
            | RouteId::IndexMGet => MetricRoute::Doc,
            RouteId::IndexRoot
            | RouteId::IndexRefresh
            | RouteId::RefreshGlobal
            | RouteId::IndexForceMerge
            | RouteId::ForceMergeGlobal
            | RouteId::IndexMapping
            | RouteId::IndexMappingDoc
            | RouteId::IndexSettings
            | RouteId::IndexAliasAll
            | RouteId::IndexAliasByName
            | RouteId::IndexDeleteByQuery
            | RouteId::Reindex => MetricRoute::Index,
            RouteId::Root
            | RouteId::Nodes
            | RouteId::ClusterHealth
            | RouteId::ClusterHealthIndex
            | RouteId::ClusterSettings
            | RouteId::ClusterState
            | RouteId::ClusterStats
            | RouteId::ClusterTopology
            | RouteId::ClusterRebalance
            | RouteId::InternalPing
            | RouteId::InternalMetaIndex
            | RouteId::InternalShardDoc
            | RouteId::InternalShardBulk
            | RouteId::InternalShardSearch
            | RouteId::InternalShardCount
            | RouteId::InternalShardRefresh
            | RouteId::InternalShardForceMerge
            | RouteId::InternalShardExport
            | RouteId::CatRoot
            | RouteId::CatIndices
            | RouteId::CatIndicesPattern
            | RouteId::CatTemplates
            | RouteId::CatTemplatesName
            | RouteId::CatAliases
            | RouteId::CatAliasesName
            | RouteId::CatHealth => MetricRoute::Cluster,
            _ => MetricRoute::Other,
        }
    }
}

/// Pre-compiled radix-tree API router (zero-allocation path matching via `matchit`).
pub struct ApiRouter {
    engine: Arc<Engine>,
    cluster: Option<Arc<ClusterCoordinator>>,
    routes: RadixRouter<RouteId>,
    auth: AuthConfig,
    metrics: MetricsRegistry,
}

impl ApiRouter {
    pub fn new(engine: Arc<Engine>) -> Arc<Self> {
        Self::with_auth_and_cluster(engine, AuthConfig::default(), None)
    }

    pub fn with_auth(engine: Arc<Engine>, auth: AuthConfig) -> Arc<Self> {
        Self::with_auth_and_cluster(engine, auth, None)
    }

    pub fn with_auth_and_cluster(
        engine: Arc<Engine>,
        auth: AuthConfig,
        cluster: Option<Arc<ClusterCoordinator>>,
    ) -> Arc<Self> {
        let mut r = RadixRouter::new();
        let entries: &[(&str, RouteId)] = &[
            ("/", RouteId::Root),
            ("/_metrics", RouteId::Metrics),
            ("/metrics", RouteId::Metrics),
            ("/_nodes", RouteId::Nodes),
            ("/_nodes/*rest", RouteId::Nodes),
            ("/_cluster/health", RouteId::ClusterHealth),
            ("/_cluster/health/:index", RouteId::ClusterHealthIndex),
            ("/_cluster/settings", RouteId::ClusterSettings),
            ("/_cluster/state", RouteId::ClusterState),
            ("/_cluster/state/*rest", RouteId::ClusterState),
            ("/_cluster/stats", RouteId::ClusterStats),
            ("/_cluster/topology", RouteId::ClusterTopology),
            ("/_cluster/rebalance", RouteId::ClusterRebalance),
            ("/_internal/ping", RouteId::InternalPing),
            ("/_internal/meta/index/:index", RouteId::InternalMetaIndex),
            ("/_internal/shard/:index/:shard/_doc/:id", RouteId::InternalShardDoc),
            ("/_internal/shard/:index/:shard/_bulk", RouteId::InternalShardBulk),
            ("/_internal/shard/:index/:shard/_search", RouteId::InternalShardSearch),
            ("/_internal/shard/:index/:shard/_count", RouteId::InternalShardCount),
            ("/_internal/shard/:index/:shard/_refresh", RouteId::InternalShardRefresh),
            (
                "/_internal/shard/:index/:shard/_forcemerge",
                RouteId::InternalShardForceMerge,
            ),
            ("/_internal/shard/:index/:shard/_export", RouteId::InternalShardExport),
            ("/_cat", RouteId::CatRoot),
            ("/_cat/indices", RouteId::CatIndices),
            ("/_cat/indices/:index", RouteId::CatIndicesPattern),
            ("/_cat/templates", RouteId::CatTemplates),
            ("/_cat/templates/:name", RouteId::CatTemplatesName),
            ("/_cat/aliases", RouteId::CatAliases),
            ("/_cat/aliases/:alias", RouteId::CatAliasesName),
            ("/_cat/health", RouteId::CatHealth),
            ("/_mapping", RouteId::MappingAll),
            ("/_settings", RouteId::SettingsAll),
            ("/_field_caps", RouteId::FieldCapsAll),
            ("/_aliases", RouteId::Aliases),
            ("/_alias", RouteId::AliasAll),
            ("/_alias/:alias", RouteId::AliasByName),
            ("/_template", RouteId::TemplateAll),
            ("/_template/:name", RouteId::TemplateByName),
            ("/_index_template", RouteId::IndexTemplateAll),
            ("/_index_template/:name", RouteId::IndexTemplateByName),
            ("/_bulk", RouteId::BulkGlobal),
            ("/_msearch", RouteId::MSearchGlobal),
            ("/_mget", RouteId::MGetGlobal),
            ("/_search", RouteId::SearchGlobal),
            ("/_count", RouteId::CountGlobal),
            ("/_refresh", RouteId::RefreshGlobal),
            ("/_forcemerge", RouteId::ForceMergeGlobal),
            ("/_reindex", RouteId::Reindex),
            ("/:index", RouteId::IndexRoot),
            ("/:index/_mapping", RouteId::IndexMapping),
            ("/:index/_mapping/_doc", RouteId::IndexMappingDoc),
            ("/:index/_settings", RouteId::IndexSettings),
            ("/:index/_alias", RouteId::IndexAliasAll),
            ("/:index/_alias/:alias", RouteId::IndexAliasByName),
            ("/:index/_field_caps", RouteId::IndexFieldCaps),
            ("/:index/_doc", RouteId::IndexDocAuto),
            ("/:index/_doc/:id", RouteId::IndexDocById),
            ("/:index/_doc/:id/_source", RouteId::IndexDocSource),
            ("/:index/_create/:id", RouteId::IndexCreateById),
            ("/:index/_update/:id", RouteId::IndexUpdateById),
            ("/:index/_bulk", RouteId::IndexBulk),
            ("/:index/_refresh", RouteId::IndexRefresh),
            ("/:index/_forcemerge", RouteId::IndexForceMerge),
            ("/:index/_search", RouteId::IndexSearch),
            ("/:index/_msearch", RouteId::IndexMSearch),
            ("/:index/_mget", RouteId::IndexMGet),
            ("/:index/_count", RouteId::IndexCount),
            ("/:index/_delete_by_query", RouteId::IndexDeleteByQuery),
        ];

        for &(path, id) in entries {
            r.insert(path, id)
                .unwrap_or_else(|e| panic!("failed to register route {path}: {e}"));
        }

        Arc::new(Self {
            engine,
            cluster,
            routes: r,
            auth,
            metrics: MetricsRegistry::new(),
        })
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn cluster(&self) -> Option<&Arc<ClusterCoordinator>> {
        self.cluster.as_ref()
    }

    pub fn auth(&self) -> &AuthConfig {
        &self.auth
    }

    pub fn metrics(&self) -> &MetricsRegistry {
        &self.metrics
    }

    /// Returns `true` for routes that perform potentially blocking/CPU-heavy work (bulk ingest,
    /// force merges, commits, reindex, delete-by-query, multi-search, or inter-pod cluster RPCs)
    /// and should run off the `monoio` I/O reactor.
    #[inline]
    pub fn should_offload(&self, method: &Method, target: &str) -> bool {
        let (raw_path, query) = match memchr::memchr(b'?', target.as_bytes()) {
            Some(pos) => (&target[..pos], Some(&target[pos + 1..])),
            None => (target, None),
        };
        let path = if raw_path.len() > 1 && raw_path.ends_with('/') {
            &raw_path[..raw_path.len() - 1]
        } else {
            raw_path
        };
        if let Some(ref cluster) = self.cluster {
            // Pure local fast paths run inline on `monoio` with zero BlockingPool bounce:
            // - Internal ping, metrics, root
            // - Pure local shard RPCs (`/_internal/shard/.../_search`, `_count`, `_doc`)
            // - Local `GET /:index/_doc/:id` hits (0 network hops!)
            if let Ok(m) = self.routes.at(path) {
                match *m.value {
                    RouteId::Root
                    | RouteId::Metrics
                    | RouteId::InternalPing
                    | RouteId::InternalShardSearch
                    | RouteId::InternalShardCount
                    | RouteId::InternalShardDoc => return false,
                    RouteId::IndexDocById if *method == Method::GET || *method == Method::HEAD => {
                        let idx = m.params.get("index").unwrap_or_default();
                        let id = m.params.get("id").unwrap_or_default();
                        let routing = query.and_then(|q| {
                            q.split('&')
                                .find_map(|kv| kv.strip_prefix("routing="))
                                .map(percent_decode)
                        });
                        if cluster.is_doc_local(idx, id, routing.as_deref()) {
                            return false;
                        }
                    }
                    RouteId::IndexDocById | RouteId::IndexCreateById
                        if *method == Method::PUT || *method == Method::POST =>
                    {
                        let idx = m.params.get("index").unwrap_or_default();
                        let id = m.params.get("id").unwrap_or_default();
                        let mut routing: Option<String> = None;
                        let mut durability: Option<String> = None;
                        let mut refresh: Option<String> = None;
                        if let Some(q) = query {
                            for kv in q.split('&') {
                                if let Some(v) = kv.strip_prefix("routing=") {
                                    routing = Some(percent_decode(v));
                                } else if let Some(v) = kv.strip_prefix("durability=") {
                                    durability = Some(percent_decode(v));
                                } else if let Some(v) = kv.strip_prefix("replication=") {
                                    if durability.is_none() {
                                        durability = Some(percent_decode(v));
                                    }
                                } else if let Some(v) = kv.strip_prefix("refresh=") {
                                    refresh = Some(percent_decode(v));
                                }
                            }
                        }
                        if cluster.is_doc_local_nonblocking_write(
                            idx,
                            id,
                            routing.as_deref(),
                            durability.as_deref(),
                            refresh.as_deref(),
                        ) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
            return true;
        }
        match self.routes.at(path) {
            Ok(m) => matches!(
                *m.value,
                RouteId::BulkGlobal
                    | RouteId::IndexBulk
                    | RouteId::ForceMergeGlobal
                    | RouteId::IndexForceMerge
                    | RouteId::RefreshGlobal
                    | RouteId::IndexRefresh
                    | RouteId::Reindex
                    | RouteId::IndexDeleteByQuery
                    | RouteId::MSearchGlobal
                    | RouteId::IndexMSearch
            ),
            Err(_) => false,
        }
    }

    /// Checks whether a target URI is `/_metrics` or `/metrics`.
    #[inline]
    pub fn is_metrics_target(target: &str) -> bool {
        let raw_path = match memchr::memchr(b'?', target.as_bytes()) {
            Some(pos) => &target[..pos],
            None => target,
        };
        let path = if raw_path.len() > 1 && raw_path.ends_with('/') {
            &raw_path[..raw_path.len() - 1]
        } else {
            raw_path
        };
        path == "/_metrics" || path == "/metrics"
    }

    /// Dispatches a parsed HTTP request synchronously (without auth headers).
    #[inline]
    pub fn dispatch(&self, method: Method, target: &str, body: &[u8]) -> ApiResponse {
        self.dispatch_with_headers(method, target, body, RequestHeaders::default())
    }

    /// Dispatches a parsed HTTP request synchronously through auth, metrics, radix tree, and handlers.
    #[inline]
    pub fn dispatch_with_headers(
        &self,
        method: Method,
        target: &str,
        body: &[u8],
        headers: RequestHeaders<'_>,
    ) -> ApiResponse {
        struct InflightGuard<'a>(&'a MetricsRegistry);
        impl Drop for InflightGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.dec_inflight();
            }
        }

        let start = Instant::now();
        self.metrics.inc_inflight();
        let _inflight_guard = InflightGuard(&self.metrics);

        let (raw_path, query) = match memchr::memchr(b'?', target.as_bytes()) {
            Some(pos) => (&target[..pos], Some(&target[pos + 1..])),
            None => (target, None),
        };

        // Strip trailing slash except root `/`
        let path = if raw_path.len() > 1 && raw_path.ends_with('/') {
            &raw_path[..raw_path.len() - 1]
        } else {
            raw_path
        };

        let pretty = !query.is_some_and(|q| q.split('&').any(|kv| kv == "pretty=false"));

        let is_internal_path = path.starts_with("/_internal/");
        if is_internal_path {
            if let Some(ref c) = self.cluster {
                if !c.verify_cluster_secret(headers.x_cluster_secret) {
                    let resp = ApiResponse::unauthorized(pretty);
                    self.metrics
                        .record(MetricRoute::Cluster, resp.status, start.elapsed());
                    return resp;
                }
            }
        } else {
            let is_metrics_path = path == "/_metrics" || path == "/metrics";
            if self.auth.is_enabled()
                && !self
                    .auth
                    .authorize(headers.authorization, headers.x_api_key, is_metrics_path)
            {
                let resp = ApiResponse::unauthorized(pretty);
                self.metrics.record(
                    if is_metrics_path {
                        MetricRoute::Metrics
                    } else {
                        MetricRoute::Other
                    },
                    resp.status,
                    start.elapsed(),
                );
                return resp;
            }
        }

        let matched = match self.routes.at(path) {
            Ok(m) => m,
            Err(_) => {
                warn!(%method, uri = target, status = 404, "no route matched");
                let resp = ApiResponse::json(
                    StatusCode::NOT_FOUND,
                    &serde_json::json!({
                        "error": format!("no handler found for uri [{path}] and method [{method}]"),
                        "status": 404
                    }),
                    pretty,
                );
                self.metrics
                    .record(MetricRoute::Other, resp.status, start.elapsed());
                return resp;
            }
        };

        let route_id = *matched.value;
        let metric_route = route_id.metric_route();
        let mut params = Vec::with_capacity(2);
        for (k, v) in matched.params.iter() {
            params.push((k, percent_decode(v)));
        }

        let req = ApiRequest {
            engine: &self.engine,
            cluster: self.cluster.as_deref(),
            method: method.clone(),
            path,
            query,
            params,
            body,
            pretty,
        };

        let result: EngineResult<ApiResponse> = match (route_id, method.as_str()) {
            (RouteId::Root, "GET" | "HEAD") => handlers::root_info(&req),
            (RouteId::Metrics, "GET" | "HEAD") => Ok(ApiResponse::prometheus(
                self.metrics.render_prometheus(&self.engine),
            )),
            (RouteId::Nodes, "GET") => kibana::get_nodes(&req),
            (RouteId::ClusterHealth | RouteId::ClusterHealthIndex, "GET") => {
                kibana::cluster_health(&req)
            }
            (RouteId::ClusterSettings, "GET") => kibana::get_cluster_settings(&req),
            (RouteId::ClusterSettings, "PUT") => kibana::put_cluster_settings(&req),
            (RouteId::ClusterState, "GET") => kibana::cluster_state(&req),
            (RouteId::ClusterStats, "GET") => kibana::cluster_stats(&req),
            (RouteId::ClusterTopology, "GET") => cluster_api::cluster_topology(&req),
            (RouteId::ClusterRebalance, "POST") => cluster_api::cluster_rebalance(&req),
            (RouteId::InternalPing, "GET") => cluster_api::internal_ping(&req),
            (RouteId::InternalMetaIndex, "PUT") => cluster_api::internal_put_index_meta(&req),
            (RouteId::InternalShardDoc, "PUT" | "POST") => {
                cluster_api::internal_shard_upsert_doc(&req)
            }
            (RouteId::InternalShardDoc, "DELETE") => cluster_api::internal_shard_delete_doc(&req),
            (RouteId::InternalShardDoc, "GET") => cluster_api::internal_shard_get_doc(&req),
            (RouteId::InternalShardBulk, "POST") => cluster_api::internal_shard_bulk(&req),
            (RouteId::InternalShardSearch, "POST" | "GET") => {
                cluster_api::internal_shard_search(&req)
            }
            (RouteId::InternalShardCount, "POST" | "GET") => {
                cluster_api::internal_shard_count(&req)
            }
            (RouteId::InternalShardRefresh, "POST" | "GET") => {
                cluster_api::internal_shard_refresh(&req)
            }
            (RouteId::InternalShardForceMerge, "POST") => {
                cluster_api::internal_shard_forcemerge(&req)
            }
            (RouteId::InternalShardExport, "GET") => cluster_api::internal_shard_export(&req),
            (RouteId::CatRoot, "HEAD" | "GET") => Ok(ApiResponse::empty(StatusCode::OK)),
            (RouteId::CatIndices | RouteId::CatIndicesPattern, "GET") => kibana::cat_indices(&req),
            (RouteId::CatTemplates | RouteId::CatTemplatesName, "GET") => {
                kibana::cat_templates(&req)
            }
            (RouteId::CatAliases | RouteId::CatAliasesName, "GET") => kibana::cat_aliases(&req),
            (RouteId::CatHealth, "GET") => kibana::cat_health(&req),
            (RouteId::MappingAll | RouteId::IndexMapping | RouteId::IndexMappingDoc, "GET") => {
                kibana::get_mapping(&req)
            }
            (RouteId::IndexMapping | RouteId::IndexMappingDoc, "PUT" | "POST") => {
                kibana::put_mapping(&req)
            }
            (RouteId::SettingsAll | RouteId::IndexSettings, "GET") => kibana::get_settings(&req),
            (RouteId::IndexSettings, "PUT") => kibana::put_settings(&req),
            (RouteId::FieldCapsAll | RouteId::IndexFieldCaps, "GET" | "POST") => {
                kibana::field_caps(&req)
            }
            (RouteId::Aliases, "POST") => kibana::update_aliases(&req),
            (RouteId::Aliases, "GET") => kibana::get_aliases(&req),
            (
                RouteId::AliasAll
                | RouteId::AliasByName
                | RouteId::IndexAliasAll
                | RouteId::IndexAliasByName,
                "GET",
            ) => kibana::get_aliases(&req),
            (RouteId::AliasByName, "HEAD") => kibana::head_alias(&req),
            (RouteId::IndexAliasByName, "PUT" | "POST") => kibana::put_index_alias(&req),
            (RouteId::IndexAliasByName, "DELETE") => kibana::delete_index_alias(&req),
            (RouteId::TemplateAll | RouteId::TemplateByName, "GET") => kibana::get_templates(&req),
            (RouteId::TemplateByName, "PUT" | "POST") => kibana::put_template(&req),
            (RouteId::TemplateByName, "HEAD") => kibana::head_template(&req),
            (RouteId::TemplateByName, "DELETE") => kibana::delete_template(&req),
            (RouteId::IndexTemplateAll | RouteId::IndexTemplateByName, "GET") => {
                kibana::get_index_templates(&req)
            }
            (RouteId::IndexTemplateByName, "PUT" | "POST") => kibana::put_index_template(&req),
            (RouteId::IndexTemplateByName, "DELETE") => kibana::delete_index_template(&req),
            (RouteId::BulkGlobal, "POST" | "PUT") => handlers::bulk_global(&req),
            (RouteId::MSearchGlobal | RouteId::IndexMSearch, "POST" | "GET") => {
                kibana::msearch_handler(&req)
            }
            (RouteId::MGetGlobal | RouteId::IndexMGet, "POST" | "GET") => {
                kibana::mget_handler(&req)
            }
            (RouteId::SearchGlobal, "POST" | "GET") => kibana::search_all(&req),
            (RouteId::CountGlobal | RouteId::IndexCount, "POST" | "GET") => {
                kibana::count_handler(&req)
            }
            (RouteId::RefreshGlobal, "POST" | "GET") => kibana::refresh_all(&req),
            (RouteId::ForceMergeGlobal, "POST") => handlers::force_merge_all(&req),
            (RouteId::Reindex, "POST") => kibana::reindex_handler(&req),
            (RouteId::IndexRoot, "PUT") => handlers::create_index(&req),
            (RouteId::IndexRoot, "DELETE") => handlers::delete_index(&req),
            (RouteId::IndexRoot, "GET") => kibana::get_index_info(&req),
            (RouteId::IndexRoot, "HEAD") => kibana::head_index(&req),
            (RouteId::IndexDocAuto, "POST") => handlers::create_doc_auto_id(&req),
            (RouteId::IndexDocById, "PUT" | "POST") => handlers::upsert_doc_with_id(&req, false),
            (RouteId::IndexDocById, "GET") => handlers::get_doc(&req),
            (RouteId::IndexDocById, "HEAD") => handlers::head_doc(&req),
            (RouteId::IndexDocById, "DELETE") => handlers::delete_doc(&req),
            (RouteId::IndexDocSource, "GET") => handlers::get_doc_source_only(&req),
            (RouteId::IndexCreateById, "PUT" | "POST") => handlers::upsert_doc_with_id(&req, true),
            (RouteId::IndexUpdateById, "POST") => handlers::update_doc_with_id(&req),
            (RouteId::IndexBulk, "POST" | "PUT") => handlers::bulk_index(&req),
            (RouteId::IndexRefresh, "POST" | "GET") => handlers::refresh_index(&req),
            (RouteId::IndexForceMerge, "POST") => handlers::force_merge_index(&req),
            (RouteId::IndexSearch, "POST" | "GET") => handlers::search_index(&req),
            (RouteId::IndexDeleteByQuery, "POST") => kibana::delete_by_query(&req),
            _ => Ok(ApiResponse::json(
                StatusCode::METHOD_NOT_ALLOWED,
                &serde_json::json!({
                    "error": format!("Incorrect HTTP method for uri [{path}] and method [{method}]"),
                    "status": 405
                }),
                pretty,
            )),
        };

        let resp = match result {
            Ok(r) => r,
            Err(err) => ApiResponse::from_error(&err, pretty),
        };

        self.metrics
            .record(metric_route, resp.status, start.elapsed());

        if resp.status.is_client_error() || resp.status.is_server_error() {
            warn!(%method, uri = target, status = resp.status.as_u16(), "request returned error status");
        } else {
            debug!(%method, uri = target, status = resp.status.as_u16(), "request handled");
        }

        resp
    }
}
