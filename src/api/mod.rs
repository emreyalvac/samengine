pub mod bulk;
pub mod handlers;
pub mod http;
pub mod kibana;
pub mod server;

use std::sync::Arc;

use ::http::{Method, StatusCode};
use matchit::Router as RadixRouter;
use tracing::{debug, warn};

use crate::api::http::{percent_decode, ApiRequest, ApiResponse};
use crate::engine::Engine;
use crate::error::EngineResult;

#[derive(Debug, Clone, Copy)]
enum RouteId {
    Root,
    Nodes,
    ClusterHealth,
    ClusterHealthIndex,
    ClusterSettings,
    ClusterState,
    ClusterStats,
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
    IndexSearch,
    IndexMSearch,
    IndexMGet,
    IndexCount,
    IndexDeleteByQuery,
}

/// Pre-compiled radix-tree API router (zero-allocation path matching via `matchit`).
pub struct ApiRouter {
    engine: Arc<Engine>,
    routes: RadixRouter<RouteId>,
}

impl ApiRouter {
    pub fn new(engine: Arc<Engine>) -> Arc<Self> {
        let mut r = RadixRouter::new();
        let entries: &[(&str, RouteId)] = &[
            ("/", RouteId::Root),
            ("/_nodes", RouteId::Nodes),
            ("/_nodes/*rest", RouteId::Nodes),
            ("/_cluster/health", RouteId::ClusterHealth),
            ("/_cluster/health/:index", RouteId::ClusterHealthIndex),
            ("/_cluster/settings", RouteId::ClusterSettings),
            ("/_cluster/state", RouteId::ClusterState),
            ("/_cluster/state/*rest", RouteId::ClusterState),
            ("/_cluster/stats", RouteId::ClusterStats),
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

        Arc::new(Self { engine, routes: r })
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Dispatches a parsed HTTP request synchronously through the radix tree and handlers.
    #[inline]
    pub fn dispatch(&self, method: Method, target: &str, body: &[u8]) -> ApiResponse {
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

        let matched = match self.routes.at(path) {
            Ok(m) => m,
            Err(_) => {
                warn!(%method, uri = target, status = 404, "no route matched");
                return ApiResponse::json(
                    StatusCode::NOT_FOUND,
                    &serde_json::json!({
                        "error": format!("no handler found for uri [{path}] and method [{method}]"),
                        "status": 404
                    }),
                    pretty,
                );
            }
        };

        let route_id = *matched.value;
        let mut params = Vec::with_capacity(2);
        for (k, v) in matched.params.iter() {
            params.push((k, percent_decode(v)));
        }

        let req = ApiRequest {
            engine: &self.engine,
            method: method.clone(),
            path,
            query,
            params,
            body,
            pretty,
        };

        let result: EngineResult<ApiResponse> = match (route_id, method.as_str()) {
            (RouteId::Root, "GET" | "HEAD") => handlers::root_info(&req),
            (RouteId::Nodes, "GET") => kibana::get_nodes(&req),
            (RouteId::ClusterHealth | RouteId::ClusterHealthIndex, "GET") => {
                kibana::cluster_health(&req)
            }
            (RouteId::ClusterSettings, "GET") => kibana::get_cluster_settings(&req),
            (RouteId::ClusterSettings, "PUT") => kibana::put_cluster_settings(&req),
            (RouteId::ClusterState, "GET") => kibana::cluster_state(&req),
            (RouteId::ClusterStats, "GET") => kibana::cluster_stats(&req),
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

        if resp.status.is_client_error() || resp.status.is_server_error() {
            warn!(%method, uri = target, status = resp.status.as_u16(), "request returned error status");
        } else {
            debug!(%method, uri = target, status = resp.status.as_u16(), "request handled");
        }

        resp
    }
}
