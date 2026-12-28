pub mod bulk;
pub mod handlers;
pub mod kibana;

use std::sync::Arc;

use axum::{
    body::{to_bytes, Body},
    extract::Request,
    http::{header, HeaderName, HeaderValue},
    middleware::{self, Next},
    response::Response,
    routing::{get, head, post, put},
    Router,
};
use tracing::{debug, warn};

use crate::engine::Engine;

async fn elastic_headers_and_logging(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let disable_pretty = uri
        .query()
        .is_some_and(|q| q.split('&').any(|kv| kv == "pretty=false"));

    let mut resp = next.run(req).await;
    let status = resp.status();

    resp.headers_mut().insert(
        HeaderName::from_static("x-elastic-product"),
        HeaderValue::from_static("Elasticsearch"),
    );

    if !disable_pretty {
        let is_json = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("application/json"));

        if is_json {
            let (mut parts, body) = resp.into_parts();
            if let Ok(bytes) = to_bytes(body, 64 * 1024 * 1024).await {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    if let Ok(mut pretty) = serde_json::to_vec_pretty(&val) {
                        pretty.push(b'\n');
                        parts.headers.remove(header::CONTENT_LENGTH);
                        resp = Response::from_parts(parts, Body::from(pretty));
                    } else {
                        resp = Response::from_parts(parts, Body::from(bytes));
                    }
                } else {
                    resp = Response::from_parts(parts, Body::from(bytes));
                }
            } else {
                resp = Response::from_parts(parts, Body::empty());
            }
        }
    }

    if status.is_client_error() || status.is_server_error() {
        warn!(%method, %uri, status = status.as_u16(), "request returned error status");
    } else {
        debug!(%method, %uri, status = status.as_u16(), "request handled");
    }

    resp
}

pub fn build_router(engine: Arc<Engine>) -> Router {
    Router::new()
        // Root & Cluster/Node endpoints
        .route("/", get(handlers::root_info).head(handlers::root_info))
        .route("/_nodes", get(kibana::get_nodes))
        .route("/_nodes/*rest", get(kibana::get_nodes))
        .route("/_cluster/health", get(kibana::cluster_health))
        .route("/_cluster/health/:index", get(kibana::cluster_health))
        .route(
            "/_cluster/settings",
            get(kibana::get_cluster_settings).put(kibana::put_cluster_settings),
        )
        .route("/_cluster/state", get(kibana::cluster_state))
        .route("/_cluster/state/*rest", get(kibana::cluster_state))
        .route("/_cluster/stats", get(kibana::cluster_stats))
        // Cat & Global metadata
        .route("/_cat/indices", get(kibana::cat_indices))
        .route("/_cat/indices/:index", get(kibana::cat_indices))
        .route("/_cat/templates", get(kibana::cat_templates))
        .route("/_cat/templates/:name", get(kibana::cat_templates))
        .route("/_cat/aliases", get(kibana::cat_aliases))
        .route("/_cat/aliases/:alias", get(kibana::cat_aliases))
        .route("/_cat/health", get(kibana::cat_health))
        .route("/_mapping", get(kibana::get_mapping))
        .route("/_settings", get(kibana::get_settings))
        .route(
            "/_field_caps",
            get(kibana::field_caps).post(kibana::field_caps),
        )
        // Aliases
        .route(
            "/_aliases",
            post(kibana::update_aliases).get(kibana::get_all_aliases),
        )
        .route("/_alias", get(kibana::get_all_aliases))
        .route(
            "/_alias/:alias",
            get(kibana::get_alias_by_name).head(kibana::head_alias),
        )
        // Templates (legacy + composable)
        .route("/_template", get(kibana::get_templates))
        .route(
            "/_template/:name",
            get(kibana::get_templates)
                .put(kibana::put_template)
                .delete(kibana::delete_template)
                .head(kibana::head_template),
        )
        .route("/_index_template", get(kibana::get_index_templates))
        .route(
            "/_index_template/:name",
            get(kibana::get_index_templates)
                .put(kibana::put_index_template)
                .delete(kibana::delete_index_template),
        )
        // Global Bulk, Multi-Search, Multi-Get, Search, Count, Refresh, Reindex
        .route("/_bulk", post(handlers::bulk_global).put(handlers::bulk_global))
        .route("/_msearch", post(kibana::msearch_handler).get(kibana::msearch_handler))
        .route("/_mget", post(kibana::mget_handler).get(kibana::mget_handler))
        .route("/_search", post(kibana::search_all).get(kibana::search_all))
        .route("/_count", post(kibana::count_handler).get(kibana::count_handler))
        .route("/_refresh", post(kibana::refresh_all).get(kibana::refresh_all))
        .route("/_reindex", post(kibana::reindex_handler))
        // Per-Index Management
        .route(
            "/:index",
            put(handlers::create_index)
                .delete(handlers::delete_index)
                .get(kibana::get_index_info)
                .head(kibana::head_index),
        )
        .route(
            "/:index/_mapping",
            get(kibana::get_mapping).put(kibana::put_mapping),
        )
        .route(
            "/:index/_settings",
            get(kibana::get_settings).put(kibana::put_settings),
        )
        .route("/:index/_alias", get(kibana::get_index_aliases))
        .route(
            "/:index/_alias/:alias",
            get(kibana::get_index_alias_by_name)
                .put(kibana::put_index_alias)
                .post(kibana::put_index_alias)
                .delete(kibana::delete_index_alias),
        )
        .route(
            "/:index/_field_caps",
            get(kibana::field_caps).post(kibana::field_caps),
        )
        // Per-Index Document CRUD
        .route("/:index/_doc", post(handlers::create_doc_auto_id))
        .route(
            "/:index/_doc/:id",
            put(handlers::upsert_doc_with_id)
                .post(handlers::upsert_doc_with_id)
                .get(handlers::get_doc)
                .head(handlers::head_doc)
                .delete(handlers::delete_doc),
        )
        .route("/:index/_doc/:id/_source", get(handlers::get_doc_source_only))
        .route(
            "/:index/_create/:id",
            put(handlers::create_doc_with_id).post(handlers::create_doc_with_id),
        )
        .route("/:index/_update/:id", post(handlers::update_doc_with_id))
        // Per-Index Bulk, Refresh, Search, Multi-Search, Multi-Get, Count, Delete-By-Query
        .route("/:index/_bulk", post(handlers::bulk_index).put(handlers::bulk_index))
        .route(
            "/:index/_refresh",
            post(handlers::refresh_index).get(handlers::refresh_index),
        )
        .route(
            "/:index/_search",
            post(handlers::search_index).get(handlers::search_index),
        )
        .route(
            "/:index/_msearch",
            post(kibana::msearch_handler).get(kibana::msearch_handler),
        )
        .route(
            "/:index/_mget",
            post(kibana::mget_handler).get(kibana::mget_handler),
        )
        .route(
            "/:index/_count",
            post(kibana::count_handler).get(kibana::count_handler),
        )
        .route("/:index/_delete_by_query", post(kibana::delete_by_query))
        // Legacy ES 6/7 typed endpoints fallback (e.g. `/:index/_doc` already above; handle `HEAD /:index/_mapping` etc.)
        .route("/:index/_mapping/_doc", get(kibana::get_mapping).put(kibana::put_mapping))
        .route("/_cat", head(|| async { axum::http::StatusCode::OK }))
        .layer(middleware::from_fn(elastic_headers_and_logging))
        .with_state(engine)
}
