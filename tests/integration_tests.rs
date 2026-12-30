use std::sync::Arc;
use std::thread;

use http::{Method, StatusCode};
use serde_json::{json, Value};

use sam_engine::api::ApiRouter;
use sam_engine::engine::{Engine, EngineConfig};

fn test_app() -> Arc<ApiRouter> {
    let config = EngineConfig {
        auto_refresh_interval: None,
        writer_memory_bytes: 15_000_000,
        ..EngineConfig::default()
    };
    let engine = Engine::new_in_memory(config);
    ApiRouter::new(engine)
}

fn send_json(
    app: &ApiRouter,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let payload = match body {
        Some(v) => serde_json::to_vec(&v).unwrap(),
        None => Vec::new(),
    };
    let resp = app.dispatch(method, uri, &payload);
    let json: Value = serde_json::from_slice(&resp.body).unwrap_or_else(|e| {
        panic!(
            "expected valid JSON response from {uri} (status {}), got {:?}: {e}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        )
    });
    (resp.status, json)
}

fn send_ndjson(app: &ApiRouter, uri: &str, body: &str) -> (StatusCode, Value) {
    let resp = app.dispatch(Method::POST, uri, body.as_bytes());
    let json: Value = serde_json::from_slice(&resp.body).unwrap();
    (resp.status, json)
}

fn setup_products_index(app: &ApiRouter) {
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": {
                    "type": "text",
                    "fields": {
                        "keyword": { "type": "keyword" }
                    }
                },
                "category": { "type": "keyword" },
                "tags": { "type": "keyword" },
                "price": { "type": "double" },
                "stock": { "type": "long" },
                "in_stock": { "type": "boolean" },
                "created_at": { "type": "date" },
                "notes": { "type": "text" },
                "meta": {
                    "properties": {
                        "brand": { "type": "keyword" }
                    }
                }
            }
        }
    });
    let (status, body) = send_json(app, Method::PUT, "/products", Some(mapping));
    assert_eq!(status, StatusCode::OK, "create index failed: {body}");
    assert_eq!(body["acknowledged"], true);

    let ndjson = concat!(
        r#"{"index":{"_id":"1"}}"#, "\n",
        r#"{"title":"Rust Search Engine","category":"books","tags":["rust","search"],"price":49.5,"stock":10,"in_stock":true,"created_at":"2025-01-10T10:00:00Z","notes":"fast full-text engine","meta":{"brand":"Oreilly"}}"#, "\n",
        r#"{"index":{"_id":"2"}}"#, "\n",
        r#"{"title":"Rust Systems Programming","category":"books","tags":["rust","systems"],"price":59.0,"stock":5,"in_stock":true,"created_at":"2025-02-15T12:00:00Z","meta":{"brand":"NoStarch"}}"#, "\n",
        r#"{"index":{"_id":"3"}}"#, "\n",
        r#"{"title":"Mechanical Keyboard","category":"hardware","tags":["keyboard","usb"],"price":129.99,"stock":0,"in_stock":false,"created_at":"2025-03-01T08:30:00Z","notes":"tactile switches","meta":{"brand":"Keychron"}}"#, "\n",
        r#"{"index":{"_id":"4"}}"#, "\n",
        r#"{"title":"Search Algorithms Guide","category":"books","tags":["search","algorithms"],"price":39.0,"stock":20,"in_stock":true,"created_at":"2025-01-20T09:00:00Z","meta":{"brand":"MIT"}}"#, "\n",
        r#"{"index":{"_id":"5"}}"#, "\n",
        r#"{"title":"USB-C Hub","category":"hardware","tags":["usb","hub"],"price":29.5,"stock":15,"in_stock":true,"created_at":"2025-04-05T15:00:00Z","meta":{"brand":"Anker"}}"#, "\n"
    );
    let (status, bulk_resp) = send_ndjson(app, "/products/_bulk", ndjson);
    assert_eq!(status, StatusCode::OK, "bulk failed: {bulk_resp}");
    assert_eq!(bulk_resp["errors"], false);
    assert_eq!(bulk_resp["items"].as_array().unwrap().len(), 5);
}

#[test]
fn test_root_and_index_lifecycle() {
    let app = test_app();

    let (status, info) = send_json(&app, Method::GET, "/", None);
    assert_eq!(status, StatusCode::OK);
    assert_eq!(info["cluster_name"], "sam-cluster");
    assert!(info["version"]["engine"].as_str().unwrap().contains("monoio"));

    let (status, body) = send_json(&app, Method::PUT, "/demo", None);
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    let (status, err) = send_json(&app, Method::PUT, "/demo", None);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "resource_already_exists_exception");

    let (status, err) = send_json(&app, Method::PUT, "/BadUpper", None);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "invalid_index_name_exception");

    let (status, body) = send_json(&app, Method::DELETE, "/demo", None);
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    let (status, err) = send_json(&app, Method::DELETE, "/demo", None);
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["type"], "index_not_found_exception");
}

#[test]
fn test_single_doc_crud_upsert_and_refresh_consistency() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "views": { "type": "long" }
            }
        }
    });
    let (s, _) = send_json(&app, Method::PUT, "/articles", Some(mapping));
    assert_eq!(s, StatusCode::OK);

    let (s, res) = send_json(
        &app,
        Method::PUT,
        "/articles/_doc/1",
        Some(json!({"title": "Hello Tantivy", "views": 10})),
    );
    assert_eq!(s, StatusCode::CREATED);
    assert_eq!(res["result"], "created");

    // Real-time GET sees uncommitted doc immediately
    let (s, doc) = send_json(&app, Method::GET, "/articles/_doc/1", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc["found"], true);
    assert_eq!(doc["_source"]["views"], 10);

    // Searchable write buffer (enabled by default) sees uncommitted doc immediately
    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], "1");
    assert_eq!(sr["hits"]["hits"][0]["_source"]["views"], 10);

    // Explicit refresh commits it cleanly with zero duplicates
    let (s, _) = send_json(&app, Method::POST, "/articles/_refresh", None);
    assert_eq!(s, StatusCode::OK);

    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);

    // Upsert same _id -> overwrites cleanly
    let (s, res) = send_json(
        &app,
        Method::PUT,
        "/articles/_doc/1?refresh=true",
        Some(json!({"title": "Updated Tantivy", "views": 99})),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["result"], "updated");

    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_source"]["title"], "Updated Tantivy");
    assert_eq!(sr["hits"]["hits"][0]["_source"]["views"], 99);

    // Auto-generated ID via POST /_doc
    let (s, auto_res) = send_json(
        &app,
        Method::POST,
        "/articles/_doc?refresh=true",
        Some(json!({"title": "Auto ID doc", "views": 1})),
    );
    assert_eq!(s, StatusCode::CREATED);
    let auto_id = auto_res["_id"].as_str().unwrap().to_string();
    assert!(!auto_id.is_empty());

    let (s, fetched) = send_json(&app, Method::GET, &format!("/articles/_doc/{auto_id}"), None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(fetched["found"], true);

    // Delete doc 1
    let (s, del) = send_json(&app, Method::DELETE, "/articles/_doc/1?refresh=true", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(del["result"], "deleted");

    let (s, missing) = send_json(&app, Method::GET, "/articles/_doc/1", None);
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(missing["found"], false);

    let (s, del2) = send_json(&app, Method::DELETE, "/articles/_doc/1", None);
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(del2["result"], "not_found");

    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], auto_id);
}

#[test]
fn test_query_dsl_all_query_types() {
    let app = test_app();
    setup_products_index(&app);

    let (s, res) = send_json(
        &app,
        Method::GET,
        "/products/_search",
        Some(json!({ "query": { "match_all": {} } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
    assert_eq!(res["hits"]["total"]["relation"], "eq");

    let (s, or_res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "match": { "title": { "query": "rust search", "operator": "or" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(or_res["hits"]["total"]["value"], 3);
    assert_eq!(or_res["hits"]["hits"][0]["_id"], "1");

    let (s, and_res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "match": { "title": { "query": "rust search", "operator": "and" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(and_res["hits"]["total"]["value"], 1);
    assert_eq!(and_res["hits"]["hits"][0]["_id"], "1");

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "in_stock": false } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "3");

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "meta.brand": "Keychron" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "3");

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "terms": { "tags": ["keyboard", "hub"] } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "range": { "price": { "gte": 40.0, "lt": 100.0 } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "range": { "created_at": { "gte": "2025-02-01", "lte": "2025-03-31T23:59:59Z" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": {
                "bool": {
                    "filter": [
                        { "term": { "category": "books" } },
                        { "range": { "stock": { "gte": 5 } } }
                    ],
                    "should": [
                        { "term": { "tags": "rust" } },
                        { "term": { "tags": "search" } }
                    ],
                    "minimum_should_match": 2,
                    "must_not": { "term": { "meta.brand": "NoStarch" } }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "1");

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": {
                "bool": {
                    "should": [
                        { "term": { "tags": "rust" } },
                        { "term": { "tags": "search" } },
                        { "term": { "tags": "systems" } }
                    ],
                    "minimum_should_match": 2
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": {
                "bool": {
                    "must_not": [{ "term": { "category": "books" } }]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "exists": { "field": "notes" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);
}

#[test]
fn test_pagination_sorting_and_source_filtering() {
    let app = test_app();
    setup_products_index(&app);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "from": 1,
            "size": 2,
            "sort": [{ "price": { "order": "desc" } }],
            "_source": { "includes": ["title", "price"], "excludes": [] }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
    let hits = res["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["_id"], "2");
    assert_eq!(hits[1]["_id"], "1");
    assert!(hits[0]["_source"]["title"].is_string());
    assert!(hits[0]["_source"]["price"].is_number());
    assert!(hits[0]["_source"].get("category").is_none());

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "sort": [
                { "category": "asc" },
                { "price": "asc" }
            ],
            "_source": false
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let ids: Vec<&str> = res["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["4", "1", "2", "5", "3"]);
    assert!(res["hits"]["hits"][0].get("_source").is_none());

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "sort": [{ "created_at": "desc" }],
            "_source": ["title"]
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let date_ids: Vec<&str> = res["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(date_ids, vec!["5", "3", "2", "4", "1"]);

    let (s, res) = send_json(&app, Method::GET, "/products/_search", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
}

#[test]
fn test_aggregations_terms_and_metrics() {
    let app = test_app();
    setup_products_index(&app);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "size": 0,
            "aggs": {
                "by_category": {
                    "terms": { "field": "category" },
                    "aggs": {
                        "avg_price": { "avg": { "field": "price" } }
                    }
                },
                "min_price": { "min": { "field": "price" } },
                "max_price": { "max": { "field": "price" } },
                "sum_stock": { "sum": { "field": "stock" } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK, "aggs failed: {res}");
    assert_eq!(res["hits"]["total"]["value"], 5);
    assert_eq!(res["hits"]["hits"].as_array().unwrap().len(), 0);

    let aggs = &res["aggregations"];
    assert_eq!(aggs["min_price"]["value"], 29.5);
    assert_eq!(aggs["max_price"]["value"], 129.99);
    assert_eq!(aggs["sum_stock"]["value"], 50.0);

    let buckets = aggs["by_category"]["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0]["key"], "books");
    assert_eq!(buckets[0]["doc_count"], 3);
    assert_eq!(buckets[1]["key"], "hardware");
    assert_eq!(buckets[1]["doc_count"], 2);
    let books_avg = buckets[0]["avg_price"]["value"].as_f64().unwrap();
    assert!((books_avg - 49.1666666667).abs() < 0.001);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "size": 0,
            "query": { "term": { "in_stock": true } },
            "aggregations": {
                "top_category": {
                    "terms": { "field": "category", "size": 1 }
                },
                "avg_in_stock_price": {
                    "avg": { "field": "price" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 4);
    let top_buckets = res["aggregations"]["top_category"]["buckets"]
        .as_array()
        .unwrap();
    assert_eq!(top_buckets.len(), 1);
    assert_eq!(top_buckets[0]["key"], "books");
    assert_eq!(top_buckets[0]["doc_count"], 3);
}

#[test]
fn test_bulk_create_update_delete_and_ndjson_rules() {
    let app = test_app();
    setup_products_index(&app);

    let (s, err) = send_ndjson(&app, "/products/_bulk", r#"{"delete":{"_id":"1"}}"#);
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    let ndjson = concat!(
        r#"{"create":{"_id":"1"}}"#, "\n",
        r#"{"title":"Duplicate","category":"books","price":1.0,"stock":1,"in_stock":true}"#, "\n",
        r#"{"create":{"_id":"6"}}"#, "\n",
        r#"{"title":"New Monitor","category":"hardware","price":300.0,"stock":3,"in_stock":true}"#, "\n",
        r#"{"update":{"_id":"2"}}"#, "\n",
        r#"{"doc":{"price":45.0}}"#, "\n",
        r#"{"update":{"_id":"999"}}"#, "\n",
        r#"{"doc":{"price":10.0}}"#, "\n",
        r#"{"delete":{"_id":"5"}}"#, "\n"
    );
    let (s, res) = send_ndjson(&app, "/products/_bulk", ndjson);
    assert_eq!(s, StatusCode::OK, "bulk failed: {res}");
    assert_eq!(res["errors"], true);

    let items = res["items"].as_array().unwrap();
    assert_eq!(items.len(), 5);
    assert_eq!(items[0]["create"]["status"], 409);
    assert_eq!(items[1]["create"]["status"], 201);
    assert_eq!(items[2]["update"]["status"], 200);
    assert_eq!(items[3]["update"]["status"], 404);
    assert_eq!(items[4]["delete"]["status"], 200);

    let (s, doc2) = send_json(&app, Method::GET, "/products/_doc/2", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc2["_source"]["title"], "Rust Systems Programming");
    assert_eq!(doc2["_source"]["price"], 45.0);

    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "category": "hardware" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 2);
}

#[test]
fn test_deferred_schema_and_dynamic_modes() {
    let app = test_app();

    let (s, _) = send_json(&app, Method::PUT, "/inferred", None);
    assert_eq!(s, StatusCode::OK);

    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/inferred/_doc/1?refresh=true",
        Some(json!({"name": "Alpha", "count": 42, "active": true})),
    );
    assert_eq!(s, StatusCode::CREATED);

    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/inferred/_doc/2?refresh=true",
        Some(json!({"name": "Beta", "count": 7, "active": false, "extra": "kept_in_source"})),
    );
    assert_eq!(s, StatusCode::CREATED);

    let (s, doc2) = send_json(&app, Method::GET, "/inferred/_doc/2", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc2["_source"]["extra"], "kept_in_source");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/inferred/_search",
        Some(json!({ "query": { "term": { "extra": "kept_in_source" } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/inferred/_search",
        Some(json!({ "query": { "term": { "name.keyword": "Alpha" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);

    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/strict_idx",
        Some(json!({
            "mappings": {
                "dynamic": "strict",
                "properties": {
                    "code": { "type": "keyword" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);

    let (s, err) = send_json(
        &app,
        Method::PUT,
        "/strict_idx/_doc/1",
        Some(json!({ "code": "OK", "unexpected": 123 })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "strict_dynamic_mapping_exception");
}

#[test]
fn test_invalid_dsl_returns_400_elasticsearch_errors() {
    let app = test_app();
    setup_products_index(&app);

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "fuzzy": { "title": "rust" } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["status"], 400);
    assert_eq!(err["error"]["type"], "parsing_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "script_fields": { "doubled": { "script": "doc['price'].value * 2" } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "unknown_param": {} })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "sort": [{ "title": "asc" }] })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "range": { "title": { "gte": "a" } } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "aggs": { "p": { "percentiles": { "field": "price" } } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "aggs": { "t": { "terms": { "field": "title" } } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    let (s, err) = send_json(&app, Method::POST, "/does_not_exist/_search", Some(json!({})));
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["type"], "index_not_found_exception");
}

#[test]
fn test_concurrent_reads_and_writes() {
    let app = test_app();

    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/concurrent",
        Some(json!({
            "mappings": {
                "properties": {
                    "n": { "type": "long" },
                    "label": { "type": "keyword" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);

    let mut handles = Vec::new();
    for i in 0..20 {
        let app_c = Arc::clone(&app);
        handles.push(thread::spawn(move || {
            let (st, _) = send_json(
                &app_c,
                Method::PUT,
                &format!("/concurrent/_doc/{i}"),
                Some(json!({ "n": i, "label": "batch" })),
            );
            assert!(st == StatusCode::CREATED || st == StatusCode::OK);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let (s, _) = send_json(&app, Method::POST, "/concurrent/_refresh", None);
    assert_eq!(s, StatusCode::OK);

    let mut read_handles = Vec::new();
    for _ in 0..10 {
        let app_c = Arc::clone(&app);
        read_handles.push(thread::spawn(move || {
            let (st, res) = send_json(
                &app_c,
                Method::POST,
                "/concurrent/_search",
                Some(json!({ "query": { "term": { "label": "batch" } } })),
            );
            assert_eq!(st, StatusCode::OK);
            assert_eq!(res["hits"]["total"]["value"], 20);
        }));
    }
    for h in read_handles {
        h.join().unwrap();
    }
}

#[test]
fn test_kibana_oss_compatibility_and_pretty_json() {
    let app = test_app();
    setup_products_index(&app);

    let (s, root) = send_json(&app, Method::GET, "/", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(root["version"]["number"], "7.10.2");
    assert_eq!(root["version"]["build_flavor"], "oss");

    let (s, nodes) = send_json(&app, Method::GET, "/_nodes/_local", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(nodes["_nodes"]["successful"], 1);

    let (s, health) = send_json(&app, Method::GET, "/_cluster/health", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(health["status"], "green");

    let kibana_mapping = json!({
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "type": { "type": "keyword" },
                "updated_at": { "type": "date" },
                "migrationVersion": { "dynamic": true, "properties": {} },
                "config": {
                    "dynamic": true,
                    "properties": { "buildNum": { "type": "keyword" } }
                },
                "index-pattern": {
                    "dynamic": false,
                    "properties": { "title": { "type": "text" } }
                },
                "references": {
                    "type": "nested",
                    "properties": {
                        "name": { "type": "keyword" },
                        "type": { "type": "keyword" },
                        "id": { "type": "keyword" }
                    }
                }
            }
        }
    });
    let (s, _) = send_json(&app, Method::PUT, "/.kibana_1", Some(kibana_mapping));
    assert_eq!(s, StatusCode::OK);

    let (s, _) = send_json(
        &app,
        Method::POST,
        "/_aliases",
        Some(json!({ "actions": [{ "add": { "index": ".kibana_1", "alias": ".kibana" } }] })),
    );
    assert_eq!(s, StatusCode::OK);

    // Create with URL-encoded id `config%3A7.10.2`
    let (s, created) = send_json(
        &app,
        Method::PUT,
        "/.kibana/_create/config%3A7.10.2?refresh=true",
        Some(json!({
            "type": "config",
            "updated_at": "2025-01-01T00:00:00Z",
            "migrationVersion": { "config": "7.10.0" },
            "config": { "buildNum": "36089", "theme:darkMode": true },
            "references": [{ "name": "ref1", "type": "index-pattern", "id": "pat-1" }]
        })),
    );
    assert_eq!(s, StatusCode::CREATED, "kibana create failed: {created}");
    assert_eq!(created["_id"], "config:7.10.2");
    assert_eq!(created["_index"], ".kibana_1");

    // Partial update with `_source_includes` returns `get._source`
    let (s, updated) = send_json(
        &app,
        Method::POST,
        "/.kibana/_update/config%3A7.10.2?_source_includes=namespace,namespaces,originId&refresh=true",
        Some(json!({ "doc": { "config": { "defaultIndex": "products" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(updated["get"]["found"], true);
    assert_eq!(updated["get"]["_source"]["config"]["defaultIndex"], "products");

    let (s, nested_res) = send_json(
        &app,
        Method::POST,
        "/.kibana/_search?rest_total_hits_as_int=true",
        Some(json!({
            "seq_no_primary_term": true,
            "query": {
                "nested": {
                    "path": "references",
                    "query": { "term": { "references.id": "pat-1" } }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(nested_res["hits"]["total"], 1);
    assert!(nested_res["hits"]["hits"][0]["_seq_no"].is_number());

    let (s, caps) = send_json(&app, Method::GET, "/products/_field_caps?fields=*", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(caps["fields"]["price"]["double"]["aggregatable"], true);
    assert_eq!(caps["fields"]["title"]["text"]["aggregatable"], false);
    assert_eq!(caps["fields"]["created_at"]["date"]["searchable"], true);

    let msearch_body = concat!(
        r#"{"index":"products"}"#, "\n",
        r#"{"size":5,"script_fields":{},"docvalue_fields":[{"field":"created_at","format":"date_time"}],"sort":[{"created_at":{"order":"desc","unmapped_type":"boolean"}}],"aggs":{"2":{"date_histogram":{"field":"created_at","calendar_interval":"1M","time_zone":"UTC","min_doc_count":1}}}}"#, "\n"
    );
    let (s, mres) = send_ndjson(&app, "/_msearch", msearch_body);
    assert_eq!(s, StatusCode::OK, "msearch failed: {mres}");
    assert_eq!(mres["responses"][0]["hits"]["total"]["value"], 5);
    assert!(mres["responses"][0]["hits"]["hits"][0]["fields"]["created_at"].is_array());

    let (s, mget_res) = send_json(
        &app,
        Method::POST,
        "/_mget",
        Some(json!({ "docs": [{ "_index": ".kibana", "_id": "config:7.10.2" }] })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(mget_res["docs"][0]["found"], true);

    // Pretty JSON by default, compact when `?pretty=false`
    let pretty_resp = app.dispatch(Method::GET, "/", &[]);
    let pretty_str = String::from_utf8(pretty_resp.body).unwrap();
    assert!(pretty_str.contains("\n  \"name\":"));
    assert!(pretty_str.ends_with('\n'));

    let compact_resp = app.dispatch(Method::GET, "/?pretty=false", &[]);
    let compact_str = String::from_utf8(compact_resp.body).unwrap();
    assert!(!compact_str.contains('\n'));
}

#[test]
fn test_source_disabled_index() {
    let app = test_app();

    let mapping = json!({
        "mappings": {
            "_source": { "enabled": false },
            "properties": {
                "title": { "type": "text" },
                "category": { "type": "keyword" },
                "price": { "type": "double" }
            }
        }
    });
    let (s, _) = send_json(&app, Method::PUT, "/nosrc", Some(mapping));
    assert_eq!(s, StatusCode::OK);

    // Mapping reflection reports `_source.enabled = false`
    let (s, m) = send_json(&app, Method::GET, "/nosrc/_mapping", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(m["nosrc"]["mappings"]["_source"]["enabled"], false);

    // Ingest via single PUT + bulk
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/nosrc/_doc/1?refresh=true",
        Some(json!({ "title": "Fast Rust Search", "category": "books", "price": 40.0 })),
    );
    assert_eq!(s, StatusCode::CREATED);

    let ndjson = concat!(
        r#"{"index":{"_id":"2"}}"#, "\n",
        r#"{"title":"Rust Engine Design","category":"books","price":60.0}"#, "\n",
        r#"{"index":{"_id":"3"}}"#, "\n",
        r#"{"title":"Keyboard","category":"hardware","price":120.0}"#, "\n"
    );
    let (s, bulk_res) = send_ndjson(&app, "/nosrc/_bulk", ndjson);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(bulk_res["errors"], false);

    // GET _doc finds doc, omits `_source`
    let (s, doc1) = send_json(&app, Method::GET, "/nosrc/_doc/1", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc1["found"], true);
    assert!(doc1.get("_source").is_none());

    // HEAD _doc returns 200
    let head = app.dispatch(Method::HEAD, "/nosrc/_doc/1", &[]);
    assert_eq!(head.status, StatusCode::OK);

    // Partial update is rejected cleanly when `_source` is disabled
    let (s, upd_err) = send_json(
        &app,
        Method::POST,
        "/nosrc/_update/1",
        Some(json!({ "doc": { "price": 50.0 } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(upd_err["error"]["type"], "illegal_argument_exception");

    // Search + sort + aggs work on compact (zero-Value) and pretty paths without `_source`
    for uri in ["/nosrc/_search?pretty=false", "/nosrc/_search"] {
        let (s, sr) = send_json(
            &app,
            Method::POST,
            uri,
            Some(json!({
                "query": { "match": { "title": "rust" } },
                "sort": [{ "price": "desc" }],
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            })),
        );
        assert_eq!(s, StatusCode::OK);
        assert_eq!(sr["hits"]["total"]["value"], 2);
        let hits = sr["hits"]["hits"].as_array().unwrap();
        assert_eq!(hits[0]["_id"], "2");
        assert_eq!(hits[1]["_id"], "1");
        assert!(hits[0].get("_source").is_none());
        assert_eq!(sr["aggregations"]["avg_price"]["value"], 50.0);
    }
}

#[test]
fn test_forcemerge_compacts_segments() {
    let app = test_app();
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/segs",
        Some(json!({
            "mappings": {
                "properties": {
                    "v": { "type": "long" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);

    // Commit 4 separate batches so Tantivy creates multiple segments
    for batch in 0..4 {
        let mut ndjson = String::new();
        for i in 0..10 {
            let id = batch * 10 + i;
            ndjson.push_str(&format!("{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"v\":{id}}}\n"));
        }
        let (st, res) = send_ndjson(&app, "/segs/_bulk", &ndjson);
        assert_eq!(st, StatusCode::OK);
        assert_eq!(res["errors"], false);
    }

    let rt = app
        .engine()
        .get_index("segs")
        .unwrap()
        .runtime_if_ready()
        .unwrap()
        .unwrap();
    assert!(rt.num_segments() >= 2, "expected multiple segments before forcemerge");

    // Invalid max_num_segments=0 -> 400
    let (s, err) = send_json(&app, Method::POST, "/segs/_forcemerge?max_num_segments=0", None);
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // Force merge down to 1 segment
    let (s, fm) = send_json(&app, Method::POST, "/segs/_forcemerge?max_num_segments=1", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(fm["_shards"]["successful"], 1);
    assert_eq!(rt.num_segments(), 1);
    assert_eq!(rt.num_docs(), 40);

    // Global /_forcemerge also succeeds
    let (s, fm_all) = send_json(&app, Method::POST, "/_forcemerge", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(fm_all["_shards"]["successful"], 1);
}

#[test]
fn test_query_cache_invalidation_and_fast_json_serializer() {
    let app = test_app();
    setup_products_index(&app);

    let query_body = json!({
        "query": {
            "bool": {
                "must": [{ "match": { "title": "rust" } }],
                "filter": [{ "range": { "price": { "gte": 40.0 } } }]
            }
        },
        "sort": [{ "price": "desc" }],
        "aggs": {
            "avg_price": { "avg": { "field": "price" } }
        }
    });

    // First compact search -> cache miss, zero-Value serializer path
    let (s1, r1) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(query_body.clone()),
    );
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(r1["hits"]["total"]["value"], 2);
    assert_eq!(r1["hits"]["hits"][0]["_id"], "2");
    assert_eq!(r1["hits"]["hits"][0]["_source"]["title"], "Rust Systems Programming");
    assert_eq!(r1["hits"]["hits"][0]["sort"][0], 59.0);
    assert!((r1["aggregations"]["avg_price"]["value"].as_f64().unwrap() - 54.25).abs() < 0.001);
    assert_eq!(app.engine().query_cache.misses(), 1);
    assert_eq!(app.engine().query_cache.hits(), 0);

    // Second identical search -> cache hit!
    let (s2, r2) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(query_body.clone()),
    );
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(r2["hits"]["total"]["value"], 2);
    assert_eq!(app.engine().query_cache.hits(), 1);

    // Mutate + refresh -> bumps reader_generation -> immediate invalidation!
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/products/_doc/10?refresh=true",
        Some(json!({
            "title": "Rust Async Internals",
            "category": "books",
            "tags": ["rust"],
            "price": 75.0,
            "stock": 4,
            "in_stock": true,
            "created_at": "2025-05-01T00:00:00Z"
        })),
    );
    assert_eq!(s, StatusCode::CREATED);

    let (s3, r3) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(query_body),
    );
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(r3["hits"]["total"]["value"], 3);
    assert_eq!(r3["hits"]["hits"][0]["_id"], "10");
    assert_eq!(app.engine().query_cache.misses(), 2);

    // Compact `rest_total_hits_as_int=true` works without serde_json::Value roundtrip
    let (s4, r4) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false&rest_total_hits_as_int=true",
        Some(json!({ "size": 1 })),
    );
    assert_eq!(s4, StatusCode::OK);
    assert_eq!(r4["hits"]["total"], 6);

    // Relative date math (`now`) bypasses cache
    let misses_before = app.engine().query_cache.misses();
    let hits_before = app.engine().query_cache.hits();
    let (s5, _) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({ "query": { "range": { "created_at": { "lte": "now" } } } })),
    );
    assert_eq!(s5, StatusCode::OK);
    assert_eq!(app.engine().query_cache.misses(), misses_before);
    assert_eq!(app.engine().query_cache.hits(), hits_before);
}

#[test]
fn test_http_gzip_and_zstd_compression_helpers() {
    use sam_engine::api::compression::{
        compress_body, decompress_body, negotiate_accept_encoding, parse_content_encoding,
        RequestEncoding, ResponseEncoding,
    };
    use sam_engine::api::http::ApiResponse;

    assert_eq!(parse_content_encoding("gzip"), RequestEncoding::Gzip);
    assert_eq!(parse_content_encoding("zstd"), RequestEncoding::Zstd);
    assert_eq!(parse_content_encoding("identity"), RequestEncoding::Identity);
    assert_eq!(parse_content_encoding("br"), RequestEncoding::Unsupported);

    assert_eq!(
        negotiate_accept_encoding("gzip, deflate, zstd"),
        ResponseEncoding::Zstd
    );
    assert_eq!(
        negotiate_accept_encoding("gzip, zstd;q=0"),
        ResponseEncoding::Gzip
    );
    assert_eq!(
        negotiate_accept_encoding("gzip;q=0, zstd;q=0"),
        ResponseEncoding::Identity
    );

    let payload = br#"{"title":"repeated compressible json payload for search engine tests"} "#
        .repeat(30);

    // Zstd roundtrip
    let (enc, zstd_bytes) = compress_body(ResponseEncoding::Zstd, &payload).unwrap();
    assert_eq!(enc, "zstd");
    assert!(zstd_bytes.len() < payload.len() / 3);
    let restored = decompress_body(RequestEncoding::Zstd, &zstd_bytes, 1024 * 1024).unwrap();
    assert_eq!(restored, payload);

    // Gzip roundtrip
    let (enc, gz_bytes) = compress_body(ResponseEncoding::Gzip, &payload).unwrap();
    assert_eq!(enc, "gzip");
    assert!(gz_bytes.len() < payload.len() / 3);
    let restored_gz = decompress_body(RequestEncoding::Gzip, &gz_bytes, 1024 * 1024).unwrap();
    assert_eq!(restored_gz, payload);

    // Decompression bomb cap triggers 413
    let too_large = decompress_body(RequestEncoding::Gzip, &gz_bytes, 100);
    assert_eq!(too_large, Err(StatusCode::PAYLOAD_TOO_LARGE));

    // Corrupt compressed bytes trigger 400
    assert_eq!(
        decompress_body(RequestEncoding::Zstd, b"not valid zstd", 1024),
        Err(StatusCode::BAD_REQUEST)
    );

    // Encoded HTTP/1.1 frame emits content-encoding + vary
    let mut resp = ApiResponse::raw_json(StatusCode::OK, zstd_bytes);
    resp.content_encoding = Some("zstd");
    let wire = resp.encode_http1(true, false);
    let header_str = String::from_utf8_lossy(&wire[..180]);
    assert!(header_str.contains("content-encoding: zstd\r\n"));
    assert!(header_str.contains("vary: accept-encoding\r\n"));
}

#[test]
fn test_auth_api_key_and_basic_and_metrics_public() {
    use base64::engine::general_purpose::STANDARD as BASE64;
    use base64::Engine as _;
    use sam_engine::api::auth::AuthConfig;
    use sam_engine::api::http::RequestHeaders;

    let engine = Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        ..EngineConfig::default()
    });
    let auth = AuthConfig::with_api_keys(&["key-alpha", "key-beta"]);
    let app = ApiRouter::with_auth(engine, auth);

    // No credentials -> 401 with WWW-Authenticate
    let r = app.dispatch(Method::GET, "/", &[]);
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    assert!(r.www_authenticate.is_some());
    let body: Value = serde_json::from_slice(&r.body).unwrap();
    assert_eq!(body["error"]["type"], "security_exception");

    // Wrong key -> 401
    let r = app.dispatch_with_headers(
        Method::GET,
        "/",
        &[],
        RequestHeaders {
            authorization: Some("ApiKey wrong-key"),
            x_api_key: None,
        },
    );
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);

    // Valid ApiKey / Bearer / X-API-Key -> 200
    for hdrs in [
        RequestHeaders {
            authorization: Some("ApiKey key-alpha"),
            x_api_key: None,
        },
        RequestHeaders {
            authorization: Some("Bearer key-beta"),
            x_api_key: None,
        },
        RequestHeaders {
            authorization: None,
            x_api_key: Some("key-alpha"),
        },
    ] {
        let ok = app.dispatch_with_headers(Method::GET, "/", &[], hdrs);
        assert_eq!(ok.status, StatusCode::OK);
    }

    // Basic auth with public /_metrics
    let engine2 = Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        ..EngineConfig::default()
    });
    let basic_auth = AuthConfig::with_basic_auth(&["admin:s3cr3t"]).with_metrics_public(true);
    let app2 = ApiRouter::with_auth(engine2, basic_auth);

    assert_eq!(
        app2.dispatch(Method::GET, "/", &[]).status,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        app2.dispatch(Method::GET, "/_metrics", &[]).status,
        StatusCode::OK
    );

    let basic_hdr = format!("Basic {}", BASE64.encode("admin:s3cr3t"));
    let ok = app2.dispatch_with_headers(
        Method::GET,
        "/",
        &[],
        RequestHeaders {
            authorization: Some(&basic_hdr),
            x_api_key: None,
        },
    );
    assert_eq!(ok.status, StatusCode::OK);
}

#[test]
fn test_prometheus_metrics_endpoint() {
    let app = test_app();
    setup_products_index(&app);

    let (s, _) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({ "query": { "match_all": {} } })),
    );
    assert_eq!(s, StatusCode::OK);
    let (s, _) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({ "query": { "match_all": {} } })),
    );
    assert_eq!(s, StatusCode::OK);

    let resp = app.dispatch(Method::GET, "/_metrics", &[]);
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.content_type, "text/plain; version=0.0.4; charset=utf-8");

    let text = String::from_utf8(resp.body).unwrap();
    assert!(text.contains("sam_process_uptime_seconds "));
    assert!(text.contains("sam_process_resident_memory_bytes "));
    assert!(text.contains("sam_http_requests_total{route=\"search\",status=\"2xx\"} 2"));
    assert!(text.contains("sam_http_request_duration_seconds_bucket{le=\"+Inf\"}"));
    assert!(text.contains("sam_query_cache_hits_total 1"));
    assert!(text.contains("sam_query_cache_misses_total 1"));
    assert!(text.contains("sam_indices_total 1"));
    assert!(text.contains("sam_index_docs_total{index=\"products\"} 5"));
    assert!(text.contains("sam_index_segments_total{index=\"products\"} "));
}

#[test]
fn test_dense_vector_knn_filtered_and_hybrid_rrf() {
    let app = test_app();

    // Create index with dense_vector (cosine) + l2 vector + lexical/filter fields
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "category": { "type": "keyword" },
                "price": { "type": "double" },
                "embedding": {
                    "type": "dense_vector",
                    "dims": 4,
                    "similarity": "cosine",
                    "index_options": { "m": 16, "ef_construction": 64 }
                },
                "coords": {
                    "type": "dense_vector",
                    "dims": 2,
                    "similarity": "l2_norm"
                }
            }
        }
    });
    let (s, _) = send_json(&app, Method::PUT, "/vec_items", Some(mapping));
    assert_eq!(s, StatusCode::OK);

    // Mapping reflection includes dense_vector metadata
    let (s, m) = send_json(&app, Method::GET, "/vec_items/_mapping", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(m["vec_items"]["mappings"]["properties"]["embedding"]["type"], "dense_vector");
    assert_eq!(m["vec_items"]["mappings"]["properties"]["embedding"]["dims"], 4);
    assert_eq!(m["vec_items"]["mappings"]["properties"]["embedding"]["similarity"], "cosine");

    // Dimension mismatch returns explicit 400 mapper_parsing_exception
    let (s, err) = send_json(
        &app,
        Method::PUT,
        "/vec_items/_doc/bad1",
        Some(json!({ "title": "Bad dim", "embedding": [1.0, 2.0] })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "mapper_parsing_exception");

    // Bulk load docs with embeddings
    let ndjson = concat!(
        r#"{"index":{"_id":"1"}}"#, "\n",
        r#"{"title":"Rust Search Engine","category":"books","price":45.0,"embedding":[1.0,0.0,0.0,0.0],"coords":[0.0,0.0]}"#, "\n",
        r#"{"index":{"_id":"2"}}"#, "\n",
        r#"{"title":"Vector Database Guide","category":"books","price":60.0,"embedding":[0.9,0.4,0.0,0.0],"coords":[1.0,0.0]}"#, "\n",
        r#"{"index":{"_id":"3"}}"#, "\n",
        r#"{"title":"Wireless Noise Cancelling Headphones","category":"audio","price":250.0,"embedding":[0.0,1.0,0.0,0.0],"coords":[10.0,10.0]}"#, "\n",
        r#"{"index":{"_id":"4"}}"#, "\n",
        r#"{"title":"Rust Async Audio DSP","category":"audio","price":120.0,"embedding":[0.85,0.5,0.0,0.0],"coords":[2.0,1.0]}"#, "\n"
    );
    let (s, bulk_res) = send_ndjson(&app, "/vec_items/_bulk", ndjson);
    assert_eq!(s, StatusCode::OK, "bulk failed: {bulk_res}");
    assert_eq!(bulk_res["errors"], false);

    // 1. Standalone kNN cosine search (both pretty and compact)
    for uri in ["/vec_items/_search", "/vec_items/_search?pretty=false"] {
        let (s, res) = send_json(
            &app,
            Method::POST,
            uri,
            Some(json!({
                "size": 3,
                "knn": {
                    "field": "embedding",
                    "query_vector": [1.0, 0.0, 0.0, 0.0],
                    "k": 3,
                    "num_candidates": 10
                }
            })),
        );
        assert_eq!(s, StatusCode::OK, "knn failed: {res}");
        let hits = res["hits"]["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0]["_id"], "1");
        assert!((hits[0]["_score"].as_f64().unwrap() - 1.0).abs() < 1e-4);
        assert_eq!(hits[1]["_id"], "2");
        assert_eq!(hits[2]["_id"], "4");
    }

    // 2. Pre-filtered kNN (`category: "audio"`) + aggregation over kNN hits
    let (s, filtered) = send_json(
        &app,
        Method::POST,
        "/vec_items/_search",
        Some(json!({
            "size": 5,
            "knn": {
                "field": "embedding",
                "query_vector": [1.0, 0.0, 0.0, 0.0],
                "k": 5,
                "num_candidates": 10,
                "filter": { "term": { "category": "audio" } }
            },
            "aggs": {
                "avg_price": { "avg": { "field": "price" } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let fhits = filtered["hits"]["hits"].as_array().unwrap();
    assert_eq!(fhits.len(), 2);
    assert_eq!(fhits[0]["_id"], "4");
    assert_eq!(fhits[1]["_id"], "3");
    assert_eq!(filtered["aggregations"]["avg_price"]["value"], 185.0);

    // 3. L2 norm kNN search
    let (s, l2_res) = send_json(
        &app,
        Method::POST,
        "/vec_items/_search",
        Some(json!({
            "size": 2,
            "knn": {
                "field": "coords",
                "query_vector": [1.1, 0.1],
                "k": 2
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(l2_res["hits"]["hits"][0]["_id"], "2");
    assert_eq!(l2_res["hits"]["hits"][1]["_id"], "1");

    // 4. Hybrid Search (BM25 + kNN) with Reciprocal Rank Fusion (RRF)
    let (s, rrf_res) = send_json(
        &app,
        Method::POST,
        "/vec_items/_search",
        Some(json!({
            "size": 4,
            "query": { "match": { "title": "rust" } },
            "knn": {
                "field": "embedding",
                "query_vector": [0.85, 0.5, 0.0, 0.0],
                "k": 4,
                "num_candidates": 10
            },
            "rank": {
                "rrf": { "window_size": 10, "rank_constant": 60 }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK, "rrf failed: {rrf_res}");
    let rhits = rrf_res["hits"]["hits"].as_array().unwrap();
    assert_eq!(rhits.len(), 4);
    // Doc 4 matches BOTH "rust" in BM25 AND is rank #1 in kNN -> must be top RRF hit!
    assert_eq!(rhits[0]["_id"], "4");

    // 5. Upsert & Delete keep vector index consistent
    let (s, _) = send_json(
        &app,
        Method::DELETE,
        "/vec_items/_doc/1?refresh=true",
        None,
    );
    assert_eq!(s, StatusCode::OK);

    let (s, after_del) = send_json(
        &app,
        Method::POST,
        "/vec_items/_search",
        Some(json!({
            "size": 2,
            "knn": {
                "field": "embedding",
                "query_vector": [1.0, 0.0, 0.0, 0.0],
                "k": 2
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(after_del["hits"]["hits"][0]["_id"], "2");

    // 6. Querying non-vector field with knn returns 400
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/vec_items/_search",
        Some(json!({
            "knn": {
                "field": "title",
                "query_vector": [1.0, 0.0, 0.0, 0.0],
                "k": 2
            }
        })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
}

#[test]
fn test_segment_filter_cache_reuse_and_delete_safety() {
    let engine = Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        query_cache_max_entries: 0, // disable top-level response cache to exercise segment filter cache
        ..EngineConfig::default()
    });
    let app = ApiRouter::new(engine);
    setup_products_index(&app);

    // First query populates segment filter cache for `category=books AND price>=30`
    let (s, r1) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({
            "query": {
                "bool": {
                    "must": [{ "match": { "title": "rust" } }],
                    "filter": [
                        { "term": { "category": "books" } },
                        { "range": { "price": { "gte": 30.0 } } }
                    ]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r1["hits"]["total"]["value"], 2);

    let rt = app
        .engine()
        .get_index("products")
        .unwrap()
        .runtime_if_ready()
        .unwrap()
        .unwrap();
    assert!(rt.filter_cache.misses() >= 1);
    let hits_before = rt.filter_cache.hits();

    // Second query has a DIFFERENT `must` clause ("algorithms") but the SAME `filter` -> MUST hit segment filter cache!
    let (s, r2) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({
            "query": {
                "bool": {
                    "must": [{ "match": { "title": "algorithms" } }],
                    "filter": [
                        { "term": { "category": "books" } },
                        { "range": { "price": { "gte": 30.0 } } }
                    ]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r2["hits"]["total"]["value"], 1);
    assert_eq!(r2["hits"]["hits"][0]["_id"], "4");
    assert!(rt.filter_cache.hits() > hits_before);

    // Delete doc 4 + refresh -> alive_bitset excludes deleted doc even when segment filter bitset is cached!
    let (s, _) = send_json(&app, Method::DELETE, "/products/_doc/4?refresh=true", None);
    assert_eq!(s, StatusCode::OK);

    let (s, r3) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({
            "query": {
                "bool": {
                    "must": [{ "match": { "title": "algorithms" } }],
                    "filter": [
                        { "term": { "category": "books" } },
                        { "range": { "price": { "gte": 30.0 } } }
                    ]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r3["hits"]["total"]["value"], 0);
}

#[test]
fn test_searchable_write_buffer_realtime_consistency() {
    let app = test_app();
    setup_products_index(&app); // 5 committed docs (ids 1..=5)

    // 1. Uncommitted insert (NO refresh) -> immediately visible in _search, _count, sort, aggs
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/products/_doc/6",
        Some(json!({
            "title": "Realtime Rust Buffer",
            "category": "books",
            "price": 150.0,
            "stock": 5,
            "in_stock": true,
            "created_at": "2025-06-01T00:00:00Z"
        })),
    );
    assert_eq!(s, StatusCode::CREATED);

    // Compact JSON path (?pretty=false) also sees the write buffer immediately
    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search?pretty=false",
        Some(json!({
            "query": {
                "bool": {
                    "must": [{ "match": { "title": "realtime buffer" } }],
                    "filter": [
                        { "term": { "category": "books" } },
                        { "range": { "price": { "gte": 100.0 } } }
                    ]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], "6");
    assert_eq!(sr["hits"]["hits"][0]["_source"]["price"], 150.0);

    // _count includes uncommitted insert
    let (s, cnt) = send_json(
        &app,
        Method::POST,
        "/products/_count",
        Some(json!({ "query": { "term": { "category": "books" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(cnt["count"], 4); // 3 committed books + doc 6

    // Sort desc by price puts uncommitted doc 6 (150.0) at rank 0 ahead of committed docs
    let (s, sorted) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "size": 3,
            "sort": [{ "price": "desc" }]
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sorted["hits"]["total"]["value"], 6);
    assert_eq!(sorted["hits"]["hits"][0]["_id"], "6");
    assert_eq!(sorted["hits"]["hits"][0]["sort"][0], 150.0);

    // Aggregations merge committed + uncommitted (min, max, sum, exact weighted avg, terms)
    let (s, agg_res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "size": 0,
            "query": { "term": { "category": "books" } },
            "aggs": {
                "max_price": { "max": { "field": "price" } },
                "sum_price": { "sum": { "field": "price" } },
                "avg_price": { "avg": { "field": "price" } },
                "by_cat": {
                    "terms": { "field": "category" },
                    "aggs": { "avg_p": { "avg": { "field": "price" } } }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(agg_res["hits"]["total"]["value"], 4);
    assert_eq!(agg_res["aggregations"]["max_price"]["value"], 150.0);
    // Committed books prices: 49.5 + 59.0 + 39.0 = 147.5; + 150.0 = 297.5; avg = 74.375
    let sum_val = agg_res["aggregations"]["sum_price"]["value"].as_f64().unwrap();
    let avg_val = agg_res["aggregations"]["avg_price"]["value"].as_f64().unwrap();
    assert!((sum_val - 297.5).abs() < 1e-6);
    assert!((avg_val - 74.375).abs() < 1e-6);
    let bucket = &agg_res["aggregations"]["by_cat"]["buckets"][0];
    assert_eq!(bucket["key"], "books");
    assert_eq!(bucket["doc_count"], 4);
    assert!((bucket["avg_p"]["value"].as_f64().unwrap() - 74.375).abs() < 1e-6);

    // 2. Uncommitted upsert shadowing a committed doc (doc 1): zero duplicates, sees new price!
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/products/_doc/1",
        Some(json!({
            "title": "Rust Search Engine Rewritten",
            "category": "books",
            "price": 500.0,
            "stock": 1,
            "in_stock": true,
            "created_at": "2025-01-10T10:00:00Z"
        })),
    );
    assert_eq!(s, StatusCode::OK);

    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "match": { "title": "rewritten" } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], "1");
    assert_eq!(sr["hits"]["hits"][0]["_source"]["price"], 500.0);

    // Total docs still 6 (doc 1 was shadowed, not duplicated)
    let (s, cnt) = send_json(&app, Method::POST, "/products/_count", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(cnt["count"], 6);

    // 3. Uncommitted DELETE hides a committed doc (doc 2) immediately before _refresh
    let (s, _) = send_json(&app, Method::DELETE, "/products/_doc/2", None);
    assert_eq!(s, StatusCode::OK);

    let (s, cnt) = send_json(&app, Method::POST, "/products/_count", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(cnt["count"], 5);

    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "ids": { "values": ["2"] } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 0);

    // 4. Uncommitted _bulk?refresh=false batch is immediately searchable
    let ndjson = concat!(
        "{\"index\":{\"_id\":\"7\"}}\n",
        "{\"title\":\"Bulk Buffered Item\",\"category\":\"gadgets\",\"price\":25.0,\"stock\":3,\"in_stock\":true,\"created_at\":\"2025-07-01\"}\n"
    );
    let r = app.dispatch(Method::POST, "/products/_bulk?refresh=false", ndjson.as_bytes());
    assert_eq!(r.status, StatusCode::OK);

    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "category": "gadgets" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], "7");

    // 5. After _refresh, counts and results match identically (dirty resets to false)
    let (s, _) = send_json(&app, Method::POST, "/products/_refresh", None);
    assert_eq!(s, StatusCode::OK);

    let (s, cnt) = send_json(&app, Method::POST, "/products/_count", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(cnt["count"], 6); // 5 original + 6 + 7 - deleted 2

    // 6. Uncommitted dense_vector doc is immediately searchable in filtered kNN + hybrid RRF
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/rt_vec",
        Some(json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "tag": { "type": "keyword" },
                    "vec": { "type": "dense_vector", "dims": 3, "similarity": "cosine" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);

    // Insert uncommitted vector doc (no refresh)
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/rt_vec/_doc/v1",
        Some(json!({
            "title": "live vector doc",
            "tag": "fresh",
            "vec": [1.0, 0.0, 0.0]
        })),
    );
    assert_eq!(s, StatusCode::CREATED);

    let (s, knn_res) = send_json(
        &app,
        Method::POST,
        "/rt_vec/_search",
        Some(json!({
            "knn": {
                "field": "vec",
                "query_vector": [1.0, 0.0, 0.0],
                "k": 5,
                "num_candidates": 10,
                "filter": { "term": { "tag": "fresh" } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(knn_res["hits"]["total"]["value"], 1);
    assert_eq!(knn_res["hits"]["hits"][0]["_id"], "v1");

    // 7. Disabling searchable_write_buffer restores classic NRT behavior (0 hits before refresh)
    let classic_engine = Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        searchable_write_buffer: false,
        ..EngineConfig::default()
    });
    let classic_app = ApiRouter::new(classic_engine);
    let (s, _) = send_json(
        &classic_app,
        Method::PUT,
        "/classic",
        Some(json!({ "mappings": { "properties": { "title": { "type": "text" } } } })),
    );
    assert_eq!(s, StatusCode::OK);
    let (s, _) = send_json(
        &classic_app,
        Method::PUT,
        "/classic/_doc/1",
        Some(json!({ "title": "pending" })),
    );
    assert_eq!(s, StatusCode::CREATED);
    let (s, sr) = send_json(&classic_app, Method::POST, "/classic/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 0);
}
