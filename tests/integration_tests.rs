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
            ..RequestHeaders::default()
        },
    );
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);

    // Valid ApiKey / Bearer / X-API-Key -> 200
    for hdrs in [
        RequestHeaders {
            authorization: Some("ApiKey key-alpha"),
            ..RequestHeaders::default()
        },
        RequestHeaders {
            authorization: Some("Bearer key-beta"),
            ..RequestHeaders::default()
        },
        RequestHeaders {
            x_api_key: Some("key-alpha"),
            ..RequestHeaders::default()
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
            ..RequestHeaders::default()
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

fn spawn_wire_test_server(router: Arc<ApiRouter>) -> std::net::SocketAddr {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = std_listener.local_addr().unwrap();
    std_listener.set_nonblocking(true).unwrap();

    thread::spawn(move || {
        let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .unwrap();
        rt.block_on(async move {
            let listener = monoio::net::TcpListener::from_std(std_listener).unwrap();
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let _ = stream.set_nodelay(true);
                        let r = Arc::clone(&router);
                        monoio::spawn(async move {
                            sam_engine::api::server::handle_connection(stream, r).await;
                        });
                    }
                    Err(_) => break,
                }
            }
        });
    });

    addr
}

fn read_http_response(stream: &mut std::net::TcpStream) -> (u16, String, Vec<u8>) {
    use std::io::Read;
    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP response headers");
        raw.extend_from_slice(&tmp[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let hdr_str = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let status: u16 = hdr_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let cl: usize = hdr_str
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while raw.len() < header_end + cl {
        let n = stream.read(&mut tmp).unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP response body");
        raw.extend_from_slice(&tmp[..n]);
    }
    (status, hdr_str, raw[header_end..header_end + cl].to_vec())
}

#[test]
fn test_tcp_wire_http1_keepalive_chunked_compression_and_hardening() {
    use flate2::read::GzDecoder;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let app = test_app();
    setup_products_index(&app);
    let addr = spawn_wire_test_server(Arc::clone(&app));

    // 1. Keep-Alive + HTTP/1.1 pipelining over single TCP socket
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(
        b"GET /?pretty=false HTTP/1.1\r\nHost: localhost\r\n\r\nGET /products/_doc/1?pretty=false HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    // Read both pipelined responses
    while buf.windows(14).filter(|w| *w == b"HTTP/1.1 200 O").count() < 2 {
        let n = s.read(&mut tmp).unwrap();
        assert!(n > 0);
        buf.extend_from_slice(&tmp[..n]);
    }
    let text = String::from_utf8_lossy(&buf);
    assert!(text.contains("sam-cluster"));
    assert!(text.contains("Rust Search Engine"));

    // 2. Transfer-Encoding: chunked request
    let mut s2 = TcpStream::connect(addr).unwrap();
    s2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let req_chunked = concat!(
        "POST /products/_search?pretty=false HTTP/1.1\r\n",
        "Host: localhost\r\n",
        "Transfer-Encoding: chunked\r\n",
        "Connection: close\r\n\r\n",
        "a\r\n{\"size\":1,\r\n",
        "1b\r\n\"query\":{\"match_all\":{}}}\r\n\r\n",
        "0\r\n\r\n"
    );
    s2.write_all(req_chunked.as_bytes()).unwrap();
    let (status, _, body) = read_http_response(&mut s2);
    assert_eq!(status, 200);
    let val: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["hits"]["total"]["value"], 5);
    assert_eq!(val["hits"]["hits"].as_array().unwrap().len(), 1);

    // 3. RFC 9112 smuggling & malformed framing rejections (all must return 400)
    for bad_req in [
        "POST /products/_search HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n",
        "POST /products/_search HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}",
        "POST /products/_search HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n",
        "POST /products/_search HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    ] {
        let mut sc = TcpStream::connect(addr).unwrap();
        sc.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sc.write_all(bad_req.as_bytes()).unwrap();
        let (st, _, _) = read_http_response(&mut sc);
        assert_eq!(st, 400, "expected 400 for malformed request: {bad_req}");
    }

    // 4. Oversized chunk-size line (> 8 KiB without CRLF) rejected with 400 (DoS guard)
    let mut s_dos = TcpStream::connect(addr).unwrap();
    s_dos.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut dos_req =
        b"POST /products/_search HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            .to_vec();
    dos_req.extend(std::iter::repeat_n(b'a', 10_000));
    s_dos.write_all(&dos_req).unwrap();
    let (st, _, _) = read_http_response(&mut s_dos);
    assert_eq!(st, 400);

    // 5. Wire-level gzip request + Accept-Encoding q-weight preferring gzip over zstd
    let query_bytes = br#"{"query":{"match_all":{}},"size":5}"#;
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(query_bytes).unwrap();
    let gz_req = enc.finish().unwrap();

    let mut s_gz = TcpStream::connect(addr).unwrap();
    s_gz.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let hdr = format!(
        "POST /products/_search?pretty=false HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: gzip\r\nAccept-Encoding: gzip;q=1.0, zstd;q=0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        gz_req.len()
    );
    s_gz.write_all(hdr.as_bytes()).unwrap();
    s_gz.write_all(&gz_req).unwrap();
    let (st, resp_hdrs, resp_body) = read_http_response(&mut s_gz);
    assert_eq!(st, 200);
    assert!(resp_hdrs.to_ascii_lowercase().contains("content-encoding: gzip"));
    let mut dec = GzDecoder::new(resp_body.as_slice());
    let mut plain = String::new();
    dec.read_to_string(&mut plain).unwrap();
    let parsed: Value = serde_json::from_str(&plain).unwrap();
    assert_eq!(parsed["hits"]["total"]["value"], 5);

    // 6. HEAD returns content-length header but 0 body bytes on wire
    let mut s_head = TcpStream::connect(addr).unwrap();
    s_head.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s_head
        .write_all(b"HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut raw_head = Vec::new();
    s_head.read_to_end(&mut raw_head).unwrap();
    let head_end = raw_head.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    assert_eq!(raw_head.len(), head_end, "HEAD response must not send a body");

    // 7. Expect: 100-continue checks auth BEFORE sending 100 Continue
    let auth_engine = Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        ..EngineConfig::default()
    });
    let auth_router = ApiRouter::with_auth(
        auth_engine,
        sam_engine::api::auth::AuthConfig::with_api_keys(&["secret-123"]),
    );
    let auth_addr = spawn_wire_test_server(auth_router);
    let mut s_auth = TcpStream::connect(auth_addr).unwrap();
    s_auth.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s_auth
        .write_all(
            b"PUT /demo HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n",
        )
        .unwrap();
    let (st, hdrs, _) = read_http_response(&mut s_auth);
    assert_eq!(st, 401);
    assert!(!hdrs.contains("100 Continue"));

    // 8. Unauthenticated unsupported Content-Encoding still returns 401 (not 415)
    let mut s_auth_enc = TcpStream::connect(auth_addr).unwrap();
    s_auth_enc.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s_auth_enc
        .write_all(
            b"POST /products/_search HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: br\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        .unwrap();
    let (st, _, _) = read_http_response(&mut s_auth_enc);
    assert_eq!(st, 401);

    // 9. Accept-Encoding: identity;q=1.0, gzip;q=0.1 prefers identity over gzip
    let mut s_id = TcpStream::connect(addr).unwrap();
    s_id.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s_id.write_all(
        b"POST /products/_search?pretty=false HTTP/1.1\r\nHost: localhost\r\nAccept-Encoding: identity;q=1.0, gzip;q=0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    .unwrap();
    let (st, id_hdrs, _) = read_http_response(&mut s_id);
    assert_eq!(st, 200);
    assert!(!id_hdrs.to_ascii_lowercase().contains("content-encoding:"));
}

#[test]
fn test_regression_reindex_and_delete_by_query_beyond_default_limits() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "n": { "type": "long" },
                "grp": { "type": "keyword" }
            }
        }
    });
    assert_eq!(send_json(&app, Method::PUT, "/src_idx", Some(mapping.clone())).0, StatusCode::OK);
    assert_eq!(send_json(&app, Method::PUT, "/dst_idx", Some(mapping)).0, StatusCode::OK);

    let mut ndjson = String::new();
    for i in 0..25 {
        let grp = if i % 2 == 0 { "even" } else { "odd" };
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_id\":\"{i}\"}}}}\n{{\"n\":{i},\"grp\":\"{grp}\"}}\n"
        ));
    }
    let (s, _) = send_ndjson(&app, "/src_idx/_bulk", &ndjson);
    assert_eq!(s, StatusCode::OK);

    // Reindex all 25 docs (previously truncated at default size=10!)
    let (s, r) = send_json(
        &app,
        Method::POST,
        "/_reindex",
        Some(json!({ "source": { "index": "src_idx" }, "dest": { "index": "dst_idx" } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["total"], 25);
    assert_eq!(r["created"], 25);
    assert_eq!(r["updated"], 0);

    // Re-reindex with op_type=create reports conflicts cleanly
    let (s, r2) = send_json(
        &app,
        Method::POST,
        "/_reindex",
        Some(json!({
            "source": { "index": "src_idx", "query": { "term": { "grp": "even" } } },
            "dest": { "index": "dst_idx", "op_type": "create" }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r2["version_conflicts"], 13);
    assert_eq!(r2["failures"].as_array().unwrap().len(), 13);

    // delete_by_query removes all matching docs without parsing _source
    let (s, dbq) = send_json(
        &app,
        Method::POST,
        "/dst_idx/_delete_by_query",
        Some(json!({ "query": { "term": { "grp": "odd" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(dbq["deleted"], 12);
    let (_, cnt) = send_json(&app, Method::POST, "/dst_idx/_count", Some(json!({})));
    assert_eq!(cnt["count"], 13);
}

#[test]
fn test_regression_multi_index_sort_aggs_and_errors() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "cat": { "type": "keyword" },
                "price": { "type": "double" }
            }
        }
    });
    assert_eq!(send_json(&app, Method::PUT, "/logs-a", Some(mapping.clone())).0, StatusCode::OK);
    assert_eq!(send_json(&app, Method::PUT, "/logs-b", Some(mapping)).0, StatusCode::OK);

    // logs-a: prices 10.0, 50.0, and one missing price
    let nd_a = concat!(
        r#"{"index":{"_id":"a1"}}"#, "\n", r#"{"cat":"books","price":10.0}"#, "\n",
        r#"{"index":{"_id":"a2"}}"#, "\n", r#"{"cat":"books","price":50.0}"#, "\n",
        r#"{"index":{"_id":"a3"}}"#, "\n", r#"{"cat":"hardware"}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/logs-a/_bulk", nd_a).0, StatusCode::OK);

    // logs-b: prices 30.0, 90.0
    let nd_b = concat!(
        r#"{"index":{"_id":"b1"}}"#, "\n", r#"{"cat":"books","price":30.0}"#, "\n",
        r#"{"index":{"_id":"b2"}}"#, "\n", r#"{"cat":"hardware","price":90.0}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/logs-b/_bulk", nd_b).0, StatusCode::OK);

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/logs-*/_search",
        Some(json!({
            "sort": [{ "price": "desc" }],
            "aggs": {
                "by_cat": {
                    "terms": { "field": "cat" },
                    "aggs": { "avg_p": { "avg": { "field": "price" } } }
                },
                "avg_price": { "avg": { "field": "price" } },
                "sum_price": { "sum": { "field": "price" } },
                "min_price": { "min": { "field": "price" } },
                "max_price": { "max": { "field": "price" } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let ids: Vec<&str> = res["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    // Interleaved descending across both indices, missing value last!
    assert_eq!(ids, vec!["b2", "a2", "b1", "a1", "a3"]);
    assert!(res["hits"]["hits"][4]["sort"][0].is_null());

    // Exact merged aggregations across both indices: (10 + 50 + 30 + 90) / 4 = 45.0
    assert_eq!(res["aggregations"]["sum_price"]["value"], 180.0);
    assert_eq!(res["aggregations"]["min_price"]["value"], 10.0);
    assert_eq!(res["aggregations"]["max_price"]["value"], 90.0);
    assert!((res["aggregations"]["avg_price"]["value"].as_f64().unwrap() - 45.0).abs() < 1e-6);

    let buckets = res["aggregations"]["by_cat"]["buckets"].as_array().unwrap();
    assert_eq!(buckets[0]["key"], "books");
    assert_eq!(buckets[0]["doc_count"], 3);
    assert!((buckets[0]["avg_p"]["value"].as_f64().unwrap() - 30.0).abs() < 1e-6);
    assert_eq!(buckets[1]["key"], "hardware");
    assert_eq!(buckets[1]["doc_count"], 2);
    // Hardware has 1 doc with price=90 and 1 doc with missing price -> true avg is 90.0!
    assert!((buckets[1]["avg_p"]["value"].as_f64().unwrap() - 90.0).abs() < 1e-6);

    // Invalid query across multi-index must return 400 (not 200 with 0 hits)
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/logs-*/_search",
        Some(json!({ "query": { "term": { "nonexistent_field": "x" } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");
}

#[test]
fn test_regression_sparse_sort_source_arrays_and_dsl_fixes() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text", "fields": { "keyword": { "type": "keyword" } } },
                "price": { "type": "double" },
                "category": { "type": "keyword" },
                "created_at": { "type": "date" },
                "vec": { "type": "dense_vector", "dims": 3, "similarity": "cosine" },
                "items": {
                    "properties": {
                        "name": { "type": "keyword" },
                        "secret": { "type": "keyword" }
                    }
                }
            }
        }
    });
    assert_eq!(send_json(&app, Method::PUT, "/shop", Some(mapping)).0, StatusCode::OK);

    let nd = concat!(
        r#"{"index":{"_id":"1"}}"#, "\n",
        r#"{"title":"Rust Search Engine","price":50.0,"category":"books","created_at":"2025-01-10T10:00:00Z","vec":[1.0,0.0,0.0],"items":[{"name":"a","secret":"s1"},{"name":"b","secret":"s2"}]}"#, "\n",
        r#"{"index":{"_id":"2"}}"#, "\n",
        r#"{"title":"Free Guide","category":"books","created_at":"2025-01-11T10:00:00Z"}"#, "\n",
        r#"{"index":{"_id":"3"}}"#, "\n",
        r#"{"title":"Mechanical Keyboard","price":120.0,"category":"hardware","created_at":"2025-01-12T10:00:00Z"}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/shop/_bulk", nd).0, StatusCode::OK);

    // Single-column sort on sparse numeric field preserves missing doc (id=2) with sort: [null]
    for uri in ["/shop/_search", "/shop/_search?pretty=false"] {
        let (s, res) = send_json(
            &app,
            Method::POST,
            uri,
            Some(json!({ "sort": [{ "price": { "order": "desc", "missing": "_last" } }] })),
        );
        assert_eq!(s, StatusCode::OK);
        let hits = res["hits"]["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0]["_id"], "3");
        assert_eq!(hits[1]["_id"], "1");
        assert_eq!(hits[2]["_id"], "2");
        assert!(hits[2]["sort"][0].is_null());
    }

    // missing: "_first" puts doc 2 first
    let (s, res_first) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({ "sort": [{ "price": { "order": "desc", "missing": "_first" } }] })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_first["hits"]["hits"][0]["_id"], "2");

    // SourceFilter excludes & includes work inside arrays of objects!
    let (s, res_sf) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({
            "query": { "ids": { "values": ["1"] } },
            "_source": { "includes": ["items.name"], "excludes": ["items.secret"] }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let items = res_sf["hits"]["hits"][0]["_source"]["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["name"], "a");
    assert!(items[0].get("secret").is_none());

    // bool with minimum_should_match: 0 and no must/filter matches ALL docs!
    let (s, res_msm0) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({
            "query": {
                "bool": {
                    "should": [{ "term": { "category": "hardware" } }],
                    "minimum_should_match": 0
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_msm0["hits"]["total"]["value"], 3);

    // post_filter filters hits without filtering aggregations
    let (s, res_pf) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({
            "query": { "match_all": {} },
            "post_filter": { "term": { "category": "hardware" } },
            "aggs": { "by_cat": { "terms": { "field": "category" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_pf["hits"]["total"]["value"], 1);
    assert_eq!(res_pf["hits"]["hits"][0]["_id"], "3");
    assert_eq!(
        res_pf["aggregations"]["by_cat"]["buckets"].as_array().unwrap().len(),
        2
    );

    // search_after and from+size > 10000 explicitly return 400
    assert_eq!(
        send_json(&app, Method::POST, "/shop/_search", Some(json!({ "search_after": [1] }))).0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send_json(&app, Method::POST, "/shop/_search", Some(json!({ "from": 9995, "size": 10 }))).0,
        StatusCode::BAD_REQUEST
    );

    // exists on dense_vector field works
    let (s, res_ex) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({ "query": { "exists": { "field": "vec" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_ex["hits"]["total"]["value"], 1);
    assert_eq!(res_ex["hits"]["hits"][0]["_id"], "1");

    // query_string supports AND / NOT / multiple field:value clauses
    let (s, res_qs) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({ "query": { "query_string": { "query": "category:books AND NOT title:free" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_qs["hits"]["total"]["value"], 1);
    assert_eq!(res_qs["hits"]["hits"][0]["_id"], "1");

    // match_phrase_prefix matches last-token prefix
    let (s, res_mpp) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({ "query": { "match_phrase_prefix": { "title": "rust sea" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_mpp["hits"]["total"]["value"], 1);

    // Date math overflow does not panic and returns 400
    let (s, _) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({ "query": { "range": { "created_at": { "gte": "now+9999999999999999y" } } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // docvalue_fields works on multi-fields (`title.keyword`)
    let (s, res_dv) = send_json(
        &app,
        Method::POST,
        "/shop/_search",
        Some(json!({
            "query": { "ids": { "values": ["1"] } },
            "docvalue_fields": ["title.keyword"]
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        res_dv["hits"]["hits"][0]["fields"]["title.keyword"][0],
        "Rust Search Engine"
    );
}

#[test]
fn test_regression_write_buffer_aggs_terms_and_vectors() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "tags": { "type": "keyword" },
                "price": { "type": "double" },
                "created_at": { "type": "date" },
                "vec": { "type": "dense_vector", "dims": 3, "similarity": "cosine" }
            }
        }
    });
    assert_eq!(send_json(&app, Method::PUT, "/buf_idx", Some(mapping)).0, StatusCode::OK);

    // Committed docs: doc 1 has price 100, doc 2 has NO price (sparse!)
    let nd = concat!(
        r#"{"index":{"_id":"1"}}"#, "\n",
        r#"{"title":"Alpha Rust","tags":["a","b"],"price":100.0,"created_at":"2025-01-10T00:00:00Z","vec":[1.0,0.0,0.0]}"#, "\n",
        r#"{"index":{"_id":"2"}}"#, "\n",
        r#"{"title":"Beta Rust","tags":["a"],"created_at":"2025-01-10T02:00:00Z"}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/buf_idx/_bulk", nd).0, StatusCode::OK);

    // Uncommitted doc 3: duplicate tag ["a", "a"], price 200.0, new date bucket, huge cosine vec
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/buf_idx/_doc/3",
        Some(json!({
            "title": "Gamma Search",
            "tags": ["a", "a"],
            "price": 200.0,
            "created_at": "2025-01-11T00:00:00Z",
            "vec": [1e25, 0.0, 0.0]
        })),
    );
    assert_eq!(s, StatusCode::CREATED);

    // 1. Write buffer sparse avg must be (100 + 200) / 2 = 150.0 (NOT weighted by total committed docs!)
    //    AND date_histogram + histogram must include uncommitted doc 3!
    //    AND terms on duplicate tag ["a", "a"] must count doc 3 ONCE (doc_count = 3, not 4)!
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/buf_idx/_search",
        Some(json!({
            "size": 0,
            "aggs": {
                "avg_p": { "avg": { "field": "price" } },
                "by_tag": { "terms": { "field": "tags" } },
                "by_day": { "date_histogram": { "field": "created_at", "fixed_interval": "1d" } },
                "price_hist": { "histogram": { "field": "price", "interval": 100.0 } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK, "buf aggs failed: {res}");
    assert!((res["aggregations"]["avg_p"]["value"].as_f64().unwrap() - 150.0).abs() < 1e-6);
    let tag_buckets = res["aggregations"]["by_tag"]["buckets"].as_array().unwrap();
    assert_eq!(tag_buckets[0]["key"], "a");
    assert_eq!(tag_buckets[0]["doc_count"], 3);
    assert_eq!(
        res["aggregations"]["by_day"]["buckets"].as_array().unwrap().len(),
        2
    );
    assert_eq!(
        res["aggregations"]["price_hist"]["buckets"].as_array().unwrap().len(),
        2
    );

    // 2. QueryNode::Terms on text field works in write buffer before refresh
    let (s, res_terms) = send_json(
        &app,
        Method::POST,
        "/buf_idx/_search",
        Some(json!({ "query": { "terms": { "title": ["gamma"] } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_terms["hits"]["total"]["value"], 1);
    assert_eq!(res_terms["hits"]["hits"][0]["_id"], "3");

    // 3. Huge finite cosine vector [1e25, 0, 0] normalized cleanly (score ~1.0, finite)
    let (s, res_vec) = send_json(
        &app,
        Method::POST,
        "/buf_idx/_search",
        Some(json!({
            "knn": { "field": "vec", "query_vector": [1.0, 0.0, 0.0], "k": 5, "num_candidates": 10 },
            "aggs": { "avg_p": { "avg": { "field": "price" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_vec["hits"]["total"]["value"], 2);
    assert!((res_vec["hits"]["hits"][0]["_score"].as_f64().unwrap() - 1.0).abs() < 1e-4);
    // kNN aggs include uncommitted doc 3: (100 + 200) / 2 = 150.0
    assert!((res_vec["aggregations"]["avg_p"]["value"].as_f64().unwrap() - 150.0).abs() < 1e-6);

    // 4. Updating doc 1 WITHOUT `vec` removes its stale vector from kNN!
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/buf_idx/_doc/1?refresh=true",
        Some(json!({ "title": "Alpha No Vec", "price": 100.0 })),
    );
    assert_eq!(s, StatusCode::OK);
    let (s, res_vec2) = send_json(
        &app,
        Method::POST,
        "/buf_idx/_search",
        Some(json!({
            "knn": { "field": "vec", "query_vector": [1.0, 0.0, 0.0], "k": 5, "num_candidates": 10 }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res_vec2["hits"]["total"]["value"], 1);
    assert_eq!(res_vec2["hits"]["hits"][0]["_id"], "3");

    // 5. Classic NRT (`searchable_write_buffer = false`) defers vector visibility until _refresh
    let classic = ApiRouter::new(Engine::new_in_memory(EngineConfig {
        auto_refresh_interval: None,
        searchable_write_buffer: false,
        ..EngineConfig::default()
    }));
    assert_eq!(
        send_json(
            &classic,
            Method::PUT,
            "/nrt_vec",
            Some(json!({ "mappings": { "properties": { "v": { "type": "dense_vector", "dims": 2 } } } })),
        )
        .0,
        StatusCode::OK
    );
    assert_eq!(
        send_json(&classic, Method::PUT, "/nrt_vec/_doc/1", Some(json!({ "v": [1.0, 0.0] }))).0,
        StatusCode::CREATED
    );
    let (_, before_ref) = send_json(
        &classic,
        Method::POST,
        "/nrt_vec/_search",
        Some(json!({ "knn": { "field": "v", "query_vector": [1.0, 0.0], "k": 5 } })),
    );
    assert_eq!(before_ref["hits"]["total"]["value"], 0);
    assert_eq!(send_json(&classic, Method::POST, "/nrt_vec/_refresh", None).0, StatusCode::OK);
    let (_, after_ref) = send_json(
        &classic,
        Method::POST,
        "/nrt_vec/_search",
        Some(json!({ "knn": { "field": "v", "query_vector": [1.0, 0.0], "k": 5 } })),
    );
    assert_eq!(after_ref["hits"]["total"]["value"], 1);
}

#[test]
fn test_regression_bulk_create_nosrc_alias_protection_and_registry() {
    let app = test_app();

    // 1. Bulk create enforces 409 conflict even when `_source.enabled == false`
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/nosrc_bulk",
            Some(json!({
                "mappings": {
                    "_source": { "enabled": false },
                    "properties": { "v": { "type": "long" } }
                }
            })),
        )
        .0,
        StatusCode::OK
    );
    let nd = concat!(
        r#"{"create":{"_id":"dup"}}"#, "\n", r#"{"v":1}"#, "\n",
        r#"{"create":{"_id":"dup"}}"#, "\n", r#"{"v":2}"#, "\n"
    );
    let (s, bres) = send_ndjson(&app, "/nosrc_bulk/_bulk", nd);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(bres["errors"], true);
    assert_eq!(bres["items"][0]["create"]["status"], 201);
    assert_eq!(bres["items"][1]["create"]["status"], 409);

    // 2. DELETE /{alias} is rejected with 400 instead of deleting the concrete index
    assert_eq!(send_json(&app, Method::PUT, "/real_idx", None).0, StatusCode::OK);
    assert_eq!(
        send_json(&app, Method::PUT, "/real_idx/_alias/my_alias", None).0,
        StatusCode::OK
    );
    let (s, err) = send_json(&app, Method::DELETE, "/my_alias", None);
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
    assert_eq!(app.dispatch(Method::HEAD, "/real_idx", &[]).status, StatusCode::OK);

    // 3. Invalid index names rejected (`.`, `..`, `#`, `:`)
    for bad in ["..", "bad#name", "bad:name"] {
        assert_eq!(
            send_json(&app, Method::PUT, &format!("/{bad}"), None).0,
            StatusCode::BAD_REQUEST
        );
    }

    // 4. PUT /_mapping rejects incompatible new fields on frozen user index
    let (s, err) = send_json(
        &app,
        Method::PUT,
        "/nosrc_bulk/_mapping",
        Some(json!({ "properties": { "new_field": { "type": "keyword" } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // 5. Pending index _update with doc_as_upsert=false returns 404 without freezing schema
    assert_eq!(send_json(&app, Method::PUT, "/pending_idx", None).0, StatusCode::OK);
    let (s, _) = send_json(
        &app,
        Method::POST,
        "/pending_idx/_update/missing",
        Some(json!({ "doc": { "foo": 123 } })),
    );
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert!(app
        .engine()
        .get_index("pending_idx")
        .unwrap()
        .runtime_if_ready()
        .unwrap()
        .is_none());

    // 6. Stored _template applies default mapping on index creation
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/_template/metrics_tpl",
            Some(json!({
                "index_patterns": ["metrics-*"],
                "mappings": { "properties": { "cpu": { "type": "double" } } }
            })),
        )
        .0,
        StatusCode::OK
    );
    assert_eq!(send_json(&app, Method::PUT, "/metrics-2025", None).0, StatusCode::OK);
    let (s, m) = send_json(&app, Method::GET, "/metrics-2025/_mapping", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(m["metrics-2025"]["mappings"]["properties"]["cpu"]["type"], "double");

    // 7. GET _doc supports ?_source_excludes
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/real_idx/_doc/1?refresh=true",
            Some(json!({ "pub": "ok", "secret": "hidden" })),
        )
        .0,
        StatusCode::CREATED
    );
    let (s, g) = send_json(&app, Method::GET, "/real_idx/_doc/1?_source_excludes=secret", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(g["_source"]["pub"], "ok");
    assert!(g["_source"].get("secret").is_none());

    // 8. QueryCache invalidates across delete + recreate (UUID-keyed)
    let (s, r1) = send_json(&app, Method::POST, "/real_idx/_search?pretty=false", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r1["hits"]["total"]["value"], 1);
    assert_eq!(send_json(&app, Method::DELETE, "/real_idx", None).0, StatusCode::OK);
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/real_idx",
            Some(json!({ "mappings": { "properties": { "pub": { "type": "keyword" } } } })),
        )
        .0,
        StatusCode::OK
    );
    let (s, r2) = send_json(&app, Method::POST, "/real_idx/_search?pretty=false", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r2["hits"]["total"]["value"], 0);
}

#[test]
fn test_regression_second_pass_audit_fixes() {
    let app = test_app();

    // 1. Multi-index explicit `sort: ["_score"]` preserves BM25 order + `multi_match` ignores unmapped fields
    let map_a = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "cat": { "type": "keyword" },
                "rank": { "type": "long" }
            }
        }
    });
    let map_b = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "body": { "type": "text" },
                "cat": { "type": "keyword" },
                "rank": { "type": "long" }
            }
        }
    });
    assert_eq!(send_json(&app, Method::PUT, "/mi-a", Some(map_a)).0, StatusCode::OK);
    assert_eq!(send_json(&app, Method::PUT, "/mi-b", Some(map_b)).0, StatusCode::OK);
    let nd_a = concat!(
        r#"{"index":{"_id":"a1"}}"#, "\n", r#"{"title":"rust guide","cat":"c1","rank":10}"#, "\n",
        r#"{"index":{"_id":"a2"}}"#, "\n", r#"{"title":"other","cat":"c2","rank":2}"#, "\n",
        r#"{"index":{"_id":"a3"}}"#, "\n", r#"{"title":"other","cat":"c2","rank":2}"#, "\n",
        r#"{"index":{"_id":"a4"}}"#, "\n", r#"{"title":"other","cat":"shared","rank":2}"#, "\n",
        r#"{"index":{"_id":"a5"}}"#, "\n", r#"{"title":"other","cat":"shared","rank":2}"#, "\n"
    );
    let nd_b = concat!(
        r#"{"index":{"_id":"z1"}}"#, "\n", r#"{"title":"rust rust rust search","body":"rust","cat":"c3","rank":10}"#, "\n",
        r#"{"index":{"_id":"z2"}}"#, "\n", r#"{"title":"other","cat":"c3","rank":10}"#, "\n",
        r#"{"index":{"_id":"z3"}}"#, "\n", r#"{"title":"other","cat":"c3","rank":10}"#, "\n",
        r#"{"index":{"_id":"z4"}}"#, "\n", r#"{"title":"other","cat":"shared","rank":10}"#, "\n",
        r#"{"index":{"_id":"z5"}}"#, "\n", r#"{"title":"other","cat":"shared","rank":10}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/mi-a/_bulk", nd_a).0, StatusCode::OK);
    assert_eq!(send_ndjson(&app, "/mi-b/_bulk", nd_b).0, StatusCode::OK);

    // Explicit `sort: ["_score"]` must rank `z1` (higher BM25) ahead of `a1` (not alphabetical!)
    // AND `multi_match` referencing `body` (missing from `mi-a`) must succeed with 200.
    let (s, r_score) = send_json(
        &app,
        Method::POST,
        "/mi-*/_search",
        Some(json!({
            "query": { "multi_match": { "query": "rust", "fields": ["title", "body"] } },
            "sort": ["_score"]
        })),
    );
    assert_eq!(s, StatusCode::OK, "multi-index multi_match failed: {r_score}");
    let hits = r_score["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["_id"], "z1");
    assert_eq!(hits[1]["_id"], "a1");

    // Multi-index `terms` with `size: 1` oversamples per shard so global #1 `"shared"` (2+2=4) wins over `c3` (3) and `c2` (2),
    // AND numeric `terms` with `order: {"_key": "asc"}` sorts `2` before `10`!
    let (s, r_terms) = send_json(
        &app,
        Method::POST,
        "/mi-*/_search",
        Some(json!({
            "size": 0,
            "aggs": {
                "top_cat": { "terms": { "field": "cat", "size": 1 } },
                "by_rank": { "terms": { "field": "rank", "order": { "_key": "asc" } } }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let top_cat = r_terms["aggregations"]["top_cat"]["buckets"].as_array().unwrap();
    assert_eq!(top_cat.len(), 1);
    assert_eq!(top_cat[0]["key"], "shared");
    assert_eq!(top_cat[0]["doc_count"], 4);
    let by_rank = r_terms["aggregations"]["by_rank"]["buckets"].as_array().unwrap();
    assert_eq!(by_rank[0]["key"].as_f64(), Some(2.0));
    assert_eq!(by_rank[1]["key"].as_f64(), Some(10.0));

    // 2. `match_phrase_prefix` enforces positional adjacency on committed segments
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/phrase_idx",
        Some(json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "cat": { "type": "keyword" },
                    "price": { "type": "double" },
                    "ts": { "type": "date" }
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    let now_iso = chrono::Utc::now().to_rfc3339();
    let nd_p = format!(
        "{{\"index\":{{\"_id\":\"1\"}}}}\n{{\"title\":\"quick brown fox jumps\",\"cat\":\"books\",\"price\":25.0,\"ts\":\"{now_iso}\"}}\n\
         {{\"index\":{{\"_id\":\"2\"}}}}\n{{\"title\":\"fast car quick brown\",\"cat\":\"hardware\",\"price\":80.0,\"ts\":\"{now_iso}\"}}\n\
         {{\"index\":{{\"_id\":\"3\"}}}}\n{{\"title\":\"rust engine guide\",\"cat\":\"books\",\"price\":50.0,\"ts\":\"{now_iso}\"}}\n"
    );
    assert_eq!(send_ndjson(&app, "/phrase_idx/_bulk", &nd_p).0, StatusCode::OK);

    let (s, r_mpp) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({ "query": { "match_phrase_prefix": { "title": "quick brown f" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_mpp["hits"]["total"]["value"], 1);
    assert_eq!(r_mpp["hits"]["hits"][0]["_id"], "1");

    // 3. `bool` with fast range filter (`now/d-1d`..`now/d+2d`) + `must_not` AND + `should`
    let (s, r_bool_not) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({
            "query": {
                "bool": {
                    "filter": [{ "range": { "ts": { "gte": "now/d-1d", "lte": "now/d+2d" } } }],
                    "must_not": [{ "term": { "cat": "hardware" } }]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_bool_not["hits"]["total"]["value"], 2);

    let (s, r_bool_should) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({
            "query": {
                "bool": {
                    "filter": [{ "range": { "ts": { "gte": "now/d-1d" } } }],
                    "should": [{ "term": { "cat": "hardware" } }]
                }
            }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_bool_should["hits"]["total"]["value"], 3);

    // 4. `query_string` mixed `AND`/`OR` precedence, `field:(a OR b)`, and dangling `NOT`
    let (s, r_qs1) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({
            "query": { "query_string": { "query": "cat:books AND title:rust OR cat:hardware" } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_qs1["hits"]["total"]["value"], 2);

    let (s, r_qs2) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({
            "query": { "query_string": { "query": "cat:(books OR hardware)" } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_qs2["hits"]["total"]["value"], 3);

    let (s, r_qs_not) = send_json(
        &app,
        Method::POST,
        "/phrase_idx/_search",
        Some(json!({ "query": { "query_string": { "query": "NOT" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_qs_not["hits"]["total"]["value"], 0);

    // 5. `_reindex` does NOT truncate on `source.size` (scroll batch size), only `max_docs`
    assert_eq!(send_json(&app, Method::PUT, "/re_dst", None).0, StatusCode::OK);
    let (s, r_re) = send_json(
        &app,
        Method::POST,
        "/_reindex",
        Some(json!({
            "source": { "index": "phrase_idx", "size": 1 },
            "dest": { "index": "re_dst" }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r_re["total"], 3);

    // 6. `PUT /_mapping` applies schema on pending index AND rejects adding `dense_vector` on active index
    assert_eq!(send_json(&app, Method::PUT, "/lazy_map", None).0, StatusCode::OK);
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/lazy_map/_mapping",
        Some(json!({ "properties": { "score_f": { "type": "double" } } })),
    );
    assert_eq!(s, StatusCode::OK);
    let (s, lm) = send_json(&app, Method::GET, "/lazy_map/_mapping", None);
    assert_eq!(s, StatusCode::OK);
    assert_eq!(lm["lazy_map"]["mappings"]["properties"]["score_f"]["type"], "double");
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/lazy_map/_mapping",
        Some(json!({ "properties": { "v": { "type": "dense_vector", "dims": 3 } } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // 7. `create_index` rolls back completely if initial alias collides with existing index
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/atomic_idx",
        Some(json!({ "aliases": { "lazy_map": {} } })),
    );
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(app.dispatch(Method::HEAD, "/atomic_idx", &[]).status, StatusCode::NOT_FOUND);

    // 8. kNN on `_source: false` index supports `sort`, `docvalue_fields`, `post_filter`, and empty-match `aggs`
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/knn_nosrc",
            Some(json!({
                "mappings": {
                    "_source": { "enabled": false },
                    "properties": {
                        "rank": { "type": "long" },
                        "tag": { "type": "keyword" },
                        "v": { "type": "dense_vector", "dims": 2, "similarity": "cosine" }
                    }
                }
            })),
        )
        .0,
        StatusCode::OK
    );
    let nd_k = concat!(
        r#"{"index":{"_id":"k1"}}"#, "\n", r#"{"rank":30,"tag":"keep","v":[1.0,0.0]}"#, "\n",
        r#"{"index":{"_id":"k2"}}"#, "\n", r#"{"rank":10,"tag":"keep","v":[0.9,0.1]}"#, "\n",
        r#"{"index":{"_id":"k3"}}"#, "\n", r#"{"rank":20,"tag":"drop","v":[0.8,0.2]}"#, "\n"
    );
    assert_eq!(send_ndjson(&app, "/knn_nosrc/_bulk", nd_k).0, StatusCode::OK);

    let (s, rk) = send_json(
        &app,
        Method::POST,
        "/knn_nosrc/_search",
        Some(json!({
            "knn": { "field": "v", "query_vector": [1.0, 0.0], "k": 5, "num_candidates": 10 },
            "post_filter": { "term": { "tag": "keep" } },
            "sort": [{ "rank": "asc" }],
            "docvalue_fields": ["rank"],
            "aggs": { "avg_r": { "avg": { "field": "rank" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK, "knn nosrc failed: {rk}");
    let khits = rk["hits"]["hits"].as_array().unwrap();
    assert_eq!(khits.len(), 2);
    assert_eq!(khits[0]["_id"], "k2");
    assert_eq!(khits[0]["fields"]["rank"][0], 10);
    assert_eq!(khits[1]["_id"], "k1");
    assert_eq!(khits[1]["fields"]["rank"][0], 30);
    // Aggs run before post_filter -> (30+10+20)/3 = 20.0
    assert!((rk["aggregations"]["avg_r"]["value"].as_f64().unwrap() - 20.0).abs() < 1e-6);

    // Empty kNN match still returns valid empty aggregation shells
    let (s, rk_empty) = send_json(
        &app,
        Method::POST,
        "/knn_nosrc/_search",
        Some(json!({
            "knn": {
                "field": "v",
                "query_vector": [1.0, 0.0],
                "k": 5,
                "filter": { "term": { "tag": "none_exist" } }
            },
            "aggs": { "avg_r": { "avg": { "field": "rank" } } }
        })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(rk_empty["hits"]["total"]["value"], 0);
    assert!(rk_empty["aggregations"]["avg_r"].get("value").is_some());
    assert!(rk_empty["aggregations"]["avg_r"]["value"].is_null());

    // 9. `POST /_update` respects body `_source` array and `_source: false`, plus URI search combined `_source` + `_source_excludes`
    assert_eq!(send_json(&app, Method::PUT, "/upd_idx", None).0, StatusCode::OK);
    assert_eq!(
        send_json(
            &app,
            Method::PUT,
            "/upd_idx/_doc/1?refresh=true",
            Some(json!({ "pub": "v1", "secret": "s1", "extra": "e1" })),
        )
        .0,
        StatusCode::CREATED
    );
    let (s, u1) = send_json(
        &app,
        Method::POST,
        "/upd_idx/_update/1?refresh=true",
        Some(json!({ "doc": { "pub": "v2" }, "_source": ["pub"] })),
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(u1["get"]["_source"]["pub"], "v2");
    assert!(u1["get"]["_source"].get("secret").is_none());

    let (s, u2) = send_json(
        &app,
        Method::POST,
        "/upd_idx/_update/1?refresh=true",
        Some(json!({ "doc": { "pub": "v3" }, "_source": false })),
    );
    assert_eq!(s, StatusCode::OK);
    assert!(u2.get("get").is_none());

    let (s, us) = send_json(
        &app,
        Method::GET,
        "/upd_idx/_search?_source=pub,secret&_source_excludes=secret",
        None,
    );
    assert_eq!(s, StatusCode::OK);
    assert_eq!(us["hits"]["hits"][0]["_source"]["pub"], "v3");
    assert!(us["hits"]["hits"][0]["_source"].get("secret").is_none());
    assert!(us["hits"]["hits"][0]["_source"].get("extra").is_none());
}

#[test]
fn test_cluster_two_pods_sharding_durability_and_rebalance() {
    use std::net::{SocketAddr, TcpListener};
    use std::time::Duration;
    use sam_engine::api::auth::AuthConfig;
    use sam_engine::api::server::run_multicore_server;
    use sam_engine::cluster::topology::{ClusterConfig, DurabilityLevel};
    use sam_engine::cluster::transport::PeerTransport;
    use sam_engine::cluster::ClusterCoordinator;

    fn pick_free_port() -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    }

    fn spawn_pod(
        node_id: &str,
        port: u16,
        peers: Vec<String>,
        default_durability: DurabilityLevel,
    ) -> Arc<ClusterCoordinator> {
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let engine = Engine::new_in_memory(EngineConfig {
            node_name: node_id.to_string(),
            auto_refresh_interval: None,
            writer_memory_bytes: 15_000_000,
            ..EngineConfig::default()
        });
        let mut cfg = ClusterConfig::new(node_id, addr.to_string(), peers);
        cfg.default_durability = default_durability;
        cfg.heartbeat_interval = Duration::from_millis(80);
        cfg.peer_timeout = Duration::from_millis(1500);
        cfg.rebalance_delay = Duration::from_millis(120);
        cfg.async_repl_flush_interval = Duration::from_millis(5);
        cfg.rebalance_chunk_delay = Duration::from_millis(0);

        let coord = ClusterCoordinator::start(Arc::clone(&engine), cfg);
        let router = ApiRouter::with_auth_and_cluster(
            engine,
            AuthConfig::default(),
            Some(Arc::clone(&coord)),
        );
        std::thread::spawn(move || {
            let _ = run_multicore_server(addr, router, 2);
        });
        coord
    }

    let p1 = pick_free_port();
    let p2 = pick_free_port();
    let addr1 = format!("127.0.0.1:{p1}");
    let addr2 = format!("127.0.0.1:{p2}");

    let c1 = spawn_pod("pod-1", p1, vec![addr2.clone()], DurabilityLevel::All);
    let c2 = spawn_pod("pod-2", p2, vec![addr1.clone()], DurabilityLevel::All);
    let client = PeerTransport::new(None);

    // Wait until both pods discover each other via heartbeat
    let mut ready = false;
    for _ in 0..60 {
        if let (Ok(r1), Ok(r2)) = (
            client.get(&addr1, "/_cluster/health?pretty=false"),
            client.get(&addr2, "/_cluster/health?pretty=false"),
        ) {
            let v1: Value = serde_json::from_slice(&r1.body).unwrap_or_default();
            let v2: Value = serde_json::from_slice(&r2.body).unwrap_or_default();
            if v1["number_of_nodes"] == 2 && v2["number_of_nodes"] == 2 {
                ready = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "2-pod cluster failed to discover peers");

    // 1. Create a 2-shard, 1-replica index with dense_vector on Pod 1
    let create_body = serde_json::to_vec(&json!({
        "settings": {
            "number_of_shards": 2,
            "number_of_replicas": 1,
            "replication_mode": "all"
        },
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "category": { "type": "keyword" },
                "price": { "type": "double" },
                "vec": { "type": "dense_vector", "dims": 3, "similarity": "cosine" }
            }
        }
    }))
    .unwrap();
    let r = client
        .send(&addr1, "PUT", "/dist_items?pretty=false", "application/json", &create_body)
        .unwrap();
    assert_eq!(r.status, 200);

    // Verify cluster health shows 2 primary shards + 2 replica shards = 4 active shards, green
    let h = client.get(&addr2, "/_cluster/health/dist_items?pretty=false").unwrap();
    let hv: Value = serde_json::from_slice(&h.body).unwrap();
    assert_eq!(hv["status"], "green");
    assert_eq!(hv["active_primary_shards"], 2);
    assert_eq!(hv["active_shards"], 4);

    // 2. Sync durability (`?durability=all`): write via Pod 1 -> immediately visible on BOTH pods!
    let d1 = serde_json::to_vec(&json!({
        "title": "Sync Rust Item",
        "category": "books",
        "price": 100.0,
        "vec": [1.0, 0.0, 0.0]
    }))
    .unwrap();
    let w1 = client
        .send(
            &addr1,
            "PUT",
            "/dist_items/_doc/sync1?durability=all&pretty=false",
            "application/json",
            &d1,
        )
        .unwrap();
    assert_eq!(w1.status, 201);
    let w1v: Value = serde_json::from_slice(&w1.body).unwrap();
    assert_eq!(w1v["_shards"]["total"], 2);
    assert_eq!(w1v["_shards"]["successful"], 2);

    // Point lookup on Pod 2 sees it immediately
    let g2 = client
        .get(&addr2, "/dist_items/_doc/sync1?pretty=false")
        .unwrap();
    assert_eq!(g2.status, 200);
    let g2v: Value = serde_json::from_slice(&g2.body).unwrap();
    assert_eq!(g2v["found"], true);
    assert_eq!(g2v["_source"]["price"], 100.0);

    // 3. Couchbase-style async durability (`?durability=none`): write 20 docs via Pod 1
    for i in 0..20 {
        let doc = serde_json::to_vec(&json!({
            "title": format!("Async Rust Book {i}"),
            "category": if i % 2 == 0 { "books" } else { "hardware" },
            "price": 50.0 + (i as f64) * 10.0,
            "vec": [0.9, 0.1 * ((i % 5) as f64), 0.0]
        }))
        .unwrap();
        let wr = client
            .send(
                &addr1,
                "PUT",
                &format!("/dist_items/_doc/async_{i}?durability=none&pretty=false"),
                "application/json",
                &doc,
            )
            .unwrap();
        assert_eq!(wr.status, 201);
    }

    // 4. Quorum durability (`?durability=majority`)
    let dm = serde_json::to_vec(&json!({
        "title": "Majority Quorum Doc",
        "category": "books",
        "price": 500.0,
        "vec": [0.0, 1.0, 0.0]
    }))
    .unwrap();
    let wm = client
        .send(
            &addr2,
            "PUT",
            "/dist_items/_doc/maj1?durability=majority&pretty=false",
            "application/json",
            &dm,
        )
        .unwrap();
    assert_eq!(wm.status, 201);

    // Wait briefly for background async mini-batch replicator to flush all 20 ops
    std::thread::sleep(Duration::from_millis(80));
    let topo = client.get(&addr1, "/_cluster/topology?pretty=false").unwrap();
    let topov: Value = serde_json::from_slice(&topo.body).unwrap();
    assert!(
        topov["stats"]["replication"]["async_flushed_ops"]
            .as_u64()
            .unwrap_or(0)
            + {
                let topo2 = client.get(&addr2, "/_cluster/topology?pretty=false").unwrap();
                let t2v: Value = serde_json::from_slice(&topo2.body).unwrap();
                t2v["stats"]["replication"]["async_flushed_ops"]
                    .as_u64()
                    .unwrap_or(0)
            }
            >= 20,
        "expected async mini-batch replicator to flush all 20 ops"
    );

    // 5. Distributed _bulk (40 docs split across both shards) via Pod 2
    let mut nd = String::new();
    for i in 0..40 {
        nd.push_str(&format!("{{\"index\":{{\"_id\":\"bulk_{i}\"}}}}\n"));
        let cat = if i % 2 == 0 { "books" } else { "hardware" };
        let price = 10.0 + (i as f64) * 5.0;
        nd.push_str(&format!(
            "{{\"title\":\"Bulk Distributed Rust {i}\",\"category\":\"{cat}\",\"price\":{price},\"vec\":[0.8,0.2,0.0]}}\n"
        ));
    }
    let br = client
        .send(
            &addr2,
            "POST",
            "/dist_items/_bulk?durability=all&refresh=true&pretty=false",
            "application/x-ndjson",
            nd.as_bytes(),
        )
        .unwrap();
    assert_eq!(br.status, 200);
    let brv: Value = serde_json::from_slice(&br.body).unwrap();
    assert_eq!(brv["errors"], false);
    assert_eq!(brv["items"].as_array().unwrap().len(), 40);

    // Refresh both pods
    let _ = client.send(&addr1, "POST", "/dist_items/_refresh?pretty=false", "application/json", &[]);

    // 6. Verify exact distributed _count (1 + 20 + 1 + 40 = 62) from BOTH pods
    let cnt1: Value = serde_json::from_slice(
        &client
            .send(&addr1, "POST", "/dist_items/_count?pretty=false", "application/json", b"{}")
            .unwrap()
            .body,
    )
    .unwrap();
    let cnt2: Value = serde_json::from_slice(
        &client
            .send(&addr2, "POST", "/dist_items/_count?pretty=false", "application/json", b"{}")
            .unwrap()
            .body,
    )
    .unwrap();
    assert_eq!(cnt1["count"], 62);
    assert_eq!(cnt2["count"], 62);

    // 7. Distributed scatter-gather _search with sort + pagination + aggs returns identical results on Pod 1 & Pod 2
    let search_q = serde_json::to_vec(&json!({
        "from": 0,
        "size": 5,
        "query": { "term": { "category": "books" } },
        "sort": [{ "price": "desc" }],
        "aggs": {
            "max_price": { "max": { "field": "price" } },
            "by_cat": {
                "terms": { "field": "category" },
                "aggs": { "avg_p": { "avg": { "field": "price" } } }
            }
        }
    }))
    .unwrap();
    let sr1: Value = serde_json::from_slice(
        &client
            .send(&addr1, "POST", "/dist_items/_search?pretty=false", "application/json", &search_q)
            .unwrap()
            .body,
    )
    .unwrap();
    let sr2: Value = serde_json::from_slice(
        &client
            .send(&addr2, "POST", "/dist_items/_search?pretty=false", "application/json", &search_q)
            .unwrap()
            .body,
    )
    .unwrap();
    // Books count: sync1 (1) + 10 async books + maj1 (1) + 20 bulk books = 32
    assert_eq!(sr1["hits"]["total"]["value"], 32);
    assert_eq!(sr2["hits"]["total"]["value"], 32);
    assert_eq!(sr1["hits"]["hits"][0]["_id"], "maj1");
    assert_eq!(sr2["hits"]["hits"][0]["_id"], "maj1");
    assert_eq!(sr1["aggregations"]["max_price"]["value"], 500.0);
    assert_eq!(sr2["aggregations"]["max_price"]["value"], 500.0);
    let avg1 = sr1["aggregations"]["by_cat"]["buckets"][0]["avg_p"]["value"]
        .as_f64()
        .unwrap();
    let avg2 = sr2["aggregations"]["by_cat"]["buckets"][0]["avg_p"]["value"]
        .as_f64()
        .unwrap();
    assert!((avg1 - avg2).abs() < 1e-6);

    // 8. Distributed kNN vector search across both shards finds exact nearest neighbor
    let knn_q = serde_json::to_vec(&json!({
        "size": 3,
        "knn": {
            "field": "vec",
            "query_vector": [0.0, 1.0, 0.0],
            "k": 3,
            "num_candidates": 20
        }
    }))
    .unwrap();
    let kr: Value = serde_json::from_slice(
        &client
            .send(&addr1, "POST", "/dist_items/_search?pretty=false", "application/json", &knn_q)
            .unwrap()
            .body,
    )
    .unwrap();
    assert_eq!(kr["hits"]["hits"][0]["_id"], "maj1");

    // 9. Dynamic pod join + shard rebalance: spin up Pod 3 joining existing cluster
    let p3 = pick_free_port();
    let addr3 = format!("127.0.0.1:{p3}");
    let c3 = spawn_pod(
        "pod-3",
        p3,
        vec![addr1.clone(), addr2.clone()],
        DurabilityLevel::All,
    );

    let mut pod3_ready = false;
    for _ in 0..60 {
        if let Ok(r3) = client.get(&addr3, "/_cluster/health?pretty=false") {
            let v3: Value = serde_json::from_slice(&r3.body).unwrap_or_default();
            if v3["number_of_nodes"].as_u64().unwrap_or(0) >= 3 {
                pod3_ready = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(pod3_ready, "pod-3 failed to join cluster");

    // Trigger immediate rebalance across all 3 pods and verify Pod 3 serves all 62 docs cleanly
    for a in [&addr3, &addr1, &addr2] {
        let _ = client.send(a, "POST", "/_cluster/rebalance?pretty=false", "application/json", &[]);
    }
    let cnt3: Value = serde_json::from_slice(
        &client
            .send(&addr3, "POST", "/dist_items/_count?pretty=false", "application/json", b"{}")
            .unwrap()
            .body,
    )
    .unwrap();
    assert_eq!(cnt3["count"], 62);

    // 10. DELETE index propagates across cluster
    let del = client
        .send(&addr3, "DELETE", "/dist_items?pretty=false", "application/json", &[])
        .unwrap();
    assert_eq!(del.status, 200);
    let after = client
        .send(&addr1, "POST", "/dist_items/_count?pretty=false", "application/json", b"{}")
        .unwrap();
    assert_eq!(after.status, 404);

    c1.shutdown();
    c2.shutdown();
    c3.shutdown();
}
