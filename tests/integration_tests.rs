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

    // Search before refresh does NOT see uncommitted doc yet
    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({})));
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 0);

    // Explicit refresh makes it visible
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
