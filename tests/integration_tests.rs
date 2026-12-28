use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use sam_engine::api::build_router;
use sam_engine::engine::{Engine, EngineConfig};

fn test_app() -> axum::Router {
    let config = EngineConfig {
        auto_refresh_interval: None, // deterministic explicit refresh in tests
        writer_memory_bytes: 15_000_000,
        ..EngineConfig::default()
    };
    let engine = Engine::new_in_memory(config);
    build_router(engine)
}

async fn send_json(
    app: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let payload = match body {
        Some(v) => Body::from(serde_json::to_vec(&v).unwrap()),
        None => Body::empty(),
    };
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(payload)
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "expected valid JSON response from {uri} (status {status}), got {:?}: {e}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

async fn send_ndjson(app: &axum::Router, uri: &str, body: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/x-ndjson")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    (status, json)
}

async fn setup_products_index(app: &axum::Router) {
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
    let (status, body) = send_json(app, Method::PUT, "/products", Some(mapping)).await;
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
    let (status, bulk_resp) = send_ndjson(app, "/products/_bulk", ndjson).await;
    assert_eq!(status, StatusCode::OK, "bulk failed: {bulk_resp}");
    assert_eq!(bulk_resp["errors"], false);
    assert_eq!(bulk_resp["items"].as_array().unwrap().len(), 5);
}

#[tokio::test]
async fn test_root_and_index_lifecycle() {
    let app = test_app();

    let (status, info) = send_json(&app, Method::GET, "/", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(info["cluster_name"], "sam-cluster");
    assert!(info["version"]["engine"].as_str().unwrap().contains("tantivy"));

    // Create index
    let (status, body) = send_json(&app, Method::PUT, "/demo", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    // Duplicate index -> 400
    let (status, err) = send_json(&app, Method::PUT, "/demo", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "resource_already_exists_exception");

    // Invalid index name -> 400
    let (status, err) = send_json(&app, Method::PUT, "/BadUpper", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "invalid_index_name_exception");

    // Delete index
    let (status, body) = send_json(&app, Method::DELETE, "/demo", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    // Delete non-existent index -> 404
    let (status, err) = send_json(&app, Method::DELETE, "/demo", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["type"], "index_not_found_exception");
}

#[tokio::test]
async fn test_single_doc_crud_upsert_and_refresh_consistency() {
    let app = test_app();
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "views": { "type": "long" }
            }
        }
    });
    let (s, _) = send_json(&app, Method::PUT, "/articles", Some(mapping)).await;
    assert_eq!(s, StatusCode::OK);

    // Create doc 1 without committing
    let (s, res) = send_json(
        &app,
        Method::PUT,
        "/articles/_doc/1",
        Some(json!({"title": "Hello Tantivy", "views": 10})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    assert_eq!(res["result"], "created");

    // Real-time GET sees uncommitted doc immediately
    let (s, doc) = send_json(&app, Method::GET, "/articles/_doc/1", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc["found"], true);
    assert_eq!(doc["_source"]["views"], 10);

    // Search before refresh does NOT see uncommitted doc yet
    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 0);

    // Explicit refresh makes it visible
    let (s, _) = send_json(&app, Method::POST, "/articles/_refresh", None).await;
    assert_eq!(s, StatusCode::OK);

    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);

    // Upsert same _id -> must overwrite cleanly with no duplicate hits
    let (s, res) = send_json(
        &app,
        Method::PUT,
        "/articles/_doc/1?refresh=true",
        Some(json!({"title": "Updated Tantivy", "views": 99})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["result"], "updated");

    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({}))).await;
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
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let auto_id = auto_res["_id"].as_str().unwrap().to_string();
    assert!(!auto_id.is_empty());

    let (s, fetched) = send_json(&app, Method::GET, &format!("/articles/_doc/{auto_id}"), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(fetched["found"], true);

    // Delete doc 1
    let (s, del) = send_json(&app, Method::DELETE, "/articles/_doc/1?refresh=true", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(del["result"], "deleted");

    // GET after delete -> 404
    let (s, missing) = send_json(&app, Method::GET, "/articles/_doc/1", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(missing["found"], false);

    // Second delete -> 404 not_found
    let (s, del2) = send_json(&app, Method::DELETE, "/articles/_doc/1", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(del2["result"], "not_found");

    // Only auto_id doc remains in search
    let (s, sr) = send_json(&app, Method::POST, "/articles/_search", Some(json!({}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);
    assert_eq!(sr["hits"]["hits"][0]["_id"], auto_id);
}

#[tokio::test]
async fn test_query_dsl_all_query_types() {
    let app = test_app();
    setup_products_index(&app).await;

    // 1. match_all via GET /_search with body
    let (s, res) = send_json(
        &app,
        Method::GET,
        "/products/_search",
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
    assert_eq!(res["hits"]["total"]["relation"], "eq");

    // 2. match (OR vs AND)
    let (s, or_res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "match": { "title": { "query": "rust search", "operator": "or" } } }
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    // Matches id 1 ("Rust Search Engine"), id 2 ("Rust Systems"), id 4 ("Search Algorithms")
    assert_eq!(or_res["hits"]["total"]["value"], 3);
    assert_eq!(or_res["hits"]["hits"][0]["_id"], "1"); // highest score has both terms

    let (s, and_res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "match": { "title": { "query": "rust search", "operator": "and" } } }
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(and_res["hits"]["total"]["value"], 1);
    assert_eq!(and_res["hits"]["hits"][0]["_id"], "1");

    // 3. term (keyword, boolean, nested keyword)
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "in_stock": false } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "3");

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "meta.brand": "Keychron" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "3");

    // 4. terms
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "terms": { "tags": ["keyboard", "hub"] } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2);

    // 5. range (numeric and date)
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "range": { "price": { "gte": 40.0, "lt": 100.0 } } }
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2); // 49.5 and 59.0

    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "query": { "range": { "created_at": { "gte": "2025-02-01", "lte": "2025-03-31T23:59:59Z" } } }
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2); // id 2 and id 3

    // 6. bool (must + filter + should + must_not + minimum_should_match)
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(res["hits"]["hits"][0]["_id"], "1");

    // 6b. bool with 3 should clauses and minimum_should_match: 2 (exercises custom MinShouldMatchQuery)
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    // id 1 has rust+search, id 2 has rust+systems; id 4 only has search -> 2 matches
    assert_eq!(res["hits"]["total"]["value"], 2);

    // 7. bool with ONLY must_not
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2); // hardware items only

    // 8. exists (on optional text field `notes`)
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "exists": { "field": "notes" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 2); // id 1 and id 3
}

#[tokio::test]
async fn test_pagination_sorting_and_source_filtering() {
    let app = test_app();
    setup_products_index(&app).await;

    // Sort by price desc with pagination (from=1, size=2)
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
    let hits = res["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    // Prices desc: 129.99 (#3), 59.0 (#2), 49.5 (#1), 39.0 (#4), 29.5 (#5)
    assert_eq!(hits[0]["_id"], "2");
    assert_eq!(hits[1]["_id"], "1");
    assert!(hits[0]["_source"]["title"].is_string());
    assert!(hits[0]["_source"]["price"].is_number());
    assert!(hits[0]["_source"].get("category").is_none());

    // Multi-field sort: category asc (keyword fast field!), then price asc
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let ids: Vec<&str> = res["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    // books: 39.0 (#4), 49.5 (#1), 59.0 (#2); hardware: 29.5 (#5), 129.99 (#3)
    assert_eq!(ids, vec!["4", "1", "2", "5", "3"]);
    assert!(res["hits"]["hits"][0].get("_source").is_none());

    // Date sort descending (newest first: #5 Apr, #3 Mar, #2 Feb, #4 Jan 20, #1 Jan 10)
    let (s, res) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({
            "sort": [{ "created_at": "desc" }],
            "_source": ["title"]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let date_ids: Vec<&str> = res["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(date_ids, vec!["5", "3", "2", "4", "1"]);

    // Empty body GET /_search returns match_all
    let (s, res) = send_json(&app, Method::GET, "/products/_search", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 5);
}

#[tokio::test]
async fn test_aggregations_terms_and_metrics() {
    let app = test_app();
    setup_products_index(&app).await;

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
    )
    .await;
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
    // Nested avg_price on books: (49.5 + 59.0 + 39.0) / 3 = 49.166666...
    let books_avg = buckets[0]["avg_price"]["value"].as_f64().unwrap();
    assert!((books_avg - 49.1666666667).abs() < 0.001);

    // Filtered aggregation using `aggregations` alias + `size: 1`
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(res["hits"]["total"]["value"], 4);
    let top_buckets = res["aggregations"]["top_category"]["buckets"]
        .as_array()
        .unwrap();
    assert_eq!(top_buckets.len(), 1);
    assert_eq!(top_buckets[0]["key"], "books");
    assert_eq!(top_buckets[0]["doc_count"], 3);
}

#[tokio::test]
async fn test_bulk_create_update_delete_and_ndjson_rules() {
    let app = test_app();
    setup_products_index(&app).await;

    // Missing trailing newline -> 400
    let (s, err) = send_ndjson(&app, "/products/_bulk", r#"{"delete":{"_id":"1"}}"#).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // Mixed create (conflict + ok), update (partial merge + missing), delete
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
    let (s, res) = send_ndjson(&app, "/products/_bulk", ndjson).await;
    assert_eq!(s, StatusCode::OK, "bulk failed: {res}");
    assert_eq!(res["errors"], true);

    let items = res["items"].as_array().unwrap();
    assert_eq!(items.len(), 5);
    assert_eq!(items[0]["create"]["status"], 409);
    assert_eq!(items[1]["create"]["status"], 201);
    assert_eq!(items[2]["update"]["status"], 200);
    assert_eq!(items[3]["update"]["status"], 404);
    assert_eq!(items[4]["delete"]["status"], 200);

    // Verify update merged into doc 2 without losing title
    let (s, doc2) = send_json(&app, Method::GET, "/products/_doc/2", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc2["_source"]["title"], "Rust Systems Programming");
    assert_eq!(doc2["_source"]["price"], 45.0);

    // Verify doc 5 is deleted and doc 6 is searchable immediately (single commit at bulk end)
    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "term": { "category": "hardware" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    // doc 3 + doc 6 (doc 5 deleted)
    assert_eq!(sr["hits"]["total"]["value"], 2);
}

#[tokio::test]
async fn test_deferred_schema_and_dynamic_modes() {
    let app = test_app();

    // 1. Default dynamic (false / StoreOnly) with deferred schema inference
    let (s, _) = send_json(&app, Method::PUT, "/inferred", None).await;
    assert_eq!(s, StatusCode::OK);

    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/inferred/_doc/1?refresh=true",
        Some(json!({"name": "Alpha", "count": 42, "active": true})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);

    // Second doc includes an unknown field `extra` -> preserved in _source (not dropped)
    let (s, _) = send_json(
        &app,
        Method::PUT,
        "/inferred/_doc/2?refresh=true",
        Some(json!({"name": "Beta", "count": 7, "active": false, "extra": "kept_in_source"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);

    let (s, doc2) = send_json(&app, Method::GET, "/inferred/_doc/2", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(doc2["_source"]["extra"], "kept_in_source");

    // Querying unmapped field `extra` explicitly returns 400 (never silent wrong 0 hits)
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/inferred/_search",
        Some(json!({ "query": { "term": { "extra": "kept_in_source" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    // Inferred string got `.keyword` multi-field automatically
    let (s, sr) = send_json(
        &app,
        Method::POST,
        "/inferred/_search",
        Some(json!({ "query": { "term": { "name.keyword": "Alpha" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sr["hits"]["total"]["value"], 1);

    // 2. Strict dynamic mode rejects unknown fields with 400 strict_dynamic_mapping_exception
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
    )
    .await;
    assert_eq!(s, StatusCode::OK);

    let (s, err) = send_json(
        &app,
        Method::PUT,
        "/strict_idx/_doc/1",
        Some(json!({ "code": "OK", "unexpected": 123 })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "strict_dynamic_mapping_exception");
}

#[tokio::test]
async fn test_invalid_dsl_returns_400_elasticsearch_errors() {
    let app = test_app();
    setup_products_index(&app).await;

    // Unsupported query type -> 400 parsing_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "fuzzy": { "title": "rust" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["status"], 400);
    assert_eq!(err["error"]["type"], "parsing_exception");

    // Non-empty script_fields -> 400 parsing_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "script_fields": { "doubled": { "script": "doc['price'].value * 2" } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    // Unknown top-level parameter -> 400 parsing_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "unknown_param": {} })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    // Sorting on non-fast `text` field -> 400 illegal_argument_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "sort": [{ "title": "asc" }] })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // Range on `text` field -> 400 illegal_argument_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "query": { "range": { "title": { "gte": "a" } } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // Unsupported agg type -> 400 parsing_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "aggs": { "p": { "percentiles": { "field": "price" } } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "parsing_exception");

    // Agg on non-fast text field -> 400 illegal_argument_exception
    let (s, err) = send_json(
        &app,
        Method::POST,
        "/products/_search",
        Some(json!({ "aggs": { "t": { "terms": { "field": "title" } } } })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    // Missing index -> 404 index_not_found_exception
    let (s, err) = send_json(&app, Method::POST, "/does_not_exist/_search", Some(json!({}))).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["type"], "index_not_found_exception");
}

#[tokio::test]
async fn test_concurrent_reads_and_writes() {
    let config = EngineConfig {
        auto_refresh_interval: None,
        writer_memory_bytes: 15_000_000,
        ..EngineConfig::default()
    };
    let engine = Engine::new_in_memory(config);
    let app = build_router(Arc::clone(&engine));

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
    )
    .await;
    assert_eq!(s, StatusCode::OK);

    let mut handles = Vec::new();
    for i in 0..20 {
        let app_c = app.clone();
        handles.push(tokio::spawn(async move {
            let (st, _) = send_json(
                &app_c,
                Method::PUT,
                &format!("/concurrent/_doc/{i}"),
                Some(json!({ "n": i, "label": "batch" })),
            )
            .await;
            assert!(st == StatusCode::CREATED || st == StatusCode::OK);
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let (s, _) = send_json(&app, Method::POST, "/concurrent/_refresh", None).await;
    assert_eq!(s, StatusCode::OK);

    let mut read_handles = Vec::new();
    for _ in 0..10 {
        let app_c = app.clone();
        read_handles.push(tokio::spawn(async move {
            let (st, res) = send_json(
                &app_c,
                Method::POST,
                "/concurrent/_search",
                Some(json!({ "query": { "term": { "label": "batch" } } })),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            assert_eq!(res["hits"]["total"]["value"], 20);
        }));
    }
    for h in read_handles {
        h.await.unwrap();
    }
}

#[tokio::test]
async fn test_kibana_oss_compatibility_endpoints() {
    let app = test_app();
    setup_products_index(&app).await;

    // 1. Version & Nodes & Cluster Health
    let (s, root) = send_json(&app, Method::GET, "/", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(root["version"]["number"], "7.10.2");
    assert_eq!(root["version"]["build_flavor"], "oss");

    let (s, nodes) = send_json(&app, Method::GET, "/_nodes/_local", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(nodes["_nodes"]["successful"], 1);

    let (s, health) = send_json(&app, Method::GET, "/_cluster/health", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(health["status"], "green");

    // 2. .kibana_1 system index with strict + dynamic:true subtrees + alias `.kibana`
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
    let (s, _) = send_json(&app, Method::PUT, "/.kibana_1", Some(kibana_mapping)).await;
    assert_eq!(s, StatusCode::OK);

    let (s, _) = send_json(
        &app,
        Method::POST,
        "/_aliases",
        Some(json!({ "actions": [{ "add": { "index": ".kibana_1", "alias": ".kibana" } }] })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);

    // Create saved object via alias `/.kibana/_create/config:7.10.2`
    let (s, created) = send_json(
        &app,
        Method::PUT,
        "/.kibana/_create/config:7.10.2?refresh=true",
        Some(json!({
            "type": "config",
            "updated_at": "2025-01-01T00:00:00Z",
            "migrationVersion": { "config": "7.10.0" },
            "config": { "buildNum": "36089", "theme:darkMode": true },
            "references": [{ "name": "ref1", "type": "index-pattern", "id": "pat-1" }]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED, "kibana create failed: {created}");
    assert_eq!(created["_index"], ".kibana_1");
    assert_eq!(created["_primary_term"], 1);

    // Nested query against references
    let (s, nested_res) = send_json(
        &app,
        Method::POST,
        "/.kibana/_search",
        Some(json!({
            "seq_no_primary_term": true,
            "query": {
                "nested": {
                    "path": "references",
                    "query": { "term": { "references.id": "pat-1" } }
                }
            }
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(nested_res["hits"]["total"]["value"], 1);
    assert!(nested_res["hits"]["hits"][0]["_seq_no"].is_number());

    // 3. _field_caps for Kibana Index Patterns
    let (s, caps) = send_json(&app, Method::GET, "/products/_field_caps?fields=*", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(caps["fields"]["price"]["double"]["aggregatable"], true);
    assert_eq!(caps["fields"]["title"]["text"]["aggregatable"], false);
    assert_eq!(caps["fields"]["created_at"]["date"]["searchable"], true);

    // 4. _msearch with Discover-style date_histogram + docvalue_fields + empty script_fields
    let msearch_body = concat!(
        r#"{"index":"products"}"#, "\n",
        r#"{"size":5,"script_fields":{},"docvalue_fields":[{"field":"created_at","format":"date_time"}],"sort":[{"created_at":{"order":"desc","unmapped_type":"boolean"}}],"aggs":{"2":{"date_histogram":{"field":"created_at","calendar_interval":"1M","time_zone":"UTC","min_doc_count":1}}}}"#, "\n"
    );
    let (s, mres) = send_ndjson(&app, "/_msearch", msearch_body).await;
    assert_eq!(s, StatusCode::OK, "msearch failed: {mres}");
    assert_eq!(mres["responses"][0]["hits"]["total"]["value"], 5);
    assert!(mres["responses"][0]["hits"]["hits"][0]["fields"]["created_at"].is_array());
    assert!(mres["responses"][0]["aggregations"]["2"]["buckets"]
        .as_array()
        .unwrap()
        .len() >= 1);

    // 5. _mget via alias
    let (s, mget_res) = send_json(
        &app,
        Method::POST,
        "/_mget",
        Some(json!({ "docs": [{ "_index": ".kibana", "_id": "config:7.10.2" }] })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(mget_res["docs"][0]["found"], true);

    // 6. Verify responses are pretty-printed JSON by default
    let req = Request::builder()
        .method(Method::GET)
        .uri("/")
        .body(Body::empty())
        .unwrap();
    let raw_resp = app.clone().oneshot(req).await.unwrap();
    let raw_bytes = raw_resp.into_body().collect().await.unwrap().to_bytes();
    let raw_str = String::from_utf8(raw_bytes.to_vec()).unwrap();
    assert!(raw_str.contains("\n  \"name\":"));
    assert!(raw_str.ends_with('\n'));
}
