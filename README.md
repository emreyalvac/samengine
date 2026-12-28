# sam_engine

An in-memory search server written in Rust on top of [Tantivy](https://github.com/quickwit-oss/tantivy) and a custom minimal HTTP/1.1 layer over [monoio](https://github.com/bytedance/monoio) (`io_uring` on Linux, `kqueue` on macOS via `FusionDriver`), [httparse](https://github.com/seanmonstar/httparse) (SIMD zero-copy parser), and [matchit](https://github.com/ibraheemdev/matchit). It compiles to a single binary, requires no JVM, runs in RAM by default (`RamDirectory`), and implements a strict subset of the Elasticsearch 7.10 REST API and Query DSL.

It also implements enough of the Elasticsearch 7.10.2 OSS cluster, alias, and saved-objects surface to connect directly to **Kibana OSS 7.10.2** (Dev Tools, Index Patterns, and Discover).

## Running

```bash
cargo run --release
```

The HTTP server listens on `127.0.0.1:9200` by default and pretty-prints JSON responses (pass `?pretty=false` for compact output).

Environment variables:

- `SAM_BIND_ADDR` — listen address (default `127.0.0.1:9200`)
- `SAM_WORKERS` — thread-per-core `monoio` worker count with `SO_REUSEPORT` (default: available CPU cores)
- `SAM_REFRESH_INTERVAL_MS` — background commit/reload interval for dirty indices in milliseconds; `0` disables auto-refresh (default `1000`)
- `SAM_WRITER_HEAP_BYTES` — per-index Tantivy `IndexWriter` heap budget in bytes, minimum 15 MB (default `15000000`)
- `SAM_NODE_NAME` — node name reported by `GET /` (default `sam-node-1`)
- `SAM_CLUSTER_NAME` — cluster name reported by `GET /` (default `sam-cluster`)
- `RUST_LOG` — tracing filter (default `info`)

Run tests:

```bash
cargo test
```

## Quick example

Create an index with an explicit mapping:

```bash
curl -X PUT http://127.0.0.1:9200/products \
  -H 'Content-Type: application/json' \
  -d '{
    "mappings": {
      "properties": {
        "title": { "type": "text", "fields": { "keyword": { "type": "keyword" } } },
        "category": { "type": "keyword" },
        "price": { "type": "double" },
        "stock": { "type": "long" },
        "in_stock": { "type": "boolean" },
        "created_at": { "type": "date" }
      }
    }
  }'
```

Bulk load documents (NDJSON; trailing newline is required, matching Elasticsearch):

```bash
printf '{"index":{"_id":"1"}}\n{"title":"Rust Search Engine","category":"books","price":49.5,"stock":10,"in_stock":true,"created_at":"2025-01-10T10:00:00Z"}\n{"index":{"_id":"2"}}\n{"title":"Search Algorithms","category":"books","price":39.0,"stock":20,"in_stock":true,"created_at":"2025-01-20"}\n{"index":{"_id":"3"}}\n{"title":"Mechanical Keyboard","category":"hardware","price":129.99,"stock":0,"in_stock":false,"created_at":"2025-03-01T08:30:00Z"}\n' \
  | curl -X POST http://127.0.0.1:9200/products/_bulk \
      -H 'Content-Type: application/x-ndjson' \
      --data-binary @-
```

Query, sort, and aggregate:

```bash
curl -X POST http://127.0.0.1:9200/products/_search \
  -H 'Content-Type: application/json' \
  -d '{
    "from": 0,
    "size": 10,
    "query": {
      "bool": {
        "must": [{ "match": { "title": { "query": "rust search", "operator": "or" } } }],
        "filter": [{ "range": { "price": { "gte": 30, "lte": 100 } } }]
      }
    },
    "sort": [{ "price": "desc" }],
    "_source": { "includes": ["title", "category", "price"] },
    "aggs": {
      "by_category": {
        "terms": { "field": "category" },
        "aggs": { "avg_price": { "avg": { "field": "price" } } }
      },
      "max_price": { "max": { "field": "price" } }
    }
  }'
```

## Connecting Kibana OSS 7.10.2

Bind `sam_engine` to `0.0.0.0:9200` so containers can reach the host, then bring up Kibana using the included [docker-compose.yml](docker-compose.yml):

```bash
SAM_BIND_ADDR=0.0.0.0:9200 cargo run --release
docker compose up -d
```

Kibana will be available at `http://localhost:5601`. On startup it creates `.kibana_1`, points the `.kibana` alias at it, and exposes Dev Tools, Index Patterns, and Discover.

## Supported API surface

### Endpoints

- Core: `GET /`, `PUT/GET/HEAD/DELETE /{index}`, `POST/GET /{index}/_refresh`, `POST/GET /_refresh`
- Documents: `PUT/POST /{index}/_doc/{id}`, `POST /{index}/_doc`, `GET/HEAD/DELETE /{index}/_doc/{id}`, `GET /{index}/_doc/{id}/_source`, `PUT/POST /{index}/_create/{id}`, `POST /{index}/_update/{id}`, `POST /_mget`, `POST /{index}/_mget`
- Bulk & Search: `POST /{index}/_bulk`, `POST /_bulk`, `POST/GET /{index}/_search`, `POST/GET /_search`, `POST /_msearch`, `POST /{index}/_msearch`, `POST/GET /{index}/_count`, `POST/GET /_count`, `POST /{index}/_delete_by_query`, `POST /_reindex`
- Metadata & Kibana support: `/_nodes`, `/_cluster/{health,settings,state,stats}`, `/_aliases`, `/_alias`, `/{index}/_alias`, `/{index}/_mapping`, `/{index}/_settings`, `/_template`, `/_index_template`, `/_field_caps`, `/{index}/_field_caps`, `/_cat/{indices,templates,aliases,health}`

### Mapping types

`text` (with `fields` multi-fields), `keyword`, `long`, `integer`, `float`, `double`, `boolean`, `date` (RFC 3339, `YYYY-MM-DD`, `YYYY-MM-DD HH:MM:SS`, epoch millis, and basic `now-15m` date math), plus nested `properties` flattened via dotted paths (e.g. `meta.brand`).

### Query DSL

- Queries: `match_all`, `match_none`, `match` (`or`/`and`), `match_phrase`, `multi_match`, `term`, `terms`, `ids`, `prefix`, `wildcard`, `query_string`, `simple_query_string`, `range` (`gt`/`gte`/`lt`/`lte`), `bool` (`must`/`filter`/`should`/`must_not`/`minimum_should_match`), `exists`, `nested` (flattened evaluation)
- Pagination & sorting: `from`, `size`, multi-column `sort` on `_score` and any fast field (`keyword`, numeric, `boolean`, `date`)
- Field projection: `_source` (`true`, `false`, field list, `{ includes, excludes }` with wildcards), `docvalue_fields`
- Aggregations (`aggs` / `aggregations`): `terms` (with nested sub-aggregations), `date_histogram`, `histogram`, `avg`, `min`, `max`, `sum`, `stats`

Unsupported query types, unknown fields on user indices, or sorting/aggregating on non-fast fields return explicit `400` Elasticsearch-shaped errors (`parsing_exception`, `illegal_argument_exception`, `strict_dynamic_mapping_exception`) rather than silently returning empty hits.

### Not implemented

- Distributed sharding / replication
- Painless scripting (`script_fields` with scripts)
- True Lucene block-join `nested` / `has_child` / `has_parent`
- Vector / kNN search
- Additional query types: `fuzzy`, `regexp`
- Additional aggregation types beyond the list above: `cardinality`, `percentiles`, `composite`
- `highlight`, `scroll`, `search_after`

## Design notes

**Immutable schema & unknown fields.** Tantivy schemas cannot be altered after index creation.
- If `PUT /{index}` includes `mappings.properties`, the Tantivy index is created immediately.
- If omitted, the index stays in a pending state and infers its schema from the first indexed document (strings become `text` + `.keyword`, matching Elasticsearch).
- Once frozen, unknown fields follow `mappings.dynamic`: `"strict"` rejects them with `400` (unless under a subtree explicitly marked `dynamic: true/false` or `enabled: false`); `false` (default) preserves them verbatim inside `_source` without indexing them.

**Internal fields & fast fields.** Every schema includes `_id` (`STRING | STORED`), `_source` (`STORED` raw JSON to avoid type loss), and `_field_names` (`STRING`, storing all present non-null field paths so `exists` works across all types including `text`). All non-`text` fields are indexed with `FAST`, so sorting (`MultiSortCollector`) and aggregations read directly from columnar storage without touching `_source`.

**HTTP & SIMD hot paths.** Instead of a generic framework + Tower middleware stack, `sam_engine` runs a thread-per-core `monoio` worker pool (`io_uring` + `SO_REUSEPORT` on Linux; round-robin multi-core connection dispatch over `kqueue` on macOS/BSD, with `TCP_NODELAY`), reuses read/write buffers per Keep-Alive connection, parses HTTP/1.1 with SIMD-accelerated `httparse` (Keep-Alive, pipelining, `Content-Length`, `Transfer-Encoding: chunked`, `Expect: 100-continue`), dispatches synchronously through a pre-compiled `matchit` radix tree, and uses `mimalloc` as the global allocator. Single-column numeric/date/boolean sorting takes Tantivy's zero-allocation `TopDocs::order_by_fast_field` path, and clean read paths skip uncommitted/version `RwLock` checks. Bulk ingest uses `simd_json::BorrowedValue` directly over raw NDJSON slices, parallelizes `TantivyDocument` building across cores, tracks document versions in a packed `FxHashMap<u64, u64>` (skipping `delete_term` for new IDs), and compresses `_source` blocks with Zstd level 1. `src/simd.rs` provides explicit AArch64 NEON / x86_64 SSE2 routines for ASCII whitespace scanning, index-name validation, ASCII lowercasing, and score/metric reductions.

**Concurrency & commits.** The index registry is behind `Arc<RwLock<HashMap<...>>>`. Search and `GET _doc` paths never acquire the `IndexWriter` mutex: `IndexReader` runs with `ReloadPolicy::Manual` for lock-free MVCC reads, while a small per-index uncommitted map gives `GET _doc/{id}` immediate read-your-writes consistency without committing on every write. `_bulk` acquires the writer once and commits once at the end of the batch; single writes become searchable on `_refresh`, `?refresh=true`, or the background `monoio` timer tick.

## Layout

```text
src/
├── main.rs            # mimalloc allocator, env config, multi-core monoio launcher
├── lib.rs
├── simd.rs            # AArch64 NEON / x86_64 SSE2 + simd-json + memchr utilities
├── error.rs           # ES-formatted HTTP error mapping
├── models/mod.rs      # request/response DTOs
├── mapping/mod.rs     # ES mapping -> Tantivy schema & JSON conversion
├── engine/
│   ├── storage.rs     # IndexStorage trait + RamStorage
│   ├── index.rs       # IndexRuntime, ManagedIndex, reader/writer coordination
│   └── manager.rs     # index/alias/template registry & background refresh
├── dsl/
│   ├── mod.rs         # search execution, multi-index merge, _source filtering
│   ├── query.rs       # AST parser, validator, Tantivy query builder
│   ├── sort.rs        # MultiSortCollector (fast-field + _score top-k)
│   └── aggs.rs        # aggregation validation & Tantivy collector bridge
└── api/
    ├── mod.rs         # matchit radix-tree router & synchronous dispatch
    ├── server.rs      # monoio (io_uring/kqueue) + httparse HTTP/1.1 loop
    ├── http.rs        # zero-framework ApiRequest / ApiResponse & framing
    ├── handlers.rs    # core CRUD, refresh, search endpoints
    ├── bulk.rs        # SIMD NDJSON parser & single-commit bulk execution
    └── kibana.rs      # cluster, alias, template, _field_caps, _msearch, _mget
```

## Benchmarks (`doc_count`: 10,000,000)

Measured on Apple M4 (10 cores / 1000% CPU max, 16 GB RAM), `--release` build (`opt-level = 3`, `lto = "thin"`, `SAM_WORKERS=10`, `RUST_LOG=error`, `?pretty=false`), **`doc_count = 10,000,000`** live documents in RAM (`RamDirectory` + Zstd level 1):

| Stage (`doc_count = 10,000,000`) | Throughput | p50 | p95 | p99 | CPU (Avg / Peak) | RSS (Peak / End) | Errors |
|---|---:|---:|---:|---:|---|---|---:|
| **Bulk ingest** (400 × 25k NDJSON, 2.08 GB, `refresh=false` + final `_refresh`) | **247,066 docs/s** (40.5 s) | — | — | — | 332% / 467% | 2,448 MB / 2,392 MB | 0 |
| **Full-text + filter + sort** (`bool` `match` AND + `term` + `range` + `sort price desc`, 32 conns, 10s, 25.7k matches) | **310.3 req/s** | 99.8 ms | 137.8 ms | 161.8 ms | 851% / 929% | 2,505 MB / 2,347 MB | 0% |
| **Heavy aggregations** (`terms` + nested `avg` + `min`/`max`/`sum` + `date_histogram`, 1.25M matched docs, 16 conns, 10s) | **264.9 req/s** | 62.8 ms | 89.1 ms | 102.7 ms | 907% / 921% | 2,351 MB / 2,233 MB | 0% |
| **Point lookup** (`GET /bench/_doc/9500000`, 128 conns, 10s, min: 22.4 µs) | **158,622 req/s** | 0.58 ms | 1.74 ms | 4.72 ms | 613% / 902% | 2,234 MB / 1,650 MB | 0% |
| **Mixed read + write storm** (32 `_search` readers + 8 `PUT _doc` writers + `_refresh`/1s, 10s) | **292.5 read/s** + **11,388 upserts** | 105.1 ms | 151.2 ms | 176.1 ms | 812% / 923% | 1,749 MB / 1,752 MB | 0% |

## Adding persistence (WAL + snapshots / MmapDirectory)

Storage is isolated behind `IndexStorage` in [src/engine/storage.rs](src/engine/storage.rs):

1. **Disk-backed indices:** add an `MmapStorage` implementation returning `Index::open_or_create(MmapDirectory::open(dir)?, schema)`.
2. **WAL & snapshots:** hook an append-only WAL before mutations in `IndexRuntime::{upsert_doc_checked, create_doc, partial_update_doc, delete_doc, execute_bulk_batch}` ([src/engine/index.rs](src/engine/index.rs)), truncate/checkpoint after `writer.commit()`, and persist `IndexMapping` + periodic snapshots for startup replay.
