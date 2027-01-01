# sam_engine

An in-memory search server written in Rust on top of [Tantivy](https://github.com/quickwit-oss/tantivy) and a custom HTTP/1.1 layer over [monoio](https://github.com/bytedance/monoio) (`io_uring` on Linux, `kqueue` on macOS) and [httparse](https://github.com/seanmonstar/httparse).

Single binary, no JVM, runs in RAM by default, and speaks the Elasticsearch REST API and Query DSL — including full-text search, aggregations, SIMD HNSW vector/hybrid search, real-time searchable write buffering, and multi-pod sharding with configurable async/quorum/sync replication.

## Quick start

```bash
cargo run --release
```

Listens on `127.0.0.1:9200` by default. Responses are pretty-printed unless `?pretty=false` is passed.

### 1. Create an index

```bash
curl -X PUT http://127.0.0.1:9200/products \
  -H 'Content-Type: application/json' \
  -d '{
    "mappings": {
      "properties": {
        "title":      { "type": "text", "fields": { "keyword": { "type": "keyword" } } },
        "category":   { "type": "keyword" },
        "price":      { "type": "double" },
        "in_stock":   { "type": "boolean" },
        "created_at": { "type": "date" },
        "embedding":  { "type": "dense_vector", "dims": 4, "similarity": "cosine" }
      }
    }
  }'
```

### 2. Index documents

Single writes are searchable immediately via the in-memory write buffer (no `_refresh` wait):

```bash
curl -X PUT http://127.0.0.1:9200/products/_doc/1 \
  -H 'Content-Type: application/json' \
  -d '{"title":"Rust Search Engine","category":"books","price":49.5,"in_stock":true,"created_at":"2026-01-10T10:00:00Z","embedding":[0.9,0.1,0.0,0.0]}'
```

Or load in bulk with NDJSON (trailing newline required):

```bash
printf '{"index":{"_id":"2"}}\n{"title":"Search Algorithms","category":"books","price":39.0,"in_stock":true,"created_at":"2026-01-20","embedding":[0.8,0.2,0.0,0.0]}\n{"index":{"_id":"3"}}\n{"title":"Mechanical Keyboard","category":"hardware","price":129.99,"in_stock":false,"created_at":"2026-03-01T08:30:00Z","embedding":[0.0,0.0,0.9,0.1]}\n' \
  | curl -X POST http://127.0.0.1:9200/products/_bulk \
      -H 'Content-Type: application/x-ndjson' \
      --data-binary @-
```

### 3. Search, aggregate, or run hybrid vector search

Full-text + filter + sort + aggregations:

```bash
curl -X POST http://127.0.0.1:9200/products/_search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {
      "bool": {
        "must": [{ "match": { "title": { "query": "rust search", "operator": "or" } } }],
        "filter": [{ "range": { "price": { "gte": 30, "lte": 100 } } }]
      }
    },
    "sort": [{ "price": "desc" }],
    "aggs": {
      "by_category": {
        "terms": { "field": "category" },
        "aggs": { "avg_price": { "avg": { "field": "price" } } }
      }
    }
  }'
```

Hybrid BM25 + HNSW kNN with Reciprocal Rank Fusion (`rank.rrf`):

```bash
curl -X POST http://127.0.0.1:9200/products/_search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": { "match": { "title": "rust" } },
    "knn": {
      "field": "embedding",
      "query_vector": [1.0, 0.0, 0.0, 0.0],
      "k": 10,
      "num_candidates": 50,
      "filter": { "term": { "category": "books" } }
    },
    "rank": { "rrf": { "rank_constant": 60 } }
  }'
```

## Cluster mode

Without `SAM_PEERS` or `SAM_DISCOVERY_DNS`, `sam_engine` runs standalone with zero cluster overhead. Set either variable to enable distributed sharding, replication, scatter-gather search, and rebalancing across nodes.

Run 3 nodes locally:

```bash
SAM_NODE_ID=pod-1 SAM_BIND_ADDR=127.0.0.1:9201 SAM_PEERS=127.0.0.1:9202,127.0.0.1:9203 ./target/release/sam_engine
SAM_NODE_ID=pod-2 SAM_BIND_ADDR=127.0.0.1:9202 SAM_PEERS=127.0.0.1:9201,127.0.0.1:9203 ./target/release/sam_engine
SAM_NODE_ID=pod-3 SAM_BIND_ADDR=127.0.0.1:9203 SAM_PEERS=127.0.0.1:9201,127.0.0.1:9202 ./target/release/sam_engine
```

Or on Kubernetes with a Headless Service:

```bash
SAM_NODE_ID=$POD_NAME \
SAM_ADVERTISE_ADDR=$POD_IP:9200 \
SAM_DISCOVERY_DNS=sam-headless.default.svc.cluster.local:9200 \
./sam_engine
```

Create a sharded and replicated index on any node:

```bash
curl -X PUT http://127.0.0.1:9201/orders \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 3,
      "number_of_replicas": 1,
      "replication_mode": "none"
    },
    "mappings": {
      "properties": {
        "title": { "type": "text" },
        "price": { "type": "double" }
      }
    }
  }'
```

- **Shards** split documents across nodes via `hash(routing_or_id) % number_of_shards`.
- **Replicas** keep redundant copies on distinct nodes for failover and local reads. Both primaries and replicas serve reads, always preferring a local copy before touching the network.
- **Rebalancing:** Heartbeats (`/_internal/ping`) gossip index definitions and stream affected shards when nodes join or leave; old copies are dropped only after the new primary finishes syncing. Inspect placement at `GET /_cluster/topology` or trigger manually with `POST /_cluster/rebalance`.

### Durability modes

Write replication can be set cluster-wide (`SAM_DEFAULT_REPLICATION_MODE`), per index (`settings.replication_mode`), or overridden per request via `?durability=none|majority|all` (or `?replication=async|quorum|sync`):

| Mode | Query param | Behavior | Tradeoff |
|---|---|---|---|
| **Async** | `?durability=none` | Primary writes and returns immediately; background queue flushes mini-batches (`2 ms` / `128 ops`) to replicas | Lowest write latency (no replica RTT); last ~2 ms of in-flight writes can be lost if primary dies before flush |
| **Quorum** | `?durability=majority` | Waits for primary + majority of replicas (`(1 + replicas) / 2 + 1`) | Survives pod crash without stalling on a slow minority replica (`replicas >= 2`) |
| **Sync** | `?durability=all` | Waits for primary + all active replicas | Zero replication lag and zero data loss on pod crash; latency follows slowest replica |

```bash
# Fast async replication
curl -X PUT 'http://127.0.0.1:9201/orders/_doc/evt-1?durability=none' -H 'Content-Type: application/json' -d '{"title":"View","price":0}'

# Strict sync replication on the same index
curl -X PUT 'http://127.0.0.1:9201/orders/_doc/ord-9?durability=all' -H 'Content-Type: application/json' -d '{"title":"Order","price":249.99}'
```

## Supported API

- **Endpoints:** `/`, `/{index}`, `_doc`, `_create`, `_update`, `_bulk`, `_search`, `_msearch`, `_mget`, `_count`, `_refresh`, `_forcemerge`, `_delete_by_query`, `_reindex`, `_mapping`, `_settings`, `_alias`/`_aliases`, `_template`/`_index_template`, `_field_caps`, `_cat/*`, `_cluster/{health,settings,state,stats,topology,rebalance}`, `_nodes`, `/_metrics` (Prometheus).
- **Field types:** `text` (with multi-fields), `keyword`, `long`, `integer`, `float`, `double`, `boolean`, `date` (RFC 3339, `YYYY-MM-DD`, epoch millis, `now-15m` math), `dense_vector` (`cosine`, `dot_product`, `l2_norm`, HNSW `m`/`ef_construction`), nested `properties` (dotted paths), and `_source: { enabled: false }`.
- **Queries:** `match_all`, `match_none`, `match`, `match_phrase`, `multi_match`, `term`, `terms`, `ids`, `prefix`, `wildcard`, `query_string`, `simple_query_string`, `range`, `bool` (`must`, `filter`, `should`, `must_not`, `minimum_should_match`), `exists`, `nested` (flattened), `knn` (pre-filtered & multi-vector), and `rank.rrf`.
- **Aggregations & sorting:** `terms` (with nested sub-aggs), `date_histogram`, `histogram`, `avg`, `min`, `max`, `sum`, `stats`; multi-column `sort`, `from`/`size`, `_source` includes/excludes, `docvalue_fields`.
- **Error handling:** Unsupported queries, unknown fields in strict mode, or sorting on non-fast fields return explicit `400` Elasticsearch-format errors rather than silently dropping clauses.

**Not implemented:** Raft consensus, Painless scripting, block-join `nested`/`has_child`/`has_parent`, `fuzzy`/`regexp`, `cardinality`/`percentiles`/`composite` aggs, `highlight`, `scroll`, `search_after`.

## Configuration

### Core

| Variable | Default | Description |
|---|---|---|
| `SAM_BIND_ADDR` | `127.0.0.1:9200` | Listen address |
| `SAM_WORKERS` | CPU count | Thread-per-core `monoio` workers |
| `SAM_REFRESH_INTERVAL_MS` | `1000` | Background commit interval (`0` disables) |
| `SAM_SEARCHABLE_WRITE_BUFFER` | `true` | Make uncommitted writes immediately searchable (`false` for classic NRT) |
| `SAM_WRITER_HEAP_BYTES` | `15000000` | Per-index Tantivy writer heap budget (min 15 MB) |
| `SAM_QUERY_CACHE_MAX_ENTRIES` | `1024` | Sharded query cache capacity (`0` disables) |
| `SAM_NODE_NAME` / `SAM_CLUSTER_NAME` | `sam-node-1` / `sam-cluster` | Node and cluster identifiers |
| `RUST_LOG` | `info` | Tracing filter |

### Cluster

| Variable | Default | Description |
|---|---|---|
| `SAM_PEERS` | — | Comma-separated peer `host:port` list |
| `SAM_DISCOVERY_DNS` | — | Kubernetes Headless Service `host:port` for DNS discovery |
| `SAM_NODE_ID` / `SAM_ADVERTISE_ADDR` | node name / bind addr | Node identity and peer-reachable address |
| `SAM_DEFAULT_REPLICATION_MODE` | `all` | Default write durability (`none`, `majority`, `all`) |
| `SAM_CLUSTER_SECRET` | — | Shared `X-Sam-Cluster-Secret` header for `/_internal/*` RPCs |
| `SAM_HEARTBEAT_INTERVAL_MS` / `SAM_PEER_TIMEOUT_MS` / `SAM_REBALANCE_DELAY_MS` | `500` / `2500` / `1200` | Membership & rebalance timing |
| `SAM_ASYNC_REPL_FLUSH_MS` / `SAM_ASYNC_REPL_BATCH_SIZE` | `2` / `128` | Async mini-batch flush window & batch size |

### Auth

| Variable | Default | Description |
|---|---|---|
| `SAM_API_KEY` | — | Comma-separated API keys (`Authorization: ApiKey`, `Bearer`, or `X-API-Key`) |
| `SAM_BASIC_AUTH` | — | Comma-separated `user:password` pairs |
| `SAM_METRICS_PUBLIC` | `false` | Allow unauthenticated `/_metrics` scraping when auth is enabled |

## How it works

- **HTTP & SIMD hot path:** Thread-per-core `monoio` reactors (`io_uring` + `SO_REUSEPORT` on Linux, round-robin `kqueue` dispatch on macOS), reusable Keep-Alive buffers, `httparse`, `matchit` radix routing, `gzip`/`zstd` compression, and `mimalloc`. Compact `_search` (`?pretty=false`) and `GET _doc` splice raw stored `_source` bytes directly with `itoa`/`ryu` without allocating `serde_json::Value` trees. `src/simd.rs` implements AArch64 NEON / x86_64 SSE2 routines for vector distances, string checks, and score reductions.
- **Searchable write buffer:** Uncommitted single-doc writes and normal `_bulk?refresh=false` batches are staged in RAM and overlaid on top of committed Tantivy segments (`MustNot(TermSetQuery)` shadows updated/deleted IDs). Clean indices (`dirty == false`) skip the overlay with a single atomic load.
- **Filter cache & vector index:** A 16-way sharded per-segment `Sparse`/`Dense` bitset cache (`src/engine/filter_cache.rs`) accelerates repeated `bool.filter` clauses across varying queries. `dense_vector` fields use a contiguous SIMD HNSW index (`src/vector/mod.rs`) with O(1) `_id_hash` bitmask pre-filtering.
- **Persistence hook:** Storage is isolated behind `IndexStorage` ([src/engine/storage.rs](src/engine/storage.rs)) so `MmapDirectory` or a WAL + snapshot layer can be plugged in without touching the query or HTTP layers.

## Benchmarks

Measured on Apple M4 (10 cores, 16 GB RAM), `--release`, `RUST_LOG=error`, `?pretty=false`.

### Standalone (`10,000,000` docs in RAM, `SAM_WORKERS=10`)

| Workload (`doc_count = 10,000,000`) | Throughput | p50 | p95 | p99 | RSS (End) |
|---|---:|---:|---:|---:|---:|
| **Bulk ingest** (`_source: true`, 400 × 25k NDJSON, 2.08 GB) | **241,474 docs/s** (41.4 s) | — | — | — | 2,073 MB |
| **Bulk ingest** (`_source.enabled: false`) | **231,460 docs/s** (43.2 s) | — | — | — | 1,941 MB |
| **Full-text + filter + sort** (uncached, 32 conns) | **310 req/s** | 98.9 ms | 136.8 ms | 152.6 ms | 2,705 MB |
| **Full-text + filter + sort** (`QueryCache`, 32 conns) | **155,770 req/s** | 0.11 ms | 0.43 ms | 1.67 ms | 2,104 MB |
| **Heavy aggregations** (uncached, 1.25M matched, 16 conns) | **253 req/s** | 65.4 ms | 94.9 ms | 114.4 ms | 1,983 MB |
| **Heavy aggregations** (`QueryCache`, 16 conns) | **127,634 req/s** | 0.10 ms | 0.24 ms | 0.51 ms | 2,104 MB |
| **Point lookup** (`GET /bench/_doc/9500000`, 128 conns) | **159,933 req/s** | 0.63 ms | 1.67 ms | 3.38 ms | 1,966 MB |

### Cluster scaling: 1 Pod vs 3 Pods (`600,000` docs, uncached, `SAM_WORKERS=3`/pod, 18 conns)

| Workload (`600,000` docs, uncached) | 1 Pod (`1s/0r`) | 3 Pods (`3s/0r`) | 3 Pods HA (`3s/1r`) |
|---|---:|---:|---:|
| **Bulk ingest** (`600k` NDJSON) | 519,218 docs/s (`1.16 s`) | **698,943 docs/s (`0.86 s`)** | 276,572 docs/s (`2.17 s`, async) |
| **Point lookup** (`GET _doc`) | 138,514 req/s (`p99: 0.33 ms`) | 96,775 req/s (`p99: 0.42 ms`) | **128,289 req/s (`p99: 0.38 ms`)** |
| **Full-text + filter + sort** | 14,826 req/s (`p50: 1.20 ms`) | 13,825 req/s (`p50: 1.21 ms`) | **15,754 req/s (`p50: 1.02 ms`, `p99: 3.47 ms`)** |
| **Heavy aggregations** | 2,810 req/s (`p50: 6.32 ms`) | 4,284 req/s (`p50: 4.01 ms`, `p99: 9.67 ms`) | **4,685 req/s (`p50: 3.00 ms`)** |
| **Live single-doc writes** (`6 conns`) | 19,027/s (`p50: 0.27 ms`) | **18,484/s (`p50: 0.28 ms`)** | `none`: **17,130/s (`0.30 ms`)** / `all`: 16,778/s |
| **RSS per pod** | 564 MB | **469–491 MB / pod** | 699–760 MB / pod |

*Single-doc replication on 2 pods (`2s/1r`, loopback): `?durability=none` **11,457 writes/s** (`p50: 0.074 ms`) vs `?durability=all` **7,222 writes/s** (`p50: 0.140 ms`).*

## Kibana & testing

Run the full test suite (unit + integration + live multi-pod cluster tests):

```bash
cargo test
```

To attach Kibana (Dev Tools, Index Patterns, Discover) via the included [docker-compose.yml](docker-compose.yml):

```bash
SAM_BIND_ADDR=0.0.0.0:9200 cargo run --release
docker compose up -d
```
