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
- `SAM_SEARCHABLE_WRITE_BUFFER` — make uncommitted writes immediately visible in `_search`, `_count`, `aggs`, and filtered `knn` before `_refresh` with zero overhead on clean indices (default `true`; set to `false` or `0` for classic NRT)
- `SAM_PEERS` — optional comma-separated peer addresses (`host:port`) to enable multi-pod distributed sharding & replication (omit for standalone zero-overhead mode)
- `SAM_DISCOVERY_DNS` — optional Kubernetes Headless Service DNS (`svc.ns.svc.cluster.local:9200`) for automatic pod discovery
- `SAM_NODE_ID` / `SAM_ADVERTISE_ADDR` — node identifier and peer-reachable address in cluster mode
- `SAM_DEFAULT_REPLICATION_MODE` (or `SAM_DEFAULT_DURABILITY`) — default write durability across replicas: `none`/`async` (Couchbase-style fire-and-forget mini-batch replication), `majority`/`quorum`, or `all`/`sync` (default `all`; overridable per index via `settings.replication_mode` or per request via `?durability=none|majority|all`)
- `SAM_CLUSTER_SECRET` — optional shared secret header (`X-Sam-Cluster-Secret`) protecting internal `/_internal/*` peer RPCs
- `SAM_HEARTBEAT_INTERVAL_MS` / `SAM_PEER_TIMEOUT_MS` / `SAM_REBALANCE_DELAY_MS` — cluster health & throttled rebalance timing (defaults `500` / `2500` / `1200` ms)
- `SAM_ASYNC_REPL_FLUSH_MS` / `SAM_ASYNC_REPL_BATCH_SIZE` — async mini-batch replicator flush interval & batch threshold (defaults `2` ms / `128` ops)
- `SAM_WRITER_HEAP_BYTES` — per-index Tantivy `IndexWriter` heap budget in bytes, minimum 15 MB (default `15000000`)
- `SAM_QUERY_CACHE_MAX_ENTRIES` — maximum cached search responses across all shards; `0` disables the query cache (default `1024`)
- `SAM_API_KEY` — optional comma-separated API keys (accepted via `Authorization: ApiKey <key>`, `Authorization: Bearer <key>`, or `X-API-Key: <key>`)
- `SAM_BASIC_AUTH` — optional comma-separated `user:password` pairs for HTTP Basic Auth
- `SAM_METRICS_PUBLIC` — set to `true` or `1` to allow unauthenticated scraping of `/_metrics` when auth is enabled (default `false`)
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

## Multi-pod cluster mode (sharding, replication & durability)

When `SAM_PEERS` (or `SAM_DISCOVERY_DNS` for Kubernetes Headless Services) is unset, `sam_engine` runs in standalone mode with zero cluster overhead. Setting either variable enables distributed sharding, replication, scatter-gather search, and throttled rebalancing across pods.

Start a 3-pod cluster locally:

```bash
# Pod 1
SAM_NODE_ID=pod-1 SAM_BIND_ADDR=127.0.0.1:9201 SAM_PEERS=127.0.0.1:9202,127.0.0.1:9203 ./target/release/sam_engine

# Pod 2
SAM_NODE_ID=pod-2 SAM_BIND_ADDR=127.0.0.1:9202 SAM_PEERS=127.0.0.1:9201,127.0.0.1:9203 ./target/release/sam_engine

# Pod 3
SAM_NODE_ID=pod-3 SAM_BIND_ADDR=127.0.0.1:9203 SAM_PEERS=127.0.0.1:9201,127.0.0.1:9202 ./target/release/sam_engine
```

For Kubernetes, point every pod at a Headless Service instead of listing static IPs:

```bash
SAM_NODE_ID=$POD_NAME \
SAM_ADVERTISE_ADDR=$POD_IP:9200 \
SAM_DISCOVERY_DNS=sam-headless.default.svc.cluster.local:9200 \
./sam_engine
```

Create a sharded and replicated index on any pod (metadata is synced to all peers automatically):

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
        "category": { "type": "keyword" },
        "price": { "type": "double" }
      }
    }
  }'
```

- **Shards (`number_of_shards`)** split the dataset horizontally across pods via `hash(routing_or_id) % number_of_shards` so RAM and query CPU scale out.
- **Replicas (`number_of_replicas`)** keep redundant copies of each shard on distinct pods for failover and local read affinity. Both primary and replica copies serve reads (`GET _doc`, `_search`, `_count`), always preferring a local copy on the receiving pod before going over the network.
- **Rebalancing:** When pods join or leave, heartbeat gossip (`/_internal/ping`) propagates index metadata and streams affected shards in throttled chunks (`/_internal/shard/.../_export`). Old copies are only reclaimed after the new primary confirms sync. Inspect live placement via `GET /_cluster/topology` or trigger an immediate pass via `POST /_cluster/rebalance`.

### Durability / replication modes

Unlike Elasticsearch (which only replicates synchronously), write durability can be configured globally (`SAM_DEFAULT_REPLICATION_MODE`), per index (`settings.replication_mode`), or overridden per request via `?durability=none|majority|all` (aliases: `?replication=async|quorum|sync`):

| Mode | Query param | Ack guarantee | Replication behavior | Tradeoff |
|---|---|---|---|---|
| **Async** *(Couchbase `None`)* | `?durability=none` | Primary only | Primary returns immediately; background queue flushes mini-batches (`2 ms` / `128 ops`) to replicas | Lowest write latency (no replica RTT); last ~2 ms of in-flight writes can be lost if primary crashes before flush |
| **Quorum** | `?durability=majority` | Majority (`(1 + replicas) / 2 + 1`) | Parallel replica fan-out; returns once a majority acks | Survives single-pod failure without stalling on a slow minority replica (`replicas >= 2`) |
| **Sync** *(ES default)* | `?durability=all` | Primary + all active replicas | Parallel replica fan-out; waits for every active replica | Zero replication lag and zero data loss on pod crash; latency bound by slowest replica RTT |

Example per-request overrides on the same index:

```bash
# Fire-and-forget async mini-batch replication (primary writes and returns immediately)
curl -X PUT 'http://127.0.0.1:9201/orders/_doc/evt-1?durability=none' \
  -H 'Content-Type: application/json' \
  -d '{"title":"Page view","category":"events","price":0}'

# Strict synchronous replication across all replicas for critical writes
curl -X PUT 'http://127.0.0.1:9201/orders/_doc/ord-99?durability=all' \
  -H 'Content-Type: application/json' \
  -d '{"title":"Paid order","category":"orders","price":249.99}'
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

- Core: `GET /`, `PUT/GET/HEAD/DELETE /{index}`, `POST/GET /{index}/_refresh`, `POST/GET /_refresh`, `POST /{index}/_forcemerge`, `POST /_forcemerge`
- Documents: `PUT/POST /{index}/_doc/{id}`, `POST /{index}/_doc`, `GET/HEAD/DELETE /{index}/_doc/{id}`, `GET /{index}/_doc/{id}/_source`, `PUT/POST /{index}/_create/{id}`, `POST /{index}/_update/{id}`, `POST /_mget`, `POST /{index}/_mget`
- Bulk & Search: `POST /{index}/_bulk`, `POST /_bulk`, `POST/GET /{index}/_search`, `POST/GET /_search`, `POST /_msearch`, `POST /{index}/_msearch`, `POST/GET /{index}/_count`, `POST/GET /_count`, `POST /{index}/_delete_by_query`, `POST /_reindex`
- Observability & Metadata: `GET /_metrics` (Prometheus text exposition), `/_nodes`, `/_cluster/{health,settings,state,stats,topology}`, `POST /_cluster/rebalance`, `/_aliases`, `/_alias`, `/{index}/_alias`, `/{index}/_mapping`, `/{index}/_settings`, `/_template`, `/_index_template`, `/_field_caps`, `/{index}/_field_caps`, `/_cat/{indices,templates,aliases,health}`

### Mapping types

`text` (with `fields` multi-fields), `keyword`, `long`, `integer`, `float`, `double`, `boolean`, `date` (RFC 3339, `YYYY-MM-DD`, `YYYY-MM-DD HH:MM:SS`, epoch millis, and basic `now-15m` date math), `dense_vector` (`dims: 1..=4096`, `similarity: cosine | dot_product | l2_norm`, optional HNSW `index_options: { m, ef_construction }`), plus nested `properties` flattened via dotted paths (e.g. `meta.brand`) and `"_source": { "enabled": false }` for search/aggregation-only indices with minimal RAM usage.

### Query DSL

- Queries: `match_all`, `match_none`, `match` (`or`/`and`), `match_phrase`, `multi_match`, `term`, `terms`, `ids`, `prefix`, `wildcard`, `query_string`, `simple_query_string`, `range` (`gt`/`gte`/`lt`/`lte`), `bool` (`must`/`filter`/`should`/`must_not`/`minimum_should_match`), `exists`, `nested` (flattened evaluation)
- Vector & Hybrid Search: top-level `knn` (single or multi-vector, SIMD HNSW + exact scan, pre-filtering via `knn.filter`, `cosine` / `dot_product` / `l2_norm`), plus hybrid BM25 + `knn` fusion (weighted sum or Reciprocal Rank Fusion via `rank.rrf`)
- Pagination & sorting: `from`, `size`, multi-column `sort` on `_score` and any fast field (`keyword`, numeric, `boolean`, `date`)
- Field projection: `_source` (`true`, `false`, field list, `{ includes, excludes }` with wildcards), `docvalue_fields`
- Aggregations (`aggs` / `aggregations`): `terms` (with nested sub-aggregations), `date_histogram`, `histogram`, `avg`, `min`, `max`, `sum`, `stats`

Unsupported query types, unknown fields on user indices, or sorting/aggregating on non-fast fields return explicit `400` Elasticsearch-shaped errors (`parsing_exception`, `illegal_argument_exception`, `strict_dynamic_mapping_exception`) rather than silently returning empty hits.

### Not implemented

- Raft consensus / cross-datacenter WAN replication (cluster metadata currently uses deterministic hash placement + heartbeat gossip)
- Painless scripting (`script_fields` with scripts)
- True Lucene block-join `nested` / `has_child` / `has_parent`
- Additional query types: `fuzzy`, `regexp`
- Additional aggregation types beyond the list above: `cardinality`, `percentiles`, `composite`
- `highlight`, `scroll`, `search_after`

## Design notes

**Immutable schema & unknown fields.** Tantivy schemas cannot be altered after index creation.
- If `PUT /{index}` includes `mappings.properties`, the Tantivy index is created immediately.
- If omitted, the index stays in a pending state and infers its schema from the first indexed document (strings become `text` + `.keyword`, matching Elasticsearch).
- Once frozen, unknown fields follow `mappings.dynamic`: `"strict"` rejects them with `400` (unless under a subtree explicitly marked `dynamic: true/false` or `enabled: false`); `false` (default) preserves them verbatim inside `_source` without indexing them.

**Internal fields & fast fields.** Every schema includes `_id` (`STRING | STORED`), `_source` (`STORED` raw JSON to avoid type loss), and `_field_names` (`STRING`, storing all present non-null field paths so `exists` works across all types including `text`). All non-`text` fields are indexed with `FAST`, so sorting (`MultiSortCollector`) and aggregations read directly from columnar storage without touching `_source`.

**HTTP, compression, caching & SIMD hot paths.** Instead of a generic framework + Tower middleware stack, `sam_engine` runs a thread-per-core `monoio` worker pool (`io_uring` + `SO_REUSEPORT` on Linux; round-robin multi-core connection dispatch over `kqueue` on macOS/BSD, with `TCP_NODELAY`), reuses read/write buffers per Keep-Alive connection, parses HTTP/1.1 with SIMD-accelerated `httparse` (Keep-Alive, pipelining, `Content-Length`, `Transfer-Encoding: chunked`, `Expect: 100-continue`, `gzip`/`zstd` request decompression and response compression), dispatches synchronously through a pre-compiled `matchit` radix tree, and uses `mimalloc` as the global allocator. Single-index compact `_search` (`?pretty=false`) writes JSON directly into a byte buffer with `itoa`/`ryu` and splices stored `_source` bytes verbatim without intermediate `serde_json::Value` trees; repeated queries against unchanged index generations are served from a sharded segment-generation-aware `QueryCache`. Single-column numeric/date/boolean sorting takes Tantivy's zero-allocation `TopDocs::order_by_fast_field` path, and clean read paths skip uncommitted/version `RwLock` checks. Bulk ingest uses `simd_json::BorrowedValue` directly over raw NDJSON slices, parallelizes `TantivyDocument` building across cores, tracks document versions in a packed `FxHashMap<u64, u64>` (skipping `delete_term` for new IDs), and compresses `_source` blocks with Zstd level 1 (or skips storing `_source` completely when `_source.enabled` is `false`). `src/simd.rs` provides explicit AArch64 NEON / x86_64 SSE2 routines for ASCII whitespace scanning, index-name validation, ASCII lowercasing, and score/metric reductions.

**Concurrency, commits & searchable write buffer.** The index registry is behind `Arc<RwLock<HashMap<...>>>`. Search and `GET _doc` paths never acquire the `IndexWriter` mutex: `IndexReader` runs with `ReloadPolicy::Manual` for lock-free MVCC reads. Uncommitted single-document writes (`PUT/POST _doc`, `_create`, `_update`, `DELETE _doc`) and moderate `_bulk?refresh=false` batches are staged in a per-index in-memory write buffer that makes them immediately visible to `GET _doc`, `_search`, `_count`, `aggs`, and filtered `knn` (0 ms visibility latency) without forcing Tantivy commits. Committed segments exclude shadowed/deleted `_id`s via `MustNot(TermSetQuery)` while matching uncommitted documents are evaluated directly in RAM and merged in exact sort/score order. When an index is clean (`dirty == false`), the write-buffer overlay is skipped via a single atomic load (0 ns overhead). Streaming bulk loads above the buffer threshold stay flat in RAM and become searchable on `_refresh` or the background `monoio` timer tick. Set `SAM_SEARCHABLE_WRITE_BUFFER=false` to disable real-time search overlay.

**Multi-pod sharding, durability replication & rebalancing.** When `SAM_PEERS` or `SAM_DISCOVERY_DNS` is configured, `ClusterCoordinator` ([src/cluster/mod.rs](src/cluster/mod.rs)) enables distributed multi-pod mode; when unset, standalone mode skips cluster routing completely (0 ns overhead). Each index accepts `settings.number_of_shards`, `settings.number_of_replicas`, and `settings.replication_mode` (`none`/`majority`/`all`). Documents route deterministically via `hash(routing_or_id) % number_of_shards`, reads prefer local primary/replica copies with zero network hops, and `_search`/`_count`/`aggs`/`knn` scatter-gather in parallel across shard owners with exact global sorting, pagination, and weighted aggregation merging. Writes support Couchbase-style `?durability=none` (`async` mini-batch background replication with sub-millisecond primary response), `?durability=majority` (`quorum`), and `?durability=all` (`sync`). When pods join or leave, heartbeat gossip syncs index metadata and streams affected shards in throttled chunks before reclaiming stale copies.

## Layout

```text
src/
├── main.rs            # mimalloc allocator, env config, multi-core monoio launcher
├── lib.rs
├── simd.rs            # AArch64 NEON / x86_64 SSE2 (dot/L2/string/stats) + simd-json + memchr
├── vector/mod.rs      # contiguous SIMD HNSW + exact-scan dense_vector index
├── cluster/
│   ├── mod.rs         # ClusterCoordinator, heartbeat gossip, routing & throttled shard rebalance
│   ├── topology.rs    # DurabilityLevel (none/majority/all), ClusterConfig, deterministic placement
│   ├── transport.rs   # pooled HTTP/1.1 keep-alive inter-pod RPC client
│   ├── replicator.rs  # async mini-batch queue + parallel quorum/sync fan-out
│   └── scatter.rs     # distributed _search hit sorting & weighted aggregation merger
├── error.rs           # ES-formatted HTTP error mapping
├── models/mod.rs      # request/response DTOs
├── mapping/mod.rs     # ES mapping -> Tantivy schema & JSON conversion
├── engine/
│   ├── cache.rs        # sharded segment-generation-aware query response cache
│   ├── filter_cache.rs # sharded per-segment Sparse/Dense filter bitset cache
│   ├── storage.rs      # IndexStorage trait + RamStorage
│   ├── index.rs       # IndexRuntime, ManagedIndex, reader/writer coordination, _forcemerge
│   └── manager.rs     # index/alias/template registry & background refresh
├── dsl/
│   ├── mod.rs         # search execution, zero-Value JSON writer, multi-index merge, _source filtering
│   ├── buffer.rs      # real-time searchable write-buffer query evaluator, sorter & agg merger
│   ├── query.rs       # AST parser, validator, Tantivy query builder
│   ├── sort.rs        # MultiSortCollector (fast-field + _score top-k)
│   └── aggs.rs        # aggregation validation & Tantivy collector bridge
└── api/
    ├── mod.rs         # matchit radix-tree router, auth gate, metrics recording
    ├── auth.rs        # optional constant-time API Key & Basic Auth
    ├── compression.rs # HTTP gzip & zstd request decompression / response compression
    ├── metrics.rs     # lock-free Prometheus /_metrics exporter & live RSS
    ├── server.rs      # monoio (io_uring/kqueue) + httparse HTTP/1.1 loop
    ├── http.rs        # zero-framework ApiRequest / ApiResponse & framing
    ├── handlers.rs    # core CRUD, refresh, forcemerge, cached search endpoints
    ├── cluster_api.rs # internal /_internal/* shard RPCs, /_cluster/topology & /_cluster/rebalance
    ├── bulk.rs        # SIMD NDJSON parser & single-commit bulk execution
    └── kibana.rs      # cluster, alias, template, _field_caps, _msearch, _mget
```

## Benchmarks (`doc_count`: 10,000,000)

Measured on Apple M4 (10 cores / 1000% CPU max, 16 GB RAM), `--release` build (`opt-level = 3`, `lto = "thin"`, `SAM_WORKERS=10`, `RUST_LOG=error`, `?pretty=false`), **`doc_count = 10,000,000`** live documents in RAM (`RamDirectory` + Zstd level 1):

| Stage (`doc_count = 10,000,000`) | Throughput | p50 | p95 | p99 | CPU (Avg / Peak) | RSS (Peak / End) | Errors |
|---|---:|---:|---:|---:|---|---|---:|
| **Bulk ingest** (`_source: true`, 400 × 25k NDJSON, 2.08 GB, `refresh=false` + `_refresh`) | **241,474 docs/s** (41.4 s) | — | — | — | 345% / 478% | 2,234 MB / 2,073 MB | 0 |
| **Bulk ingest** (`_source.enabled: false`, same 10M NDJSON) | **231,460 docs/s** (43.2 s) | — | — | — | 338% / 457% | 1,941 MB / 1,941 MB | 0 |
| **Full-text + filter + sort (uncached)** (`bool` `match` AND + `term` + `range` + `sort price desc`, 32 conns, 10s) | **310.0 req/s** | 98.9 ms | 136.8 ms | 152.6 ms | 874% / 968% | 2,705 MB / 2,705 MB | 0% |
| **Full-text + filter + sort (cached)** (same query, `QueryCache` enabled, 32 conns, 10s) | **155,770 req/s** | 0.11 ms | 0.43 ms | 1.67 ms | 426% / 516% | 2,104 MB / 2,104 MB | 0% |
| **Heavy aggregations (uncached)** (`terms` + nested `avg` + `min`/`max`/`sum` + `date_histogram`, 1.25M matched, 16 conns, 10s) | **253.0 req/s** | 65.4 ms | 94.9 ms | 114.4 ms | 910% / 977% | 2,613 MB / 1,983 MB | 0% |
| **Heavy aggregations (cached)** (same aggs, `QueryCache` enabled, 16 conns, 10s) | **127,634 req/s** | 0.10 ms | 0.24 ms | 0.51 ms | 453% / 496% | 2,104 MB / 2,104 MB | 0% |
| **Point lookup** (`GET /bench/_doc/9500000`, 128 conns, 10s) | **159,933 req/s** | 0.63 ms | 1.67 ms | 3.38 ms | 674% / 934% | 1,984 MB / 1,966 MB | 0% |
| **Mixed read + write storm** (32 uncached `_search` readers + 8 `PUT _doc` writers + `_refresh`/1s, 10s) | **297.1 read/s** + **12,391 upserts** | 103.5 ms | 147.4 ms | 171.5 ms | 824% / 969% | 2,012 MB / 2,012 MB | 0% |

### Cluster scaling: 1 Pod vs 3 Pods (`doc_count`: 600,000, uncached)

Measured on the same Apple M4 (`--release`, `SAM_WORKERS=3` per pod, `SAM_QUERY_CACHE_MAX_ENTRIES=0`, `?pretty=false`, 18 total concurrent connections distributed evenly across pods):

| Workload (`600,000` docs, uncached) | 1 Pod Standalone (`1s/0r`) | 3 Pods Sharded (`3s/0r`) | 3 Pods HA (`3s/1r`) |
|---|---:|---:|---:|
| **Point lookup** (`GET _doc`) | 137,037 req/s (`p50: 0.11 ms`) | 84,447 req/s (`p50: 0.21 ms`) | **129,748 req/s (`p50: 0.13 ms`)** |
| **Full-text + filter + sort** | 14,643 req/s (`p50: 1.21 ms`, `p99: 1.66 ms`) | 11,304 req/s (`p50: 1.42 ms`, `p99: 4.91 ms`) | **14,785 req/s (`p50: 1.01 ms`, `p99: 4.76 ms`)** |
| **Heavy aggregations** (`terms` + nested `avg`/`max`/`sum`) | 2,796 req/s (`p50: 6.31 ms`, `p99: 7.75 ms`) | 3,502 req/s (`p50: 4.66 ms`, `p99: 14.6 ms`) | **4,354 req/s (`p50: 3.27 ms`, `p99: 19.8 ms`)** |
| **RSS per pod** | 560 MB | **409–429 MB / pod** | 675–723 MB / pod |
| **Single-doc writes (2 pods, `2s/1r`, loopback)** | — | — | `durability=none`: **11,457/s (`p50: 0.074 ms`)** vs `all`: 7,222/s (`p50: 0.140 ms`) |

## Adding persistence (WAL + snapshots / MmapDirectory)

Storage is isolated behind `IndexStorage` in [src/engine/storage.rs](src/engine/storage.rs):

1. **Disk-backed indices:** add an `MmapStorage` implementation returning `Index::open_or_create(MmapDirectory::open(dir)?, schema)`.
2. **WAL & snapshots:** hook an append-only WAL before mutations in `IndexRuntime::{upsert_doc_checked, create_doc, partial_update_doc, delete_doc, execute_bulk_batch}` ([src/engine/index.rs](src/engine/index.rs)), truncate/checkpoint after `writer.commit()`, and persist `IndexMapping` + periodic snapshots for startup replay.
