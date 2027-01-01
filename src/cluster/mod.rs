//! Multi-pod distributed sharding, configurable replication (`none`/`majority`/`all`),
//! peer discovery (static `SAM_PEERS` + Kubernetes Headless DNS), scatter-gather search,
//! and throttled shard rebalancing.
//!
//! When neither `SAM_PEERS` nor `SAM_DISCOVERY_DNS` is configured, `ClusterCoordinator` is not
//! instantiated and `sam_engine` runs in standalone mode with zero overhead.

pub mod replicator;
pub mod scatter;
pub mod topology;
pub mod transport;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::ToSocketAddrs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

type ScatterJob = Box<dyn FnOnce() + Send + 'static>;

/// Pre-spawned worker pool for parallel remote shard RPCs during scatter-gather `_search`
/// and `_count`, eliminating per-query `pthread_create` overhead and p99 tail spikes.
struct ScatterPool {
    tx: flume::Sender<ScatterJob>,
}

impl ScatterPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ScatterPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(8, 32))
                .unwrap_or(16);
            let (tx, rx) = flume::bounded::<ScatterJob>(4096);
            for idx in 0..num_threads {
                let rx_c = rx.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("sam-scatter-{idx}"))
                    .spawn(move || {
                        while let Ok(job) = rx_c.recv() {
                            job();
                        }
                    });
            }
            Self { tx }
        })
    }

    #[inline]
    fn spawn<F, R>(&self, f: F) -> flume::Receiver<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (done_tx, done_rx) = flume::bounded::<R>(1);
        let job: ScatterJob = Box::new(move || {
            let res = f();
            let _ = done_tx.send(res);
        });
        if let Err(err) = self.tx.try_send(job) {
            // Queue saturated: run inline without blocking or dropping
            (err.into_inner())();
        }
        done_rx
    }
}

use chrono::Utc;
use fxhash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use simd_json::prelude::*;
use tracing::{debug, info, warn};

use crate::api::bulk::execute_bulk_on_managed_shard;
use crate::cluster::replicator::{url_encode_segment, ReplicationStatsSnapshot, Replicator};
use crate::cluster::scatter::merge_shard_search_responses;
use crate::cluster::topology::{
    compute_shard_assignments, normalize_addr, route_shard, ClusterConfig, ClusterIndexMeta,
    DurabilityLevel, NodeInfo, ShardAssignment,
};
use crate::cluster::transport::PeerTransport;
use crate::dsl::{empty_search_response, execute_search, parse_search_request, ParsedSearchRequest};
use crate::engine::manager::{validate_index_name, wildcard_match};
use crate::engine::{ConcurrencyCheck, DocMeta, Engine};
use crate::error::{EngineError, EngineResult, ErrorBody};
use crate::models::{
    BulkItemResult, BulkResponse, CreateIndexRequest, DeleteDocResponse, IndexDocResponse,
    SearchResponse, ShardsInfo,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingPayload {
    pub node_id: String,
    pub advertise_addr: String,
    pub cluster_name: String,
    pub indices: Vec<ClusterIndexMeta>,
    /// `(index_name, shard_id)` pairs that are locally hosted and ready/synced on this node.
    pub hosted_shards: Vec<(String, u32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportPageResponse {
    pub docs: Vec<(String, String)>,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterStatsView {
    pub node_id: String,
    pub advertise_addr: String,
    pub default_durability: String,
    pub alive_nodes: usize,
    pub total_nodes: usize,
    pub rebalance_runs: u64,
    pub rebalanced_docs: u64,
    pub replication: ReplicationStatsSnapshot,
}

/// Pre-computed immutable routing entry for a single active logical index.
/// Avoids cloning `ClusterIndexMeta` / `CreateIndexRequest` or re-sorting peer lists on hot paths.
#[derive(Debug, Clone)]
pub struct CachedIndexRoute {
    pub meta: Arc<ClusterIndexMeta>,
    pub assignments: Vec<ShardAssignment>,
    pub is_local_owner: Vec<bool>,
    pub is_local_primary: Vec<bool>,
}

/// Snapshot of pre-computed shard routes across all active indices.
#[derive(Debug, Default)]
pub struct RoutingTable {
    pub by_name: FxHashMap<String, Arc<CachedIndexRoute>>,
}

/// Coordinates multi-pod membership, shard routing, durability replication, scatter-gather search,
/// and throttled rebalancing across peer nodes.
pub struct ClusterCoordinator {
    pub config: ClusterConfig,
    engine: Arc<Engine>,
    transport: Arc<PeerTransport>,
    pub replicator: Replicator,
    peers: RwLock<BTreeMap<String, NodeInfo>>,
    /// Peer address -> set of `(index, shard_id)` hosted & synced on that peer (updated by ping).
    peer_shards: RwLock<HashMap<String, HashSet<(String, u32)>>>,
    /// Cluster-wide logical index definitions (including tombstones for deletes).
    indices: RwLock<BTreeMap<String, ClusterIndexMeta>>,
    /// Pre-computed immutable routing snapshot refreshed only when membership or index metadata changes.
    routing_table: RwLock<Arc<RoutingTable>>,
    /// Local `(index, shard_id)` pairs that are populated/synced and safe to serve & export.
    synced_shards: RwLock<HashSet<(String, u32)>>,
    epoch_counter: AtomicU64,
    read_rr: AtomicU64,
    rebalance_runs: AtomicU64,
    rebalanced_docs: AtomicU64,
    shutdown: Arc<AtomicBool>,
}

impl ClusterCoordinator {
    pub fn start(engine: Arc<Engine>, config: ClusterConfig) -> Arc<Self> {
        let transport = Arc::new(PeerTransport::new(config.cluster_secret.clone()));
        let replicator = Replicator::start(
            Arc::clone(&transport),
            config.async_repl_flush_interval,
            config.async_repl_batch_size,
        );

        let now_ms = Utc::now().timestamp_millis();
        let mut initial_peers = BTreeMap::new();
        initial_peers.insert(
            config.advertise_addr.clone(),
            NodeInfo {
                node_id: config.node_id.clone(),
                advertise_addr: config.advertise_addr.clone(),
                alive: true,
                last_seen_ms: now_ms,
            },
        );
        for p in &config.peers {
            if p != &config.advertise_addr {
                initial_peers.insert(
                    p.clone(),
                    NodeInfo {
                        node_id: p.clone(),
                        advertise_addr: p.clone(),
                        alive: false,
                        last_seen_ms: 0,
                    },
                );
            }
        }

        let coord = Arc::new(Self {
            config,
            engine,
            transport,
            replicator,
            peers: RwLock::new(initial_peers),
            peer_shards: RwLock::new(HashMap::new()),
            indices: RwLock::new(BTreeMap::new()),
            routing_table: RwLock::new(Arc::new(RoutingTable::default())),
            synced_shards: RwLock::new(HashSet::new()),
            epoch_counter: AtomicU64::new(1),
            read_rr: AtomicU64::new(0),
            rebalance_runs: AtomicU64::new(0),
            rebalanced_docs: AtomicU64::new(0),
            shutdown: Arc::new(AtomicBool::new(false)),
        });

        let bg = Arc::clone(&coord);
        let _ = std::thread::Builder::new()
            .name(format!("sam-cluster-{}", coord.config.node_id))
            .spawn(move || {
                bg.run_monitor_loop();
            });

        info!(
            node_id = %coord.config.node_id,
            advertise = %coord.config.advertise_addr,
            peers = ?coord.config.peers,
            dns = ?coord.config.discovery_dns,
            default_durability = coord.config.default_durability.as_str(),
            "cluster coordinator started"
        );

        coord
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.replicator.shutdown();
    }

    pub fn self_addr(&self) -> &str {
        &self.config.advertise_addr
    }

    pub fn verify_cluster_secret(&self, header: Option<&str>) -> bool {
        match &self.config.cluster_secret {
            None => true,
            Some(expected) => header.is_some_and(|got| got == expected),
        }
    }

    fn next_epoch(&self) -> u64 {
        let now_ms = Utc::now().timestamp_millis().max(1) as u64;
        let prev = self.epoch_counter.load(Ordering::Relaxed);
        let next = prev.max(now_ms).saturating_add(1);
        self.epoch_counter.store(next, Ordering::Relaxed);
        next
    }

    /// Returns all currently alive node addresses in deterministic sorted order (always contains self).
    pub fn alive_node_addrs(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .peers
            .read()
            .map(|g| {
                g.values()
                    .filter(|n| n.alive)
                    .map(|n| n.advertise_addr.clone())
                    .collect()
            })
            .unwrap_or_default();
        if !out.iter().any(|a| a == self.self_addr()) {
            out.push(self.self_addr().to_string());
        }
        out.sort();
        out.dedup();
        out
    }

    pub fn all_nodes(&self) -> Vec<NodeInfo> {
        self.peers
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn active_indices(&self) -> Vec<ClusterIndexMeta> {
        self.indices
            .read()
            .map(|g| g.values().filter(|m| !m.deleted).cloned().collect())
            .unwrap_or_default()
    }

    pub fn get_index_meta(&self, name: &str) -> EngineResult<ClusterIndexMeta> {
        let g = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("cluster indices lock poisoned".to_string()))?;
        match g.get(name) {
            Some(m) if !m.deleted => Ok(m.clone()),
            _ => Err(EngineError::IndexNotFound(name.to_string())),
        }
    }

    pub fn has_active_index(&self, name: &str) -> bool {
        self.indices
            .read()
            .ok()
            .and_then(|g| g.get(name).map(|m| !m.deleted))
            .unwrap_or(false)
    }

    #[inline]
    pub fn routing_snapshot(&self) -> Arc<RoutingTable> {
        self.routing_table
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|_| Arc::new(RoutingTable::default()))
    }

    #[inline]
    pub fn get_route(&self, index: &str) -> EngineResult<Arc<CachedIndexRoute>> {
        let table = self.routing_snapshot();
        table
            .by_name
            .get(index)
            .cloned()
            .ok_or_else(|| EngineError::IndexNotFound(index.to_string()))
    }

    fn rebuild_routing_table(&self) {
        let alive = self.alive_node_addrs();
        let active = self.active_indices();
        let mut by_name = FxHashMap::with_capacity_and_hasher(active.len(), Default::default());
        for meta in active {
            let assignments = compute_shard_assignments(
                &meta.name,
                meta.number_of_shards,
                meta.number_of_replicas,
                &alive,
            );
            let mut is_local_owner = vec![false; assignments.len()];
            let mut is_local_primary = vec![false; assignments.len()];
            for a in &assignments {
                let sid = a.shard_id as usize;
                if sid < assignments.len() {
                    let pri = a.primary == self.self_addr();
                    is_local_primary[sid] = pri;
                    is_local_owner[sid] = pri || a.replicas.iter().any(|r| r == self.self_addr());
                }
            }
            let name = meta.name.clone();
            by_name.insert(
                name,
                Arc::new(CachedIndexRoute {
                    meta: Arc::new(meta),
                    assignments,
                    is_local_owner,
                    is_local_primary,
                }),
            );
        }
        if let Ok(mut g) = self.routing_table.write() {
            *g = Arc::new(RoutingTable { by_name });
        }
    }

    /// Fast zero-allocation check indicating whether a `GET /{index}/_doc/{id}` can be served
    /// directly from a local primary or replica shard with zero network hops.
    #[inline]
    pub fn is_doc_local(&self, index: &str, id: &str, routing: Option<&str>) -> bool {
        let Ok(route) = self.get_route(index) else {
            return false;
        };
        let shard_id = route_shard(routing.unwrap_or(id), route.meta.number_of_shards);
        let owns = route
            .is_local_owner
            .get(shard_id as usize)
            .copied()
            .unwrap_or(false);
        owns && self.engine.get_shard(&route.meta.name, shard_id).is_some()
    }

    /// Fast zero-allocation check indicating whether a `PUT/POST /{index}/_doc/{id}` executes
    /// purely locally without waiting on any network RTT (local primary + either 0 replicas or
    /// async `DurabilityLevel::None`).
    #[inline]
    pub fn is_doc_local_nonblocking_write(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        durability_param: Option<&str>,
        refresh_param: Option<&str>,
    ) -> bool {
        if matches!(refresh_param, Some("true") | Some("wait_for") | Some("")) {
            return false;
        }
        let Ok(route) = self.get_route(index) else {
            return false;
        };
        let shard_id = route_shard(routing.unwrap_or(id), route.meta.number_of_shards);
        let is_pri = route
            .is_local_primary
            .get(shard_id as usize)
            .copied()
            .unwrap_or(false);
        if !is_pri {
            return false;
        }
        let dur = match durability_param {
            Some(raw) => match DurabilityLevel::parse_str(raw) {
                Ok(d) => d,
                Err(_) => return false,
            },
            None => route.meta.default_durability,
        };
        let no_replicas = route
            .assignments
            .get(shard_id as usize)
            .is_some_and(|a| a.replicas.is_empty());
        no_replicas || dur == DurabilityLevel::None
    }

    pub fn resolve_active_indices(&self, pattern: &str) -> EngineResult<Vec<ClusterIndexMeta>> {
        let g = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("cluster indices lock poisoned".to_string()))?;
        let active: BTreeMap<&str, &ClusterIndexMeta> = g
            .iter()
            .filter(|(_, m)| !m.deleted)
            .map(|(k, v)| (k.as_str(), v))
            .collect();

        let parts: Vec<&str> = pattern
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Ok(active.values().map(|m| (*m).clone()).collect());
        }

        let mut matched: BTreeSet<String> = BTreeSet::new();
        let mut missing: Option<String> = None;

        for part in parts {
            if part == "*" || part == "_all" {
                matched.extend(active.keys().map(|k| (*k).to_string()));
            } else if let Some(neg) = part.strip_prefix('-') {
                matched.retain(|n| !wildcard_match(neg, n));
            } else if part.contains('*') || part.contains('?') {
                for &k in active.keys() {
                    if wildcard_match(part, k) {
                        matched.insert(k.to_string());
                    }
                }
            } else if active.contains_key(part) {
                matched.insert(part.to_string());
            } else if missing.is_none() {
                missing = Some(part.to_string());
            }
        }

        if let Some(m) = missing {
            return Err(EngineError::IndexNotFound(m));
        }
        Ok(matched
            .into_iter()
            .filter_map(|n| active.get(n.as_str()).map(|m| (*m).clone()))
            .collect())
    }

    pub fn shard_assignments(&self, meta: &ClusterIndexMeta) -> Vec<ShardAssignment> {
        let alive = self.alive_node_addrs();
        compute_shard_assignments(
            &meta.name,
            meta.number_of_shards,
            meta.number_of_replicas,
            &alive,
        )
    }

    pub fn stats_view(&self) -> ClusterStatsView {
        let nodes = self.all_nodes();
        let alive_nodes = nodes.iter().filter(|n| n.alive).count();
        ClusterStatsView {
            node_id: self.config.node_id.clone(),
            advertise_addr: self.config.advertise_addr.clone(),
            default_durability: self.config.default_durability.as_str().to_string(),
            alive_nodes,
            total_nodes: nodes.len(),
            rebalance_runs: self.rebalance_runs.load(Ordering::Relaxed),
            rebalanced_docs: self.rebalanced_docs.load(Ordering::Relaxed),
            replication: self.replicator.stats.snapshot(),
        }
    }

    /// Builds the `GET /_internal/ping` response payload (heartbeat + index gossip + hosted shards).
    pub fn build_ping_payload(&self) -> PingPayload {
        let indices = self
            .indices
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default();
        let hosted_shards = self
            .synced_shards
            .read()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        PingPayload {
            node_id: self.config.node_id.clone(),
            advertise_addr: self.config.advertise_addr.clone(),
            cluster_name: self.engine.config.cluster_name.clone(),
            indices,
            hosted_shards,
        }
    }

    /// Registers a peer that contacted us (useful when a new pod joins dynamically!).
    pub fn note_peer_alive(&self, node_id: String, advertise_addr: String) {
        let addr = normalize_addr(&advertise_addr);
        if addr.is_empty() || addr == self.self_addr() {
            return;
        }
        let mut changed = false;
        if let Ok(mut g) = self.peers.write() {
            let was_alive = g.get(&addr).is_some_and(|n| n.alive);
            if !was_alive {
                changed = true;
            }
            g.insert(
                addr.clone(),
                NodeInfo {
                    node_id,
                    advertise_addr: addr,
                    alive: true,
                    last_seen_ms: Utc::now().timestamp_millis(),
                },
            );
        }
        if changed {
            self.rebuild_routing_table();
        }
    }

    // -------------------------------------------------------------------------
    // Index lifecycle (cluster-wide)
    // -------------------------------------------------------------------------

    pub fn create_index(&self, name: &str, req: CreateIndexRequest) -> EngineResult<()> {
        validate_index_name(name)?;
        if self.has_active_index(name) {
            return Err(EngineError::IndexAlreadyExists(name.to_string()));
        }

        let meta = ClusterIndexMeta::from_create_request(
            name.to_string(),
            req,
            self.config.default_durability,
            self.next_epoch(),
        )?;

        self.apply_index_meta_locally(meta.clone(), true)?;

        // Broadcast metadata to all currently alive peers in parallel
        let body = serde_json::to_vec(&meta).map_err(|e| EngineError::Internal(e.to_string()))?;
        let path = format!("/_internal/meta/index/{}", url_encode_segment(name));
        let remote_peers: Vec<String> = self
            .alive_node_addrs()
            .into_iter()
            .filter(|a| a != self.self_addr())
            .collect();
        std::thread::scope(|s| {
            for peer in &remote_peers {
                let transport = &self.transport;
                let path_ref = &path;
                let body_ref = &body;
                s.spawn(move || {
                    if let Err(err) =
                        transport.send(peer, "PUT", path_ref, "application/json", body_ref)
                    {
                        warn!(peer = %peer, index = %name, %err, "failed to push index meta to peer");
                    }
                });
            }
        });

        Ok(())
    }

    pub fn delete_index(&self, name: &str) -> EngineResult<()> {
        let matched = self.resolve_active_indices(name)?;
        if matched.is_empty() {
            return Err(EngineError::IndexNotFound(name.to_string()));
        }

        let remote_peers: Vec<String> = self
            .alive_node_addrs()
            .into_iter()
            .filter(|a| a != self.self_addr())
            .collect();

        for mut meta in matched {
            meta.deleted = true;
            meta.epoch = self.next_epoch();
            let idx_name = meta.name.clone();
            self.apply_index_meta_locally(meta.clone(), false)?;

            let body =
                serde_json::to_vec(&meta).map_err(|e| EngineError::Internal(e.to_string()))?;
            let path = format!("/_internal/meta/index/{}", url_encode_segment(&idx_name));
            std::thread::scope(|s| {
                for peer in &remote_peers {
                    let transport = &self.transport;
                    let path_ref = &path;
                    let body_ref = &body;
                    s.spawn(move || {
                        let _ =
                            transport.send(peer, "PUT", path_ref, "application/json", body_ref);
                    });
                }
            });
        }

        Ok(())
    }

    /// Applies received `ClusterIndexMeta` locally (from `PUT /_internal/meta/index` or gossip).
    /// When `mark_new_shards_synced` is `true`, brand-new index shards are immediately marked ready.
    /// When `false` (gossip adoption on a joining pod), shards are left unsynced if another peer
    /// already hosts them so the rebalancer streams existing docs before marking them ready.
    pub fn apply_index_meta_locally(
        &self,
        meta: ClusterIndexMeta,
        mark_new_shards_synced: bool,
    ) -> EngineResult<()> {
        {
            let mut g = self
                .indices
                .write()
                .map_err(|_| EngineError::Internal("cluster indices lock poisoned".to_string()))?;
            if let Some(existing) = g.get(&meta.name) {
                if existing.epoch >= meta.epoch {
                    return Ok(());
                }
            }
            g.insert(meta.name.clone(), meta.clone());
        }

        if meta.deleted {
            let _ = self.engine.delete_all_shards_for_index(&meta.name);
            if let Ok(mut sg) = self.synced_shards.write() {
                sg.retain(|(idx, _)| idx != &meta.name);
            }
            self.rebuild_routing_table();
            return Ok(());
        }

        let assignments = self.shard_assignments(&meta);
        for a in assignments {
            let owns = a.primary == self.self_addr()
                || a.replicas.iter().any(|r| r == self.self_addr());
            if owns {
                self.engine.create_or_ensure_shard(
                    &meta.name,
                    a.shard_id,
                    meta.create_request.clone(),
                )?;
                if mark_new_shards_synced {
                    if let Ok(mut sg) = self.synced_shards.write() {
                        sg.insert((meta.name.clone(), a.shard_id));
                    }
                }
            }
        }
        self.rebuild_routing_table();
        Ok(())
    }

    fn ensure_local_shard(&self, meta: &ClusterIndexMeta, shard_id: u32) -> EngineResult<()> {
        if self.engine.get_shard(&meta.name, shard_id).is_some() {
            return Ok(());
        }
        self.engine
            .create_or_ensure_shard(&meta.name, shard_id, meta.create_request.clone())?;
        if let Ok(mut sg) = self.synced_shards.write() {
            sg.insert((meta.name.clone(), shard_id));
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Document CRUD with shard routing + durability replication
    // -------------------------------------------------------------------------

    /// Zero-copy fast path for `PUT/POST /{index}/_doc/{id}` and `_create/{id}`:
    /// - Uses cached `RoutingTable` (zero metadata clones, zero sorts).
    /// - If this node is NOT the primary, forwards raw `raw_body` bytes directly without JSON
    ///   parsing/re-serialization and returns compact response bytes verbatim when `!pretty`.
    /// - If this node IS the primary, skips `synced_shards.write()` lock on existing shards and
    ///   formats compact JSON directly via `itoa`.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_or_create_doc_bytes(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        raw_body: &[u8],
        force_create: bool,
        refresh: bool,
        check: ConcurrencyCheck,
        durability_override: Option<DurabilityLevel>,
        pretty: bool,
    ) -> EngineResult<(u16, Vec<u8>)> {
        let route = self.get_route(index)?;
        let durability = durability_override.unwrap_or(route.meta.default_durability);
        let shard_id = route_shard(routing.unwrap_or(id), route.meta.number_of_shards);
        let assignment = route
            .assignments
            .get(shard_id as usize)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        if route.is_local_primary[shard_id as usize] {
            if raw_body.is_empty() || crate::simd::is_all_ascii_whitespace(raw_body) {
                return Err(EngineError::QueryParsing(
                    "request body must contain a JSON object".to_string(),
                ));
            }
            let source: Value = crate::simd::parse_json_value(raw_body)?;
            self.ensure_local_shard(&route.meta, shard_id)?;
            let runtime = self
                .engine
                .get_or_init_shard_runtime(&route.meta.name, shard_id, &source)?;

            let (existed, doc_meta) = if force_create {
                let m = runtime.create_doc(id, &source, refresh)?;
                (false, m)
            } else {
                runtime.upsert_doc_checked(id, &source, refresh, check)?
            };

            let (ok_reps, fail_reps) = if assignment.replicas.is_empty() {
                (0, 0)
            } else {
                let raw_str = std::str::from_utf8(raw_body)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_else(|_| serde_json::to_string(&source).unwrap_or_default());
                self.replicator.replicate_upsert(
                    &assignment.replicas,
                    &route.meta.name,
                    shard_id,
                    id,
                    &raw_str,
                    refresh,
                    durability,
                )?
            };

            let status = if existed { 200 } else { 201 };
            let total_copies = (1 + assignment.replicas.len()) as u32;
            let result_str = if existed { "updated" } else { "created" };

            if !pretty {
                let mut ib = itoa::Buffer::new();
                let mut out = Vec::with_capacity(180 + route.meta.name.len() + id.len());
                out.extend_from_slice(b"{\"_index\":");
                crate::dsl::write_json_str(&mut out, &route.meta.name);
                out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                crate::dsl::write_json_str(&mut out, id);
                out.extend_from_slice(b",\"_version\":");
                out.extend_from_slice(ib.format(doc_meta.version).as_bytes());
                out.extend_from_slice(b",\"result\":\"");
                out.extend_from_slice(result_str.as_bytes());
                out.extend_from_slice(b"\",\"_shards\":{\"total\":");
                out.extend_from_slice(ib.format(total_copies).as_bytes());
                out.extend_from_slice(b",\"successful\":");
                out.extend_from_slice(ib.format(1 + ok_reps).as_bytes());
                out.extend_from_slice(b",\"skipped\":0,\"failed\":");
                out.extend_from_slice(ib.format(fail_reps).as_bytes());
                out.extend_from_slice(b"},\"_seq_no\":");
                out.extend_from_slice(ib.format(doc_meta.seq_no).as_bytes());
                out.extend_from_slice(b",\"_primary_term\":");
                out.extend_from_slice(ib.format(doc_meta.primary_term).as_bytes());
                out.push(b'}');
                return Ok((status, out));
            }

            let resp = IndexDocResponse {
                _index: route.meta.name.clone(),
                _type: "_doc".to_string(),
                _id: id.to_string(),
                _version: doc_meta.version,
                result: result_str.to_string(),
                _shards: ShardsInfo {
                    total: total_copies,
                    successful: 1 + ok_reps,
                    skipped: 0,
                    failed: fail_reps,
                },
                _seq_no: doc_meta.seq_no,
                _primary_term: doc_meta.primary_term,
            };
            let mut bytes =
                serde_json::to_vec_pretty(&resp).map_err(|e| EngineError::Internal(e.to_string()))?;
            bytes.push(b'\n');
            return Ok((status, bytes));
        }

        // Non-primary: forward raw bytes directly to primary without parsing or re-serializing!
        let mut path = if force_create {
            format!(
                "/{}/_create/{}?pretty=false&durability={}",
                url_encode_segment(&route.meta.name),
                url_encode_segment(id),
                durability.as_str()
            )
        } else {
            format!(
                "/{}/_doc/{}?pretty=false&durability={}",
                url_encode_segment(&route.meta.name),
                url_encode_segment(id),
                durability.as_str()
            )
        };
        if refresh {
            path.push_str("&refresh=true");
        }
        if let Some(rk) = routing {
            path.push_str("&routing=");
            path.push_str(&url_encode_segment(rk));
        }
        if let Some(sn) = check.if_seq_no {
            path.push_str(&format!("&if_seq_no={sn}"));
        }
        if let Some(pt) = check.if_primary_term {
            path.push_str(&format!("&if_primary_term={pt}"));
        }

        let peer_resp = self
            .transport
            .send(&assignment.primary, "PUT", &path, "application/json", raw_body)
            .map_err(|e| {
                EngineError::Internal(format!(
                    "forward write to primary [{}] failed: {e}",
                    assignment.primary
                ))
            })?;

        if !(200..300).contains(&peer_resp.status) {
            return Err(peer_error_from_response(peer_resp.status, &peer_resp.body));
        }
        if !pretty {
            return Ok((peer_resp.status, peer_resp.body));
        }
        let parsed: Value = crate::simd::parse_json_value(&peer_resp.body)?;
        let mut bytes =
            serde_json::to_vec_pretty(&parsed).map_err(|e| EngineError::Internal(e.to_string()))?;
        bytes.push(b'\n');
        Ok((peer_resp.status, bytes))
    }

    /// Zero-copy compact `GET /{index}/_doc/{id}` fast path:
    /// - Local primary/replica hit: splices raw `_source` bytes directly with `itoa`.
    /// - Remote shard hit: returns the peer's compact JSON response bytes verbatim (0 JSON parse!).
    pub fn get_doc_passthrough_compact(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
    ) -> EngineResult<(u16, Vec<u8>)> {
        let route = self.get_route(index)?;
        let shard_id = route_shard(routing.unwrap_or(id), route.meta.number_of_shards);
        let assignment = route
            .assignments
            .get(shard_id as usize)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        if route.is_local_owner[shard_id as usize] {
            if let Some(managed) = self.engine.get_shard(&route.meta.name, shard_id) {
                let hit = match managed.runtime_if_ready()? {
                    Some(rt) => rt.get_doc_raw_with_meta(id)?,
                    None => None,
                };
                let mut ibuf = itoa::Buffer::new();
                return match hit {
                    Some((raw_opt, meta)) => {
                        let extra = raw_opt.as_ref().map_or(0, |s| s.len() + 12);
                        let mut out =
                            Vec::with_capacity(140 + route.meta.name.len() + id.len() + extra);
                        out.extend_from_slice(b"{\"_index\":");
                        crate::dsl::write_json_str(&mut out, &route.meta.name);
                        out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                        crate::dsl::write_json_str(&mut out, id);
                        out.extend_from_slice(b",\"_version\":");
                        out.extend_from_slice(ibuf.format(meta.version).as_bytes());
                        out.extend_from_slice(b",\"_seq_no\":");
                        out.extend_from_slice(ibuf.format(meta.seq_no).as_bytes());
                        out.extend_from_slice(b",\"_primary_term\":");
                        out.extend_from_slice(ibuf.format(meta.primary_term).as_bytes());
                        out.extend_from_slice(b",\"found\":true");
                        if let Some(raw) = raw_opt {
                            out.extend_from_slice(b",\"_source\":");
                            out.extend_from_slice(raw.trim().as_bytes());
                        }
                        out.push(b'}');
                        Ok((200, out))
                    }
                    None => {
                        let mut out = Vec::with_capacity(96 + route.meta.name.len() + id.len());
                        out.extend_from_slice(b"{\"_index\":");
                        crate::dsl::write_json_str(&mut out, &route.meta.name);
                        out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
                        crate::dsl::write_json_str(&mut out, id);
                        out.extend_from_slice(b",\"found\":false}");
                        Ok((404, out))
                    }
                };
            }
        }

        // Remote shard: forward and return verbatim JSON bytes without re-parsing!
        let path = format!(
            "/_internal/shard/{}/{}/_doc/{}?pretty=false",
            url_encode_segment(&route.meta.name),
            shard_id,
            url_encode_segment(id)
        );
        let mut last_err = String::new();
        for peer in std::iter::once(&assignment.primary).chain(assignment.replicas.iter()) {
            if peer == self.self_addr() {
                continue;
            }
            match self.transport.get(peer, &path) {
                Ok(resp) if resp.status == 200 || resp.status == 404 => {
                    return Ok((resp.status, resp.body));
                }
                Ok(resp) => {
                    last_err = format!("peer {peer} returned HTTP {}", resp.status);
                }
                Err(e) => {
                    last_err = e;
                }
            }
        }
        Err(EngineError::Internal(format!(
            "failed to fetch doc [{index}/{id}] from shard {shard_id}: {last_err}"
        )))
    }

    pub fn upsert_or_create_doc(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        source: &Value,
        raw_source: &str,
        force_create: bool,
        refresh: bool,
        check: ConcurrencyCheck,
        durability_override: Option<DurabilityLevel>,
    ) -> EngineResult<(u16, IndexDocResponse)> {
        let meta = self.get_index_meta(index)?;
        let durability = durability_override.unwrap_or(meta.default_durability);
        let shard_id = route_shard(routing.unwrap_or(id), meta.number_of_shards);
        let assignments = self.shard_assignments(&meta);
        let assignment = assignments
            .into_iter()
            .find(|a| a.shard_id == shard_id)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        if assignment.primary == self.self_addr() {
            self.ensure_local_shard(&meta, shard_id)?;
            let runtime = self
                .engine
                .get_or_init_shard_runtime(&meta.name, shard_id, source)?;

            let (existed, doc_meta) = if force_create {
                let m = runtime.create_doc(id, source, refresh)?;
                (false, m)
            } else {
                runtime.upsert_doc_checked(id, source, refresh, check)?
            };

            let (ok_reps, fail_reps) = self.replicator.replicate_upsert(
                &assignment.replicas,
                &meta.name,
                shard_id,
                id,
                raw_source,
                refresh,
                durability,
            )?;

            let status = if existed { 200 } else { 201 };
            let total_copies = (1 + assignment.replicas.len()) as u32;
            let resp = IndexDocResponse {
                _index: meta.name,
                _type: "_doc".to_string(),
                _id: id.to_string(),
                _version: doc_meta.version,
                result: if existed { "updated" } else { "created" }.to_string(),
                _shards: ShardsInfo {
                    total: total_copies,
                    successful: 1 + ok_reps,
                    skipped: 0,
                    failed: fail_reps,
                },
                _seq_no: doc_meta.seq_no,
                _primary_term: doc_meta.primary_term,
            };
            return Ok((status, resp));
        }

        // Forward to primary node (which will write locally + replicate per durability)
        let mut path = if force_create {
            format!(
                "/{}/_create/{}?pretty=false&durability={}",
                url_encode_segment(&meta.name),
                url_encode_segment(id),
                durability.as_str()
            )
        } else {
            format!(
                "/{}/_doc/{}?pretty=false&durability={}",
                url_encode_segment(&meta.name),
                url_encode_segment(id),
                durability.as_str()
            )
        };
        if refresh {
            path.push_str("&refresh=true");
        }
        if let Some(rk) = routing {
            path.push_str("&routing=");
            path.push_str(&url_encode_segment(rk));
        }
        if let Some(sn) = check.if_seq_no {
            path.push_str(&format!("&if_seq_no={sn}"));
        }
        if let Some(pt) = check.if_primary_term {
            path.push_str(&format!("&if_primary_term={pt}"));
        }

        let peer_resp = self
            .transport
            .send(&assignment.primary, "PUT", &path, "application/json", raw_source.as_bytes())
            .map_err(|e| EngineError::Internal(format!("forward write to primary [{}] failed: {e}", assignment.primary)))?;

        if !(200..300).contains(&peer_resp.status) {
            return Err(peer_error_from_response(peer_resp.status, &peer_resp.body));
        }
        let parsed: IndexDocResponse = serde_json::from_slice(&peer_resp.body)
            .map_err(|e| EngineError::Internal(format!("invalid primary write response: {e}")))?;
        Ok((peer_resp.status, parsed))
    }

    pub fn delete_doc(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        refresh: bool,
        durability_override: Option<DurabilityLevel>,
    ) -> EngineResult<(u16, DeleteDocResponse)> {
        let meta = self.get_index_meta(index)?;
        let durability = durability_override.unwrap_or(meta.default_durability);
        let shard_id = route_shard(routing.unwrap_or(id), meta.number_of_shards);
        let assignments = self.shard_assignments(&meta);
        let assignment = assignments
            .into_iter()
            .find(|a| a.shard_id == shard_id)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        if assignment.primary == self.self_addr() {
            let (deleted, doc_meta) = match self.engine.get_shard(&meta.name, shard_id) {
                Some(managed) => match managed.runtime_if_ready()? {
                    Some(rt) => rt.delete_doc(id, refresh)?,
                    None => (
                        false,
                        DocMeta {
                            version: 1,
                            seq_no: 0,
                            primary_term: 1,
                        },
                    ),
                },
                None => (
                    false,
                    DocMeta {
                        version: 1,
                        seq_no: 0,
                        primary_term: 1,
                    },
                ),
            };

            let (ok_reps, fail_reps) = if deleted {
                self.replicator.replicate_delete(
                    &assignment.replicas,
                    &meta.name,
                    shard_id,
                    id,
                    refresh,
                    durability,
                )?
            } else {
                (0, 0)
            };

            let status = if deleted { 200 } else { 404 };
            let total_copies = (1 + assignment.replicas.len()) as u32;
            let resp = DeleteDocResponse {
                _index: meta.name,
                _type: "_doc".to_string(),
                _id: id.to_string(),
                _version: doc_meta.version,
                result: if deleted { "deleted" } else { "not_found" }.to_string(),
                _shards: ShardsInfo {
                    total: total_copies,
                    successful: 1 + ok_reps,
                    skipped: 0,
                    failed: fail_reps,
                },
                _seq_no: doc_meta.seq_no,
                _primary_term: doc_meta.primary_term,
            };
            return Ok((status, resp));
        }

        let mut path = format!(
            "/{}/_doc/{}?pretty=false&durability={}",
            url_encode_segment(&meta.name),
            url_encode_segment(id),
            durability.as_str()
        );
        if refresh {
            path.push_str("&refresh=true");
        }
        if let Some(rk) = routing {
            path.push_str("&routing=");
            path.push_str(&url_encode_segment(rk));
        }

        let peer_resp = self
            .transport
            .send(&assignment.primary, "DELETE", &path, "application/json", &[])
            .map_err(|e| EngineError::Internal(format!("forward delete to primary failed: {e}")))?;

        if !(200..300).contains(&peer_resp.status) && peer_resp.status != 404 {
            return Err(peer_error_from_response(peer_resp.status, &peer_resp.body));
        }
        let parsed: DeleteDocResponse = serde_json::from_slice(&peer_resp.body)
            .map_err(|e| EngineError::Internal(format!("invalid primary delete response: {e}")))?;
        Ok((peer_resp.status, parsed))
    }

    /// Reads a document with local affinity (prefers local primary/replica for 0 network hops),
    /// falling back to primary or replicas over the internal transport.
    pub fn get_doc_raw_with_meta(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
    ) -> EngineResult<(String, Option<(Option<String>, DocMeta)>)> {
        let meta = self.get_index_meta(index)?;
        let shard_id = route_shard(routing.unwrap_or(id), meta.number_of_shards);
        let assignments = self.shard_assignments(&meta);
        let assignment = assignments
            .into_iter()
            .find(|a| a.shard_id == shard_id)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        let local_copy = assignment.primary == self.self_addr()
            || assignment.replicas.iter().any(|r| r == self.self_addr());
        if local_copy {
            if let Some(managed) = self.engine.get_shard(&meta.name, shard_id) {
                if let Some(rt) = managed.runtime_if_ready()? {
                    let hit = rt.get_doc_raw_with_meta(id)?;
                    return Ok((meta.name, hit));
                }
                return Ok((meta.name, None));
            }
        }

        // Try primary first, then any alive replica
        let mut candidates = Vec::with_capacity(1 + assignment.replicas.len());
        candidates.push(assignment.primary);
        candidates.extend(assignment.replicas);

        let path = format!(
            "/_internal/shard/{}/{}/_doc/{}?pretty=false",
            url_encode_segment(&meta.name),
            shard_id,
            url_encode_segment(id)
        );
        let mut last_err = String::new();
        for peer in candidates {
            if peer == self.self_addr() {
                continue;
            }
            match self.transport.get(&peer, &path) {
                Ok(resp) if resp.status == 200 => {
                    let v: Value = serde_json::from_slice(&resp.body)
                        .map_err(|e| EngineError::Internal(e.to_string()))?;
                    let found = v.get("found").and_then(|b| b.as_bool()).unwrap_or(false);
                    if !found {
                        return Ok((meta.name, None));
                    }
                    let raw_src = v
                        .get("_source")
                        .map(|s| serde_json::to_string(s).unwrap_or_default());
                    let dm = DocMeta {
                        version: v.get("_version").and_then(|n| n.as_u64()).unwrap_or(1),
                        seq_no: v.get("_seq_no").and_then(|n| n.as_u64()).unwrap_or(0),
                        primary_term: v
                            .get("_primary_term")
                            .and_then(|n| n.as_u64())
                            .unwrap_or(1),
                    };
                    return Ok((meta.name, Some((raw_src, dm))));
                }
                Ok(resp) if resp.status == 404 => {
                    return Ok((meta.name, None));
                }
                Ok(resp) => {
                    last_err = format!("peer {peer} returned HTTP {}", resp.status);
                }
                Err(e) => {
                    last_err = e;
                }
            }
        }
        Err(EngineError::Internal(format!(
            "failed to fetch doc [{index}/{id}] from shard {shard_id}: {last_err}"
        )))
    }

    // -------------------------------------------------------------------------
    // Distributed Bulk (routes per-shard + replicates per durability)
    // -------------------------------------------------------------------------

    pub fn execute_bulk(
        &self,
        default_index: Option<&str>,
        raw_bytes: &[u8],
        commit_at_end: bool,
        durability_override: Option<DurabilityLevel>,
    ) -> EngineResult<BulkResponse> {
        let start = Instant::now();
        if raw_bytes.is_empty() {
            return Err(EngineError::IllegalArgument(
                "bulk request body must not be empty".to_string(),
            ));
        }
        if !raw_bytes.ends_with(b"\n") {
            return Err(EngineError::IllegalArgument(
                "The bulk request must be terminated by a newline [\\n]".to_string(),
            ));
        }

        // Split NDJSON into individual ops using zero-copy `simd_json::BorrowedValue` and cached
        // `RoutingTable` (avoids locking/cloning `ClusterIndexMeta` or re-serializing action lines).
        let routing_table = self.routing_snapshot();
        let lines = crate::simd::split_ndjson_lines(raw_bytes);
        let mut cursor = 0usize;
        let mut op_count = 0usize;
        let mut has_errors = false;

        // `(index, shard_id) -> (vec of original op positions, raw NDJSON bytes for this shard)`
        let mut buckets: FxHashMap<(String, u32), (Vec<usize>, Vec<u8>)> = FxHashMap::default();
        let mut early_errors: Vec<(usize, Map<String, Value>)> = Vec::new();
        let mut scratch = Vec::with_capacity(256);

        while cursor < lines.len() {
            let action_line = lines[cursor];
            cursor += 1;
            if action_line.is_empty() || crate::simd::is_all_ascii_whitespace(action_line) {
                continue;
            }
            scratch.clear();
            scratch.extend_from_slice(action_line);
            let borrowed = simd_json::to_borrowed_value(&mut scratch).map_err(|e| {
                EngineError::QueryParsing(format!("failed to parse bulk action JSON: {e}"))
            })?;
            let simd_json::BorrowedValue::Object(action_obj) = &borrowed else {
                return Err(EngineError::QueryParsing(
                    "bulk action line must be a JSON object".to_string(),
                ));
            };
            if action_obj.len() != 1 {
                return Err(EngineError::QueryParsing(
                    "bulk action line must have exactly one action key".to_string(),
                ));
            }
            let (action_name_cow, meta_val) = action_obj.iter().next().unwrap();
            let action_name = action_name_cow.as_ref();
            let simd_json::BorrowedValue::Object(meta_obj) = meta_val else {
                return Err(EngineError::QueryParsing(
                    "bulk action metadata must be a JSON object".to_string(),
                ));
            };

            let index_str = meta_obj
                .get("_index")
                .and_then(|v| v.as_str())
                .or(default_index)
                .ok_or_else(|| {
                    EngineError::IllegalArgument("bulk item missing [_index]".to_string())
                })?;

            let explicit_id = meta_obj.get("_id").and_then(|v| v.as_str());
            let generated_id: Option<String> = if explicit_id.is_none() {
                Some(uuid::Uuid::new_v4().to_string())
            } else {
                None
            };
            let id_str: &str = explicit_id
                .or(generated_id.as_deref())
                .unwrap_or_default();
            let routing_key: &str = meta_obj
                .get("routing")
                .or_else(|| meta_obj.get("_routing"))
                .and_then(|v| v.as_str())
                .unwrap_or(id_str);

            let source_line: Option<&[u8]> = if action_name == "delete" {
                None
            } else {
                if cursor >= lines.len() {
                    return Err(EngineError::QueryParsing(format!(
                        "bulk [{action_name}] action missing document payload line"
                    )));
                }
                let src = lines[cursor];
                cursor += 1;
                Some(src)
            };

            let pos = op_count;
            op_count += 1;

            if let Some(route) = routing_table.by_name.get(index_str) {
                let shard_id = route_shard(routing_key, route.meta.number_of_shards);
                let key = (route.meta.name.clone(), shard_id);
                let entry = buckets
                    .entry(key)
                    .or_insert_with(|| (Vec::new(), Vec::with_capacity(8192)));
                entry.0.push(pos);

                if explicit_id.is_some() {
                    // Fast path: `_id` is already present -> copy raw action bytes verbatim!
                    entry.1.extend_from_slice(action_line);
                    entry.1.push(b'\n');
                } else {
                    // Inject generated `_id` so primary and replicas agree on auto-IDs.
                    entry.1.extend_from_slice(b"{\"");
                    entry.1.extend_from_slice(action_name.as_bytes());
                    entry.1.extend_from_slice(b"\":{\"_id\":");
                    crate::dsl::write_json_str(&mut entry.1, id_str);
                    entry.1.extend_from_slice(b"}}\n");
                }
                if let Some(src) = source_line {
                    entry.1.extend_from_slice(src);
                    entry.1.push(b'\n');
                }
            } else {
                has_errors = true;
                let er = EngineError::IndexNotFound(index_str.to_string()).to_error_response();
                let mut m = Map::new();
                let item = BulkItemResult {
                    _index: index_str.to_string(),
                    _type: "_doc".to_string(),
                    _id: id_str.to_string(),
                    _version: None,
                    result: None,
                    _seq_no: None,
                    _primary_term: None,
                    status: er.status,
                    error: Some(ErrorBody {
                        error_type: er.error.error_type,
                        reason: er.error.reason,
                    }),
                };
                m.insert(
                    action_name.to_string(),
                    serde_json::to_value(item).unwrap_or(Value::Null),
                );
                early_errors.push((pos, m));
            }
        }

        let mut results: Vec<Option<Map<String, Value>>> = (0..op_count).map(|_| None).collect();
        for (pos, item) in early_errors {
            results[pos] = Some(item);
        }

        let bucket_list: Vec<((String, u32), (Vec<usize>, Vec<u8>))> = buckets.into_iter().collect();

        let shard_outputs: Vec<EngineResult<(Vec<usize>, BulkResponse)>> = std::thread::scope(|s| {
            let handles: Vec<_> = bucket_list
                .into_iter()
                .map(|((index, shard_id), (positions, ndjson))| {
                    s.spawn(move || {
                        let resp = self.execute_shard_bulk_routed(
                            &index,
                            shard_id,
                            &ndjson,
                            positions.len() as u64,
                            commit_at_end,
                            durability_override,
                        )?;
                        Ok((positions, resp))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(EngineError::Internal("bulk shard worker panicked".to_string())))
                })
                .collect()
        });

        for out in shard_outputs {
            let (positions, bulk_resp) = out?;
            if bulk_resp.errors {
                has_errors = true;
            }
            for (pos, item) in positions.into_iter().zip(bulk_resp.items.into_iter()) {
                if pos < results.len() {
                    results[pos] = Some(item);
                }
            }
        }

        let items = results.into_iter().flatten().collect();
        Ok(BulkResponse {
            took: start.elapsed().as_millis() as u64,
            errors: has_errors,
            items,
        })
    }

    pub fn execute_shard_bulk_routed(
        &self,
        index: &str,
        shard_id: u32,
        ndjson: &[u8],
        op_count: u64,
        commit_at_end: bool,
        durability_override: Option<DurabilityLevel>,
    ) -> EngineResult<BulkResponse> {
        let route = self.get_route(index)?;
        let durability = durability_override.unwrap_or(route.meta.default_durability);
        let assignment = route
            .assignments
            .get(shard_id as usize)
            .ok_or_else(|| EngineError::Internal(format!("no owner for shard {index}[{shard_id}]")))?;

        if route.is_local_primary[shard_id as usize] {
            let resp =
                self.execute_local_shard_bulk(&route.meta, shard_id, ndjson, commit_at_end)?;
            let _ = self.replicator.replicate_bulk(
                &assignment.replicas,
                &route.meta.name,
                shard_id,
                ndjson,
                op_count,
                commit_at_end,
                durability,
            )?;
            return Ok(resp);
        }

        // Forward to primary shard owner (which executes + replicates)
        let path = format!(
            "/_internal/shard/{}/{}/_bulk?refresh={}&durability={}&replicate=true&pretty=false",
            url_encode_segment(&route.meta.name),
            shard_id,
            if commit_at_end { "true" } else { "false" },
            durability.as_str()
        );
        let peer_resp = self
            .transport
            .send(
                &assignment.primary,
                "POST",
                &path,
                "application/x-ndjson",
                ndjson,
            )
            .map_err(|e| EngineError::Internal(format!("forward shard bulk failed: {e}")))?;

        if !(200..300).contains(&peer_resp.status) {
            return Err(peer_error_from_response(peer_resp.status, &peer_resp.body));
        }
        crate::simd::parse_json(&peer_resp.body)
            .map_err(|e| EngineError::Internal(format!("invalid shard bulk response: {e}")))
    }

    pub fn execute_local_shard_bulk(
        &self,
        meta: &ClusterIndexMeta,
        shard_id: u32,
        ndjson: &[u8],
        commit_at_end: bool,
    ) -> EngineResult<BulkResponse> {
        self.ensure_local_shard(meta, shard_id)?;
        execute_bulk_on_managed_shard(&self.engine, &meta.name, shard_id, ndjson, commit_at_end)
    }

    // -------------------------------------------------------------------------
    // Distributed Scatter-Gather Search, Count, Refresh, ForceMerge
    // -------------------------------------------------------------------------

    pub fn search(
        &self,
        pattern: &str,
        raw_body: Option<&Value>,
        raw_body_bytes: Option<&[u8]>,
        parsed_req: &ParsedSearchRequest,
    ) -> EngineResult<SearchResponse> {
        let start = Instant::now();
        let routing_table = self.routing_snapshot();

        // Fast O(1) exact-index lookup on cached RoutingTable (zero metadata clones, zero sorts!)
        let matched_routes: Vec<Arc<CachedIndexRoute>> =
            if let Some(exact) = routing_table.by_name.get(pattern) {
                vec![Arc::clone(exact)]
            } else {
                let metas = self.resolve_active_indices(pattern)?;
                metas
                    .into_iter()
                    .filter_map(|m| routing_table.by_name.get(&m.name).cloned())
                    .collect()
            };

        if matched_routes.is_empty() {
            return Ok(SearchResponse {
                took: 0,
                timed_out: false,
                _shards: ShardsInfo {
                    total: 0,
                    successful: 0,
                    skipped: 0,
                    failed: 0,
                },
                hits: crate::models::HitsEnvelope {
                    total: crate::models::TotalHits {
                        value: 0,
                        relation: "eq".to_string(),
                    },
                    max_score: None,
                    hits: Vec::new(),
                },
                aggregations: None,
            });
        }

        // Over-fetch `from + size` from every shard with `from = 0` so global pagination is exact.
        let shard_size = if parsed_req.size == 0 {
            0
        } else {
            parsed_req.from.saturating_add(parsed_req.size).min(10_000)
        };
        let shard_req = Arc::new(ParsedSearchRequest {
            query: parsed_req.query.clone(),
            has_explicit_query: parsed_req.has_explicit_query,
            knn: parsed_req.knn.clone(),
            rrf: parsed_req.rrf,
            from: 0,
            size: shard_size,
            sort_raw: parsed_req.sort_raw.clone(),
            source_filter: parsed_req.source_filter.clone(),
            aggs_raw: parsed_req.aggs_raw.clone(),
            post_filter: parsed_req.post_filter.clone(),
            include_version: parsed_req.include_version,
            include_seq_no: parsed_req.include_seq_no,
            docvalue_fields: parsed_req.docvalue_fields.clone(),
        });

        // Zero-copy remote body when `from == 0` and raw client bytes were provided!
        let remote_body_bytes: Arc<Vec<u8>> = if parsed_req.from == 0 {
            if let Some(raw) = raw_body_bytes {
                if !raw.is_empty() && !crate::simd::is_all_ascii_whitespace(raw) {
                    Arc::new(raw.to_vec())
                } else {
                    Arc::new(b"{}".to_vec())
                }
            } else {
                let mut v = raw_body.cloned().unwrap_or_else(|| json!({}));
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("from".to_string(), json!(0));
                    obj.insert("size".to_string(), json!(shard_size));
                }
                Arc::new(serde_json::to_vec(&v).map_err(|e| EngineError::Internal(e.to_string()))?)
            }
        } else {
            let mut remote_body_val = raw_body.cloned().unwrap_or_else(|| json!({}));
            if let Some(obj) = remote_body_val.as_object_mut() {
                obj.insert("from".to_string(), json!(0));
                obj.insert("size".to_string(), json!(shard_size));
            }
            Arc::new(
                serde_json::to_vec(&remote_body_val)
                    .map_err(|e| EngineError::Internal(e.to_string()))?,
            )
        };

        // Partition into local shards vs remote shards; execute ALL remote shards AND extra
        // local shards concurrently on ScatterPool while running 1 local shard inline!
        let mut local_tasks: Vec<(String, u32)> = Vec::with_capacity(4);
        let mut rxs: Vec<flume::Receiver<EngineResult<SearchResponse>>> = Vec::with_capacity(4);
        let mut total_shards = 0u32;

        for route in &matched_routes {
            for a in &route.assignments {
                total_shards += 1;
                let sid = a.shard_id;
                let has_local = route
                    .is_local_owner
                    .get(sid as usize)
                    .copied()
                    .unwrap_or(false)
                    && self.engine.get_shard(&route.meta.name, sid).is_some();

                if has_local {
                    local_tasks.push((route.meta.name.clone(), sid));
                    continue;
                }

                let mut remotes = Vec::with_capacity(1 + a.replicas.len());
                if a.primary != self.self_addr() {
                    remotes.push(a.primary.clone());
                }
                for r in &a.replicas {
                    if r != self.self_addr() {
                        remotes.push(r.clone());
                    }
                }
                if remotes.len() > 1 {
                    let rot =
                        (self.read_rr.fetch_add(1, Ordering::Relaxed) as usize) % remotes.len();
                    remotes.rotate_left(rot);
                }

                let transport = Arc::clone(&self.transport);
                let body_arc = Arc::clone(&remote_body_bytes);
                let idx_name = route.meta.name.clone();

                let rx = ScatterPool::global().spawn(move || {
                    let path = format!(
                        "/_internal/shard/{}/{}/_search?pretty=false",
                        url_encode_segment(&idx_name),
                        sid
                    );
                    let mut last_err = String::new();
                    for peer in &remotes {
                        match transport.send(peer, "POST", &path, "application/json", &body_arc) {
                            Ok(resp) if resp.status == 200 => {
                                return crate::simd::parse_json::<SearchResponse>(&resp.body)
                                    .map_err(|e| EngineError::Internal(e.to_string()));
                            }
                            Ok(resp) => {
                                if resp.status == 400 {
                                    return Err(peer_error_from_response(resp.status, &resp.body));
                                }
                                last_err = format!("peer {peer} returned HTTP {}", resp.status);
                            }
                            Err(e) => {
                                last_err = e;
                            }
                        }
                    }
                    Err(EngineError::Internal(format!(
                        "shard {idx_name}[{sid}] search failed: {last_err}"
                    )))
                });
                rxs.push(rx);
            }
        }

        // Dispatch extra local shards to ScatterPool so all local shards (e.g. 2 shards in 3s/1r HA)
        // execute in parallel alongside remote shards and the inline local shard!
        let inline_local = local_tasks.pop();
        for (idx_name, sid) in local_tasks {
            let engine_c = Arc::clone(&self.engine);
            let req_c = Arc::clone(&shard_req);
            rxs.push(ScatterPool::global().spawn(move || {
                let Some(managed) = engine_c.get_shard(&idx_name, sid) else {
                    return empty_search_response(&req_c);
                };
                match managed.runtime_if_ready()? {
                    Some(rt) => execute_search(&rt, &req_c),
                    None => empty_search_response(&req_c),
                }
            }));
        }

        let mut ok_resps = Vec::with_capacity(total_shards as usize);
        let mut failed_shards = 0u32;

        if let Some((idx_name, sid)) = inline_local {
            match self.execute_local_shard_search(&idx_name, sid, &shard_req) {
                Ok(r) => ok_resps.push(r),
                Err(e @ EngineError::QueryParsing(_))
                | Err(e @ EngineError::IllegalArgument(_)) => return Err(e),
                Err(err) => {
                    warn!(%err, "local shard search failed during scatter-gather");
                    failed_shards += 1;
                }
            }
        }

        for rx in rxs {
            let res = rx.recv().unwrap_or_else(|_| {
                Err(EngineError::Internal(
                    "scatter search worker dropped".to_string(),
                ))
            });
            match res {
                Ok(r) => ok_resps.push(r),
                Err(e @ EngineError::QueryParsing(_))
                | Err(e @ EngineError::IllegalArgument(_)) => return Err(e),
                Err(err) => {
                    warn!(%err, "shard search failed during scatter-gather");
                    failed_shards += 1;
                }
            }
        }

        if ok_resps.is_empty() && failed_shards > 0 {
            return Err(EngineError::Internal(
                "all shards failed during distributed search".to_string(),
            ));
        }

        Ok(merge_shard_search_responses(
            ok_resps,
            total_shards,
            failed_shards,
            parsed_req,
            start,
        ))
    }

    pub fn execute_local_shard_search(
        &self,
        index: &str,
        shard_id: u32,
        req: &ParsedSearchRequest,
    ) -> EngineResult<SearchResponse> {
        let Some(managed) = self.engine.get_shard(index, shard_id) else {
            return empty_search_response(req);
        };
        match managed.runtime_if_ready()? {
            Some(rt) => execute_search(&rt, req),
            None => empty_search_response(req),
        }
    }

    pub fn count(&self, pattern: &str, raw_body: &[u8]) -> EngineResult<(u64, ShardsInfo)> {
        let body_val: Option<Value> =
            if raw_body.is_empty() || crate::simd::is_all_ascii_whitespace(raw_body) {
                None
            } else {
                Some(crate::simd::parse_json_value(raw_body)?)
            };
        let parsed = parse_search_request(body_val.as_ref())?;
        let matched = self.resolve_active_indices(pattern)?;

        let body_arc = Arc::new(raw_body.to_vec());
        let mut local_tasks: Vec<(String, u32)> = Vec::new();
        let mut remote_rxs: Vec<flume::Receiver<EngineResult<u64>>> = Vec::new();
        let mut total_shards = 0u32;

        for meta in &matched {
            for a in self.shard_assignments(meta) {
                total_shards += 1;
                let has_local = (a.primary == self.self_addr()
                    || a.replicas.iter().any(|r| r == self.self_addr()))
                    && self.engine.get_shard(&meta.name, a.shard_id).is_some();
                if has_local {
                    local_tasks.push((meta.name.clone(), a.shard_id));
                    continue;
                }
                let mut remotes = Vec::new();
                if a.primary != self.self_addr() {
                    remotes.push(a.primary);
                }
                for r in a.replicas {
                    if r != self.self_addr() {
                        remotes.push(r);
                    }
                }
                let transport = Arc::clone(&self.transport);
                let body_c = Arc::clone(&body_arc);
                let idx_name = meta.name.clone();
                let shard_id = a.shard_id;
                remote_rxs.push(ScatterPool::global().spawn(move || {
                    let path = format!(
                        "/_internal/shard/{}/{}/_count?pretty=false",
                        url_encode_segment(&idx_name),
                        shard_id
                    );
                    for peer in &remotes {
                        if let Ok(resp) =
                            transport.send(peer, "POST", &path, "application/json", &body_c)
                        {
                            if resp.status == 200 {
                                if let Ok(v) = serde_json::from_slice::<Value>(&resp.body) {
                                    if let Some(c) = v.get("count").and_then(|n| n.as_u64()) {
                                        return Ok(c);
                                    }
                                }
                            }
                        }
                    }
                    Err(EngineError::Internal(format!(
                        "shard {idx_name}[{shard_id}] count failed"
                    )))
                }));
            }
        }

        let mut total_count = 0u64;
        let mut ok = 0u32;
        let mut fail = 0u32;
        for (idx_name, shard_id) in local_tasks {
            match self.execute_local_shard_count(&idx_name, shard_id, &parsed.query) {
                Ok(c) => {
                    total_count += c;
                    ok += 1;
                }
                Err(_) => fail += 1,
            }
        }
        for rx in remote_rxs {
            match rx.recv().unwrap_or_else(|_| {
                Err(EngineError::Internal("count worker dropped".to_string()))
            }) {
                Ok(c) => {
                    total_count += c;
                    ok += 1;
                }
                Err(_) => fail += 1,
            }
        }
        Ok((
            total_count,
            ShardsInfo {
                total: total_shards,
                successful: ok,
                skipped: 0,
                failed: fail,
            },
        ))
    }

    pub fn execute_local_shard_count(
        &self,
        index: &str,
        shard_id: u32,
        query: &crate::dsl::query::QueryNode,
    ) -> EngineResult<u64> {
        let Some(managed) = self.engine.get_shard(index, shard_id) else {
            return Ok(0);
        };
        match managed.runtime_if_ready()? {
            Some(rt) => Ok(crate::dsl::count_with_write_buffer(&rt, query)? as u64),
            None => Ok(0),
        }
    }

    pub fn refresh_indices(&self, pattern: &str) -> EngineResult<ShardsInfo> {
        let matched = self.resolve_active_indices(pattern)?;
        let mut total = 0u32;
        let mut ok = 0u32;
        let mut fail = 0u32;

        let mut targets: Vec<(String, u32, String)> = Vec::new();
        for meta in &matched {
            for a in self.shard_assignments(meta) {
                targets.push((meta.name.clone(), a.shard_id, a.primary));
                for r in a.replicas {
                    targets.push((meta.name.clone(), a.shard_id, r));
                }
            }
        }

        for (idx_name, shard_id, addr) in targets {
            total += 1;
            if addr == self.self_addr() {
                if let Some(m) = self.engine.get_shard(&idx_name, shard_id) {
                    if let Ok(Some(rt)) = m.runtime_if_ready() {
                        if rt.refresh().is_ok() {
                            ok += 1;
                        } else {
                            fail += 1;
                        }
                    } else {
                        ok += 1;
                    }
                } else {
                    ok += 1;
                }
            } else {
                let path = format!(
                    "/_internal/shard/{}/{}/_refresh?pretty=false",
                    url_encode_segment(&idx_name),
                    shard_id
                );
                match self
                    .transport
                    .send(&addr, "POST", &path, "application/json", &[])
                {
                    Ok(r) if (200..300).contains(&r.status) => ok += 1,
                    _ => fail += 1,
                }
            }
        }

        Ok(ShardsInfo {
            total: total.max(1),
            successful: ok.max(if total == 0 { 1 } else { 0 }),
            skipped: 0,
            failed: fail,
        })
    }

    pub fn force_merge_indices(
        &self,
        pattern: &str,
        max_segments: usize,
    ) -> EngineResult<ShardsInfo> {
        let matched = self.resolve_active_indices(pattern)?;
        let mut total = 0u32;
        let mut ok = 0u32;
        let mut fail = 0u32;

        for meta in &matched {
            for a in self.shard_assignments(meta) {
                let mut owners = vec![a.primary];
                owners.extend(a.replicas);
                for addr in owners {
                    total += 1;
                    if addr == self.self_addr() {
                        if let Some(m) = self.engine.get_shard(&meta.name, a.shard_id) {
                            if let Ok(Some(rt)) = m.runtime_if_ready() {
                                if rt.force_merge(max_segments).is_ok() {
                                    ok += 1;
                                } else {
                                    fail += 1;
                                }
                            } else {
                                ok += 1;
                            }
                        } else {
                            ok += 1;
                        }
                    } else {
                        let path = format!(
                            "/_internal/shard/{}/{}/_forcemerge?max_num_segments={}&pretty=false",
                            url_encode_segment(&meta.name),
                            a.shard_id,
                            max_segments
                        );
                        match self
                            .transport
                            .send(&addr, "POST", &path, "application/json", &[])
                        {
                            Ok(r) if (200..300).contains(&r.status) => ok += 1,
                            _ => fail += 1,
                        }
                    }
                }
            }
        }

        Ok(ShardsInfo {
            total: total.max(1),
            successful: ok.max(if total == 0 { 1 } else { 0 }),
            skipped: 0,
            failed: fail,
        })
    }

    // -------------------------------------------------------------------------
    // Background Discovery, Heartbeat Gossip & Throttled Rebalancing
    // -------------------------------------------------------------------------

    fn run_monitor_loop(&self) {
        let mut last_alive_set: Vec<String> = self.alive_node_addrs();
        let mut topology_changed_at: Option<Instant> = None;

        while !self.shutdown.load(Ordering::Acquire) {
            self.discover_dns_peers();
            self.poll_peers_once();

            let cur_alive = self.alive_node_addrs();
            if cur_alive != last_alive_set {
                info!(
                    node = %self.config.node_id,
                    old = ?last_alive_set,
                    new = ?cur_alive,
                    "cluster topology changed; scheduling throttled shard rebalance"
                );
                last_alive_set = cur_alive;
                topology_changed_at = Some(Instant::now());
            }

            if let Some(ts) = topology_changed_at {
                if ts.elapsed() >= self.config.rebalance_delay {
                    self.run_rebalance_pass();
                    topology_changed_at = None;
                }
            }

            // Sleep in small increments so shutdown is responsive
            let mut slept = Duration::ZERO;
            while slept < self.config.heartbeat_interval && !self.shutdown.load(Ordering::Acquire) {
                let step = Duration::from_millis(50).min(self.config.heartbeat_interval - slept);
                std::thread::sleep(step);
                slept += step;
            }
        }
    }

    fn discover_dns_peers(&self) {
        let Some(ref dns_target) = self.config.discovery_dns else {
            return;
        };
        let Ok(addrs) = dns_target.to_socket_addrs() else {
            return;
        };
        let mut g = match self.peers.write() {
            Ok(g) => g,
            Err(_) => return,
        };
        for sa in addrs {
            let addr_str = sa.to_string();
            if addr_str == self.self_addr() {
                continue;
            }
            g.entry(addr_str.clone()).or_insert_with(|| NodeInfo {
                node_id: addr_str.clone(),
                advertise_addr: addr_str,
                alive: false,
                last_seen_ms: 0,
            });
        }
    }

    pub fn poll_peers_once(&self) {
        let peer_addrs: Vec<String> = self
            .peers
            .read()
            .map(|g| {
                g.keys()
                    .filter(|a| a.as_str() != self.self_addr())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let now_ms = Utc::now().timestamp_millis();
        let timeout_ms = self.config.peer_timeout.as_millis() as i64;
        let ping_path = format!(
            "/_internal/ping?from_id={}&from_addr={}",
            url_encode_segment(&self.config.node_id),
            url_encode_segment(self.self_addr())
        );

        let mut membership_changed = false;
        for addr in peer_addrs {
            match self.transport.ping(&addr, &ping_path) {
                Ok(resp) if resp.status == 200 => {
                    if let Ok(payload) = serde_json::from_slice::<PingPayload>(&resp.body) {
                        if let Ok(mut pg) = self.peers.write() {
                            if !pg.get(&addr).is_some_and(|n| n.alive) {
                                membership_changed = true;
                            }
                            pg.insert(
                                addr.clone(),
                                NodeInfo {
                                    node_id: payload.node_id,
                                    advertise_addr: addr.clone(),
                                    alive: true,
                                    last_seen_ms: now_ms,
                                },
                            );
                        }
                        if let Ok(mut ps) = self.peer_shards.write() {
                            ps.insert(addr.clone(), payload.hosted_shards.into_iter().collect());
                        }
                        // Adopt any newer index metadata from peer
                        for remote_meta in payload.indices {
                            if let Err(err) = self.apply_index_meta_locally(remote_meta, false) {
                                debug!(peer = %addr, %err, "gossip index meta apply skipped");
                            }
                        }
                    }
                }
                _ => {
                    if let Ok(mut pg) = self.peers.write() {
                        if let Some(info) = pg.get_mut(&addr) {
                            if info.alive && now_ms.saturating_sub(info.last_seen_ms) > timeout_ms {
                                warn!(peer = %addr, "peer heartbeat timed out; marking dead");
                                info.alive = false;
                                membership_changed = true;
                            }
                        }
                    }
                }
            }
        }
        if membership_changed {
            self.rebuild_routing_table();
        }
    }

    /// Reconciles local shards against the current deterministic shard placement:
    /// 1. Pulls docs via throttled paged `/_export` for any newly assigned shard not yet synced.
    /// 2. Drops stale local shards once their new primary confirms hosting them.
    pub fn run_rebalance_pass(&self) -> (u64, u64) {
        let mut transferred_shards = 0u64;
        let mut transferred_docs = 0u64;
        let active = self.active_indices();
        let peer_shards_snap: HashMap<String, HashSet<(String, u32)>> = self
            .peer_shards
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();

        for meta in &active {
            let assignments = self.shard_assignments(meta);
            let mut desired_local: HashSet<u32> = HashSet::new();

            for a in &assignments {
                let should_host = a.primary == self.self_addr()
                    || a.replicas.iter().any(|r| r == self.self_addr());
                if !should_host {
                    continue;
                }
                desired_local.insert(a.shard_id);

                let already_synced = self
                    .synced_shards
                    .read()
                    .ok()
                    .is_some_and(|g| g.contains(&(meta.name.clone(), a.shard_id)));
                if already_synced {
                    continue;
                }

                // Ensure local shard shell exists before streaming docs
                if self
                    .engine
                    .create_or_ensure_shard(&meta.name, a.shard_id, meta.create_request.clone())
                    .is_err()
                {
                    continue;
                }

                // Find an alive peer currently hosting `(meta.name, a.shard_id)` to pull from
                let source_peer = peer_shards_snap.iter().find_map(|(peer_addr, set)| {
                    if peer_addr != self.self_addr()
                        && set.contains(&(meta.name.clone(), a.shard_id))
                    {
                        Some(peer_addr.clone())
                    } else {
                        None
                    }
                });

                if let Some(src_peer) = source_peer {
                    match self.pull_shard_from_peer(&src_peer, meta, a.shard_id) {
                        Ok(n_docs) => {
                            transferred_shards += 1;
                            transferred_docs += n_docs;
                            if let Ok(mut sg) = self.synced_shards.write() {
                                sg.insert((meta.name.clone(), a.shard_id));
                            }
                            info!(
                                node = %self.config.node_id,
                                index = %meta.name,
                                shard = a.shard_id,
                                from = %src_peer,
                                docs = n_docs,
                                "rebalance shard sync complete"
                            );
                        }
                        Err(err) => {
                            warn!(
                                index = %meta.name,
                                shard = a.shard_id,
                                from = %src_peer,
                                %err,
                                "rebalance pull failed; will retry on next pass"
                            );
                        }
                    }
                } else {
                    // No other peer hosts this shard yet (fresh index) -> mark synced
                    if let Ok(mut sg) = self.synced_shards.write() {
                        sg.insert((meta.name.clone(), a.shard_id));
                    }
                }
            }

            // Reclaim stale shards this node no longer owns ONLY once the new primary confirms synced!
            let local_for_index: Vec<u32> = self
                .engine
                .list_local_shards()
                .into_iter()
                .filter(|(idx, _, _)| idx == &meta.name)
                .map(|(_, sid, _)| sid)
                .collect();
            for sid in local_for_index {
                if desired_local.contains(&sid) {
                    continue;
                }
                if let Some(assign) = assignments.iter().find(|a| a.shard_id == sid) {
                    let new_primary_ready = peer_shards_snap
                        .get(&assign.primary)
                        .is_some_and(|set| set.contains(&(meta.name.clone(), sid)));
                    if new_primary_ready {
                        let _ = self.engine.delete_shard(&meta.name, sid);
                        if let Ok(mut sg) = self.synced_shards.write() {
                            sg.remove(&(meta.name.clone(), sid));
                        }
                        info!(
                            node = %self.config.node_id,
                            index = %meta.name,
                            shard = sid,
                            new_primary = %assign.primary,
                            "dropped reclaimed shard after new primary synced"
                        );
                    }
                }
            }
        }

        if transferred_shards > 0 {
            self.rebalance_runs.fetch_add(1, Ordering::Relaxed);
            self.rebalanced_docs
                .fetch_add(transferred_docs, Ordering::Relaxed);
        }

        (transferred_shards, transferred_docs)
    }

    fn pull_shard_from_peer(
        &self,
        peer_addr: &str,
        meta: &ClusterIndexMeta,
        shard_id: u32,
    ) -> EngineResult<u64> {
        let mut offset = 0usize;
        let limit = self.config.rebalance_chunk_docs;
        let mut total_docs = 0u64;

        loop {
            let path = format!(
                "/_internal/shard/{}/{}/_export?offset={}&limit={}",
                url_encode_segment(&meta.name),
                shard_id,
                offset,
                limit
            );
            let resp = self
                .transport
                .get(peer_addr, &path)
                .map_err(|e| EngineError::Internal(format!("export request failed: {e}")))?;
            if resp.status != 200 {
                return Err(EngineError::Internal(format!(
                    "export returned HTTP {}",
                    resp.status
                )));
            }
            let page: ExportPageResponse = serde_json::from_slice(&resp.body)
                .map_err(|e| EngineError::Internal(format!("invalid export payload: {e}")))?;

            if !page.docs.is_empty() {
                let mut ndjson = Vec::with_capacity(page.docs.len() * 128);
                for (id, raw_src) in &page.docs {
                    ndjson.extend_from_slice(b"{\"index\":{\"_id\":");
                    crate::dsl::write_json_str(&mut ndjson, id);
                    ndjson.extend_from_slice(b"}}\n");
                    ndjson.extend_from_slice(raw_src.trim().as_bytes());
                    ndjson.push(b'\n');
                }
                let _ = self.execute_local_shard_bulk(meta, shard_id, &ndjson, !page.has_more)?;
                total_docs += page.docs.len() as u64;
                offset += page.docs.len();
            }

            if !page.has_more {
                break;
            }
            if !self.config.rebalance_chunk_delay.is_zero() {
                std::thread::sleep(self.config.rebalance_chunk_delay);
            }
        }

        Ok(total_docs)
    }

    pub fn export_local_shard_page(
        &self,
        index: &str,
        shard_id: u32,
        offset: usize,
        limit: usize,
    ) -> EngineResult<ExportPageResponse> {
        let Some(managed) = self.engine.get_shard(index, shard_id) else {
            return Ok(ExportPageResponse {
                docs: Vec::new(),
                has_more: false,
            });
        };
        let Some(rt) = managed.runtime_if_ready()? else {
            return Ok(ExportPageResponse {
                docs: Vec::new(),
                has_more: false,
            });
        };
        let (docs, has_more) = rt.export_docs_page(offset, limit)?;
        Ok(ExportPageResponse { docs, has_more })
    }

    /// JSON topology view for `GET /_cluster/state` and `GET /_cluster/health`.
    pub fn topology_json(&self) -> Value {
        let nodes = self.all_nodes();
        let mut indices_map = Map::new();
        for meta in self.active_indices() {
            let assignments = self.shard_assignments(&meta);
            indices_map.insert(
                meta.name.clone(),
                json!({
                    "number_of_shards": meta.number_of_shards,
                    "number_of_replicas": meta.number_of_replicas,
                    "default_durability": meta.default_durability.as_str(),
                    "epoch": meta.epoch,
                    "shards": assignments
                }),
            );
        }
        json!({
            "node_id": self.config.node_id,
            "advertise_addr": self.config.advertise_addr,
            "default_durability": self.config.default_durability.as_str(),
            "nodes": nodes,
            "indices": indices_map,
            "stats": self.stats_view()
        })
    }
}

impl Drop for ClusterCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn peer_error_from_response(status: u16, body: &[u8]) -> EngineError {
    if let Ok(v) = serde_json::from_slice::<Value>(body) {
        if let Some(err_obj) = v.get("error").and_then(|e| e.as_object()) {
            let etype = err_obj.get("type").and_then(|s| s.as_str()).unwrap_or("");
            let reason = err_obj
                .get("reason")
                .and_then(|s| s.as_str())
                .unwrap_or("remote shard error")
                .to_string();
            return match etype {
                "index_not_found_exception" => EngineError::IndexNotFound(reason),
                "resource_already_exists_exception" => EngineError::IndexAlreadyExists(reason),
                "version_conflict_engine_exception" => EngineError::VersionConflict(reason),
                "document_missing_exception" => EngineError::DocumentMissing(reason),
                "parsing_exception" => EngineError::QueryParsing(reason),
                "illegal_argument_exception" => EngineError::IllegalArgument(reason),
                _ => {
                    if status == 400 {
                        EngineError::IllegalArgument(reason)
                    } else if status == 409 {
                        EngineError::VersionConflict(reason)
                    } else {
                        EngineError::Internal(reason)
                    }
                }
            };
        }
    }
    EngineError::Internal(format!("remote peer error (HTTP {status})"))
}
