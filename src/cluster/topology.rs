use std::env;
use std::net::SocketAddr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{EngineError, EngineResult};
use crate::models::CreateIndexRequest;

/// Write replication durability mode — modeled after Couchbase's `DurabilityLevel` and
/// Elasticsearch's replication semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DurabilityLevel {
    /// Primary writes locally (immediately searchable via write buffer) and returns `200/201`
    /// without waiting for replica RTT. A background per-shard queue flushes mini-batches to
    /// replicas asynchronously (`?durability=none` or `?replication=async`).
    None,
    /// Primary waits for a majority of active copies (`(1 + active_replicas) / 2 + 1`) to ack
    /// before returning (`?durability=majority` or `?replication=quorum`).
    Majority,
    /// Primary waits for all active replicas to ack synchronously before returning
    /// (`?durability=all` or `?replication=sync`).
    All,
}

impl Default for DurabilityLevel {
    fn default() -> Self {
        DurabilityLevel::All
    }
}

impl DurabilityLevel {
    pub fn parse_str(raw: &str) -> EngineResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "async" | "fire_and_forget" => Ok(DurabilityLevel::None),
            "majority" | "quorum" => Ok(DurabilityLevel::Majority),
            "all" | "sync" => Ok(DurabilityLevel::All),
            other => Err(EngineError::IllegalArgument(format!(
                "invalid durability/replication mode [{other}]; expected none/async, majority/quorum, or all/sync"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DurabilityLevel::None => "none",
            DurabilityLevel::Majority => "majority",
            DurabilityLevel::All => "all",
        }
    }
}

/// Configuration for multi-pod cluster mode. When neither `peers` nor `discovery_dns` is set,
/// `sam_engine` runs in standalone mode with zero cluster overhead.
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    pub node_id: String,
    pub advertise_addr: String,
    pub peers: Vec<String>,
    pub discovery_dns: Option<String>,
    pub default_durability: DurabilityLevel,
    pub heartbeat_interval: Duration,
    pub peer_timeout: Duration,
    pub rebalance_delay: Duration,
    pub async_repl_flush_interval: Duration,
    pub async_repl_batch_size: usize,
    pub rebalance_chunk_docs: usize,
    pub rebalance_chunk_delay: Duration,
    pub cluster_secret: Option<String>,
}

impl ClusterConfig {
    pub fn new(node_id: impl Into<String>, advertise_addr: impl Into<String>, peers: Vec<String>) -> Self {
        let adv = normalize_addr(&advertise_addr.into());
        let cleaned_peers: Vec<String> = peers
            .into_iter()
            .map(|p| normalize_addr(&p))
            .filter(|p| !p.is_empty() && *p != adv)
            .collect();
        Self {
            node_id: node_id.into(),
            advertise_addr: adv,
            peers: cleaned_peers,
            discovery_dns: None,
            default_durability: DurabilityLevel::All,
            heartbeat_interval: Duration::from_millis(500),
            peer_timeout: Duration::from_millis(2500),
            rebalance_delay: Duration::from_millis(1200),
            async_repl_flush_interval: Duration::from_millis(2),
            async_repl_batch_size: 128,
            rebalance_chunk_docs: 2000,
            rebalance_chunk_delay: Duration::from_millis(5),
            cluster_secret: None,
        }
    }

    /// Reads cluster settings from environment variables. Returns `None` when neither
    /// `SAM_PEERS` nor `SAM_DISCOVERY_DNS` is configured (standalone zero-overhead mode).
    pub fn from_env(node_name: &str, bind_addr: SocketAddr) -> Option<Self> {
        let peers_raw = env::var("SAM_PEERS").ok().unwrap_or_default();
        let discovery_dns = env::var("SAM_DISCOVERY_DNS")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let parsed_peers: Vec<String> = peers_raw
            .split(',')
            .map(normalize_addr)
            .filter(|s| !s.is_empty())
            .collect();

        if parsed_peers.is_empty() && discovery_dns.is_none() {
            return None;
        }

        let advertise_addr = env::var("SAM_ADVERTISE_ADDR")
            .ok()
            .map(|s| normalize_addr(&s))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if bind_addr.ip().is_unspecified() {
                    format!("127.0.0.1:{}", bind_addr.port())
                } else {
                    bind_addr.to_string()
                }
            });

        let node_id = env::var("SAM_NODE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| node_name.to_string());

        let default_durability = env::var("SAM_DEFAULT_REPLICATION_MODE")
            .ok()
            .or_else(|| env::var("SAM_DEFAULT_DURABILITY").ok())
            .and_then(|v| DurabilityLevel::parse_str(&v).ok())
            .unwrap_or(DurabilityLevel::All);

        let heartbeat_interval = Duration::from_millis(
            env::var("SAM_HEARTBEAT_INTERVAL_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(500)
                .max(50),
        );
        let peer_timeout = Duration::from_millis(
            env::var("SAM_PEER_TIMEOUT_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(2500)
                .max(250),
        );
        let rebalance_delay = Duration::from_millis(
            env::var("SAM_REBALANCE_DELAY_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(1200),
        );
        let async_repl_flush_interval = Duration::from_millis(
            env::var("SAM_ASYNC_REPL_FLUSH_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(2)
                .max(1),
        );
        let async_repl_batch_size = env::var("SAM_ASYNC_REPL_BATCH_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(128)
            .max(1);
        let rebalance_chunk_docs = env::var("SAM_REBALANCE_CHUNK_DOCS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2000)
            .max(100);
        let rebalance_chunk_delay = Duration::from_millis(
            env::var("SAM_REBALANCE_CHUNK_DELAY_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(5),
        );
        let cluster_secret = env::var("SAM_CLUSTER_SECRET")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut cfg = Self::new(node_id, advertise_addr, parsed_peers);
        cfg.discovery_dns = discovery_dns;
        cfg.default_durability = default_durability;
        cfg.heartbeat_interval = heartbeat_interval;
        cfg.peer_timeout = peer_timeout;
        cfg.rebalance_delay = rebalance_delay;
        cfg.async_repl_flush_interval = async_repl_flush_interval;
        cfg.async_repl_batch_size = async_repl_batch_size;
        cfg.rebalance_chunk_docs = rebalance_chunk_docs;
        cfg.rebalance_chunk_delay = rebalance_chunk_delay;
        cfg.cluster_secret = cluster_secret;
        Some(cfg)
    }
}

pub fn normalize_addr(raw: &str) -> String {
    let s = raw.trim();
    let s = s.strip_prefix("http://").unwrap_or(s);
    let s = s.strip_prefix("https://").unwrap_or(s);
    s.trim_end_matches('/').to_string()
}

/// Live membership view of a peer node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInfo {
    pub node_id: String,
    pub advertise_addr: String,
    pub alive: bool,
    pub last_seen_ms: i64,
}

/// Cluster-wide logical index metadata gossiped between pods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterIndexMeta {
    pub name: String,
    pub number_of_shards: u32,
    pub number_of_replicas: u32,
    pub default_durability: DurabilityLevel,
    pub create_request: CreateIndexRequest,
    pub epoch: u64,
    #[serde(default)]
    pub deleted: bool,
}

impl ClusterIndexMeta {
    pub fn from_create_request(
        name: String,
        req: CreateIndexRequest,
        fallback_durability: DurabilityLevel,
        epoch: u64,
    ) -> EngineResult<Self> {
        let settings = req.settings.as_ref();
        let number_of_shards = extract_u32_setting(settings, "number_of_shards")
            .unwrap_or(1)
            .clamp(1, 256);
        let number_of_replicas = extract_u32_setting(settings, "number_of_replicas")
            .unwrap_or(0)
            .min(16);
        let default_durability = match extract_str_setting(settings, "replication_mode")
            .or_else(|| extract_str_setting(settings, "durability"))
        {
            Some(raw) => DurabilityLevel::parse_str(&raw)?,
            None => fallback_durability,
        };

        Ok(Self {
            name,
            number_of_shards,
            number_of_replicas,
            default_durability,
            create_request: req,
            epoch,
            deleted: false,
        })
    }
}

fn extract_u32_setting(settings: Option<&Value>, key: &str) -> Option<u32> {
    let obj = settings?.as_object()?;
    let val = obj
        .get("index")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(key))
        .or_else(|| obj.get(key))?;
    match val {
        Value::Number(n) => n.as_u64().map(|v| v as u32),
        Value::String(s) => s.trim().parse::<u32>().ok(),
        _ => None,
    }
}

fn extract_str_setting(settings: Option<&Value>, key: &str) -> Option<String> {
    let obj = settings?.as_object()?;
    let val = obj
        .get("index")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(key))
        .or_else(|| obj.get(key))?;
    val.as_str().map(|s| s.to_string())
}

/// Deterministic primary + replica owners for a single shard.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardAssignment {
    pub shard_id: u32,
    pub primary: String,
    pub replicas: Vec<String>,
}

/// Deterministic document-to-shard routing (`hash(routing_key) % number_of_shards`).
#[inline]
pub fn route_shard(routing_key: &str, number_of_shards: u32) -> u32 {
    if number_of_shards <= 1 {
        return 0;
    }
    (fxhash::hash64(routing_key.as_bytes()) % number_of_shards as u64) as u32
}

/// Deterministically assigns primary and replica nodes across all currently alive nodes.
/// Every pod computes the identical shard table from `(index_name, num_shards, num_replicas, alive_addrs)`.
pub fn compute_shard_assignments(
    index_name: &str,
    number_of_shards: u32,
    number_of_replicas: u32,
    alive_addrs: &[String],
) -> Vec<ShardAssignment> {
    if alive_addrs.is_empty() || number_of_shards == 0 {
        return Vec::new();
    }
    let mut sorted = alive_addrs.to_vec();
    sorted.sort();
    sorted.dedup();
    let n = sorted.len();
    let base_offset = (fxhash::hash64(index_name.as_bytes()) as usize) % n;
    let effective_replicas = (number_of_replicas as usize).min(n.saturating_sub(1));

    let mut out = Vec::with_capacity(number_of_shards as usize);
    for shard_id in 0..number_of_shards {
        let primary_idx = (base_offset + shard_id as usize) % n;
        let primary = sorted[primary_idx].clone();
        let mut replicas = Vec::with_capacity(effective_replicas);
        for r in 0..effective_replicas {
            let rep_idx = (primary_idx + 1 + r) % n;
            replicas.push(sorted[rep_idx].clone());
        }
        out.push(ShardAssignment {
            shard_id,
            primary,
            replicas,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_durability_parsing_aliases() {
        assert_eq!(DurabilityLevel::parse_str("none").unwrap(), DurabilityLevel::None);
        assert_eq!(DurabilityLevel::parse_str("async").unwrap(), DurabilityLevel::None);
        assert_eq!(DurabilityLevel::parse_str("majority").unwrap(), DurabilityLevel::Majority);
        assert_eq!(DurabilityLevel::parse_str("quorum").unwrap(), DurabilityLevel::Majority);
        assert_eq!(DurabilityLevel::parse_str("all").unwrap(), DurabilityLevel::All);
        assert_eq!(DurabilityLevel::parse_str("sync").unwrap(), DurabilityLevel::All);
        assert!(DurabilityLevel::parse_str("invalid").is_err());
    }

    #[test]
    fn test_deterministic_shard_placement_two_and_three_nodes() {
        let nodes2 = vec!["127.0.0.1:9202".to_string(), "127.0.0.1:9201".to_string()];
        let a = compute_shard_assignments("orders", 2, 1, &nodes2);
        let b = compute_shard_assignments("orders", 2, 1, &["127.0.0.1:9201".to_string(), "127.0.0.1:9202".to_string()]);
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
        assert_ne!(a[0].primary, a[1].primary);
        assert_eq!(a[0].replicas.len(), 1);
        assert_ne!(a[0].primary, a[0].replicas[0]);

        // Replicas capped at N - 1
        let single = compute_shard_assignments("orders", 2, 3, &["127.0.0.1:9201".to_string()]);
        assert!(single[0].replicas.is_empty());
        assert!(single[1].replicas.is_empty());
    }
}
