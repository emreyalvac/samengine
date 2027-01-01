//! Configurable replication engine supporting Couchbase-style `DurabilityLevel::None`
//! (async mini-batch queue), `Majority` (quorum), and `All` (strict synchronous).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;
use tracing::warn;

use crate::cluster::topology::DurabilityLevel;
use crate::cluster::transport::PeerTransport;
use crate::error::{EngineError, EngineResult};

#[derive(Debug, Clone)]
pub enum ReplicaOp {
    Upsert {
        peer_addr: String,
        index: String,
        shard_id: u32,
        id: String,
        raw_source: String,
    },
    Delete {
        peer_addr: String,
        index: String,
        shard_id: u32,
        id: String,
    },
    BulkNdjson {
        peer_addr: String,
        index: String,
        shard_id: u32,
        ndjson: Vec<u8>,
        op_count: u64,
    },
}

#[derive(Debug, Default)]
pub struct ReplicationStats {
    pub async_enqueued: AtomicU64,
    pub async_flushed_ops: AtomicU64,
    pub async_flushed_batches: AtomicU64,
    pub async_failed_batches: AtomicU64,
    pub sync_ops: AtomicU64,
    pub sync_failed: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplicationStatsSnapshot {
    pub async_enqueued: u64,
    pub async_flushed_ops: u64,
    pub async_flushed_batches: u64,
    pub async_failed_batches: u64,
    pub async_pending_approx: u64,
    pub sync_ops: u64,
    pub sync_failed: u64,
}

impl ReplicationStats {
    pub fn snapshot(&self) -> ReplicationStatsSnapshot {
        let enq = self.async_enqueued.load(Ordering::Relaxed);
        let flushed = self.async_flushed_ops.load(Ordering::Relaxed);
        ReplicationStatsSnapshot {
            async_enqueued: enq,
            async_flushed_ops: flushed,
            async_flushed_batches: self.async_flushed_batches.load(Ordering::Relaxed),
            async_failed_batches: self.async_failed_batches.load(Ordering::Relaxed),
            async_pending_approx: enq.saturating_sub(flushed),
            sync_ops: self.sync_ops.load(Ordering::Relaxed),
            sync_failed: self.sync_failed.load(Ordering::Relaxed),
        }
    }
}

/// Asynchronous mini-batch replicator for `DurabilityLevel::None` (`?durability=none` / `async`),
/// plus parallel sync/quorum fan-out helpers for `Majority` and `All`.
pub struct Replicator {
    tx: flume::Sender<ReplicaOp>,
    transport: Arc<PeerTransport>,
    pub stats: Arc<ReplicationStats>,
    shutdown: Arc<AtomicBool>,
}

impl Replicator {
    pub fn start(
        transport: Arc<PeerTransport>,
        flush_interval: Duration,
        batch_size: usize,
    ) -> Self {
        let (tx, rx) = flume::bounded::<ReplicaOp>(65_536);
        let stats = Arc::new(ReplicationStats::default());
        let shutdown = Arc::new(AtomicBool::new(false));

        let bg_transport = Arc::clone(&transport);
        let bg_stats = Arc::clone(&stats);
        let bg_shutdown = Arc::clone(&shutdown);

        let _ = std::thread::Builder::new()
            .name("sam-async-replicator".to_string())
            .spawn(move || {
                run_replicator_loop(
                    rx,
                    bg_transport,
                    bg_stats,
                    bg_shutdown,
                    flush_interval,
                    batch_size.max(1),
                );
            });

        Self {
            tx,
            transport,
            stats,
            shutdown,
        }
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
    }

    /// Replicates a single document upsert to `replicas` according to `durability`.
    /// Returns `(successful_replica_acks, failed_replica_acks)`.
    pub fn replicate_upsert(
        &self,
        replicas: &[String],
        index: &str,
        shard_id: u32,
        id: &str,
        raw_source: &str,
        refresh: bool,
        durability: DurabilityLevel,
    ) -> EngineResult<(u32, u32)> {
        if replicas.is_empty() {
            return Ok((0, 0));
        }

        match durability {
            DurabilityLevel::None => {
                for peer in replicas {
                    self.enqueue_async(ReplicaOp::Upsert {
                        peer_addr: peer.clone(),
                        index: index.to_string(),
                        shard_id,
                        id: id.to_string(),
                        raw_source: raw_source.to_string(),
                    });
                }
                Ok((0, 0))
            }
            DurabilityLevel::Majority | DurabilityLevel::All => {
                let path = format!(
                    "/_internal/shard/{index}/{shard_id}/_doc/{}?refresh={}&pretty=false",
                    url_encode_segment(id),
                    if refresh { "true" } else { "false" }
                );
                self.replicate_parallel(
                    replicas,
                    "PUT",
                    &path,
                    "application/json",
                    raw_source.as_bytes(),
                    durability,
                )
            }
        }
    }

    /// Replicates a single document deletion to `replicas` according to `durability`.
    pub fn replicate_delete(
        &self,
        replicas: &[String],
        index: &str,
        shard_id: u32,
        id: &str,
        refresh: bool,
        durability: DurabilityLevel,
    ) -> EngineResult<(u32, u32)> {
        if replicas.is_empty() {
            return Ok((0, 0));
        }

        match durability {
            DurabilityLevel::None => {
                for peer in replicas {
                    self.enqueue_async(ReplicaOp::Delete {
                        peer_addr: peer.clone(),
                        index: index.to_string(),
                        shard_id,
                        id: id.to_string(),
                    });
                }
                Ok((0, 0))
            }
            DurabilityLevel::Majority | DurabilityLevel::All => {
                let path = format!(
                    "/_internal/shard/{index}/{shard_id}/_doc/{}?refresh={}&pretty=false",
                    url_encode_segment(id),
                    if refresh { "true" } else { "false" }
                );
                self.replicate_parallel(replicas, "DELETE", &path, "application/json", &[], durability)
            }
        }
    }

    /// Replicates a shard-scoped NDJSON bulk payload to `replicas` according to `durability`.
    pub fn replicate_bulk(
        &self,
        replicas: &[String],
        index: &str,
        shard_id: u32,
        ndjson: &[u8],
        op_count: u64,
        refresh: bool,
        durability: DurabilityLevel,
    ) -> EngineResult<(u32, u32)> {
        if replicas.is_empty() || ndjson.is_empty() {
            return Ok((0, 0));
        }

        match durability {
            DurabilityLevel::None => {
                for peer in replicas {
                    self.enqueue_async(ReplicaOp::BulkNdjson {
                        peer_addr: peer.clone(),
                        index: index.to_string(),
                        shard_id,
                        ndjson: ndjson.to_vec(),
                        op_count,
                    });
                }
                Ok((0, 0))
            }
            DurabilityLevel::Majority | DurabilityLevel::All => {
                let path = format!(
                    "/_internal/shard/{index}/{shard_id}/_bulk?refresh={}&pretty=false",
                    if refresh { "true" } else { "false" }
                );
                self.replicate_parallel(
                    replicas,
                    "POST",
                    &path,
                    "application/x-ndjson",
                    ndjson,
                    durability,
                )
            }
        }
    }

    fn enqueue_async(&self, op: ReplicaOp) {
        let count = match &op {
            ReplicaOp::BulkNdjson { op_count, .. } => *op_count,
            _ => 1,
        };
        if self.tx.try_send(op).is_ok() {
            self.stats.async_enqueued.fetch_add(count, Ordering::Relaxed);
        } else {
            // Queue saturated: drop backpressure counter rather than stalling primary write path
            self.stats
                .async_failed_batches
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn replicate_parallel(
        &self,
        replicas: &[String],
        method: &str,
        path: &str,
        content_type: &str,
        body: &[u8],
        durability: DurabilityLevel,
    ) -> EngineResult<(u32, u32)> {
        let total_copies = 1 + replicas.len();
        let required_total_acks = match durability {
            DurabilityLevel::None => 1,
            DurabilityLevel::Majority => (total_copies / 2) + 1,
            DurabilityLevel::All => total_copies,
        };
        let required_replica_acks = required_total_acks.saturating_sub(1);

        let results: Vec<Result<u16, String>> = if replicas.len() == 1 {
            vec![self
                .transport
                .send(&replicas[0], method, path, content_type, body)
                .map(|r| r.status)]
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = replicas
                    .iter()
                    .map(|peer| {
                        let transport = &self.transport;
                        s.spawn(move || {
                            transport
                                .send(peer, method, path, content_type, body)
                                .map(|r| r.status)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("replica worker panicked".to_string()))
                    })
                    .collect()
            })
        };

        let mut ok_count = 0usize;
        let mut fail_count = 0usize;
        let mut last_err = String::new();
        for res in results {
            match res {
                Ok(status) if (200..300).contains(&status) || status == 404 => {
                    ok_count += 1;
                    self.stats.sync_ops.fetch_add(1, Ordering::Relaxed);
                }
                Ok(status) => {
                    fail_count += 1;
                    self.stats.sync_failed.fetch_add(1, Ordering::Relaxed);
                    last_err = format!("replica returned HTTP {status}");
                }
                Err(e) => {
                    fail_count += 1;
                    self.stats.sync_failed.fetch_add(1, Ordering::Relaxed);
                    last_err = e;
                }
            }
        }

        if ok_count < required_replica_acks {
            return Err(EngineError::Internal(format!(
                "replication durability [{}] failed: got {}/{} replica acks ({})",
                durability.as_str(),
                ok_count,
                required_replica_acks,
                last_err
            )));
        }

        Ok((ok_count as u32, fail_count as u32))
    }
}

impl Drop for Replicator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_replicator_loop(
    rx: flume::Receiver<ReplicaOp>,
    transport: Arc<PeerTransport>,
    stats: Arc<ReplicationStats>,
    shutdown: Arc<AtomicBool>,
    flush_interval: Duration,
    batch_size: usize,
) {
    // Key: (peer_addr, index, shard_id) -> (ndjson_bytes, op_count)
    let mut pending: HashMap<(String, String, u32), (Vec<u8>, u64)> = HashMap::new();
    let mut buffered_ops: usize = 0;
    let mut last_flush = Instant::now();

    loop {
        let timeout = if buffered_ops > 0 {
            flush_interval.saturating_sub(last_flush.elapsed())
        } else {
            Duration::from_millis(50)
        };

        match rx.recv_timeout(timeout) {
            Ok(op) => {
                append_op_to_batch(&mut pending, op, &mut buffered_ops);
                // Drain any immediately available ops without sleeping up to batch_size
                while buffered_ops < batch_size {
                    match rx.try_recv() {
                        Ok(more) => append_op_to_batch(&mut pending, more, &mut buffered_ops),
                        Err(_) => break,
                    }
                }
                if buffered_ops >= batch_size || last_flush.elapsed() >= flush_interval {
                    flush_batches(&mut pending, &transport, &stats);
                    buffered_ops = 0;
                    last_flush = Instant::now();
                }
            }
            Err(flume::RecvTimeoutError::Timeout) => {
                if buffered_ops > 0 {
                    flush_batches(&mut pending, &transport, &stats);
                    buffered_ops = 0;
                    last_flush = Instant::now();
                }
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
            }
            Err(flume::RecvTimeoutError::Disconnected) => {
                if buffered_ops > 0 {
                    flush_batches(&mut pending, &transport, &stats);
                }
                break;
            }
        }
    }
}

fn append_op_to_batch(
    pending: &mut HashMap<(String, String, u32), (Vec<u8>, u64)>,
    op: ReplicaOp,
    buffered_ops: &mut usize,
) {
    match op {
        ReplicaOp::Upsert {
            peer_addr,
            index,
            shard_id,
            id,
            raw_source,
        } => {
            let entry = pending
                .entry((peer_addr, index, shard_id))
                .or_insert_with(|| (Vec::with_capacity(4096), 0));
            entry.0.extend_from_slice(b"{\"index\":{\"_id\":");
            crate::dsl::write_json_str(&mut entry.0, &id);
            entry.0.extend_from_slice(b"}}\n");
            entry.0.extend_from_slice(raw_source.trim().as_bytes());
            entry.0.push(b'\n');
            entry.1 += 1;
            *buffered_ops += 1;
        }
        ReplicaOp::Delete {
            peer_addr,
            index,
            shard_id,
            id,
        } => {
            let entry = pending
                .entry((peer_addr, index, shard_id))
                .or_insert_with(|| (Vec::with_capacity(1024), 0));
            entry.0.extend_from_slice(b"{\"delete\":{\"_id\":");
            crate::dsl::write_json_str(&mut entry.0, &id);
            entry.0.extend_from_slice(b"}}\n");
            entry.1 += 1;
            *buffered_ops += 1;
        }
        ReplicaOp::BulkNdjson {
            peer_addr,
            index,
            shard_id,
            ndjson,
            op_count,
        } => {
            let entry = pending
                .entry((peer_addr, index, shard_id))
                .or_insert_with(|| (Vec::with_capacity(ndjson.len()), 0));
            entry.0.extend_from_slice(&ndjson);
            if !entry.0.ends_with(b"\n") {
                entry.0.push(b'\n');
            }
            entry.1 += op_count;
            *buffered_ops += op_count as usize;
        }
    }
}

fn flush_batches(
    pending: &mut HashMap<(String, String, u32), (Vec<u8>, u64)>,
    transport: &Arc<PeerTransport>,
    stats: &Arc<ReplicationStats>,
) {
    let drained: Vec<((String, String, u32), (Vec<u8>, u64))> = pending.drain().collect();
    if drained.is_empty() {
        return;
    }

    let flush_one = |peer_addr: &str, index: &str, shard_id: u32, payload: &[u8], ops: u64| {
        let path = format!("/_internal/shard/{index}/{shard_id}/_bulk?refresh=false&pretty=false");
        match transport.send(peer_addr, "POST", &path, "application/x-ndjson", payload) {
            Ok(resp) if (200..300).contains(&resp.status) => {
                stats.async_flushed_ops.fetch_add(ops, Ordering::Relaxed);
                stats.async_flushed_batches.fetch_add(1, Ordering::Relaxed);
            }
            Ok(resp) => {
                stats.async_failed_batches.fetch_add(1, Ordering::Relaxed);
                warn!(
                    peer = %peer_addr,
                    index = %index,
                    shard = shard_id,
                    status = resp.status,
                    "async replica batch returned non-2xx"
                );
            }
            Err(err) => {
                stats.async_failed_batches.fetch_add(1, Ordering::Relaxed);
                warn!(
                    peer = %peer_addr,
                    index = %index,
                    shard = shard_id,
                    %err,
                    "async replica batch delivery failed"
                );
            }
        }
    };

    if drained.len() == 1 {
        let ((peer, idx, shard), (payload, ops)) = &drained[0];
        flush_one(peer, idx, *shard, payload, *ops);
    } else {
        std::thread::scope(|s| {
            for ((peer, idx, shard), (payload, ops)) in &drained {
                s.spawn(move || {
                    flush_one(peer, idx, *shard, payload, *ops);
                });
            }
        });
    }
}

pub fn url_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{b:02X}"));
        }
    }
    out
}
