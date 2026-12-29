use std::fmt::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use http::StatusCode;

use crate::engine::Engine;

const NUM_SHARDS: usize = 32;
const NUM_ROUTES: usize = 7;
const NUM_STATUS_CLASSES: usize = 3;

/// Upper bounds (in microseconds) for the Prometheus HTTP duration histogram.
const HIST_BOUNDS_US: [u64; 13] = [
    500,       // 0.0005s
    1_000,     // 0.001s
    2_500,     // 0.0025s
    5_000,     // 0.005s
    10_000,    // 0.01s
    25_000,    // 0.025s
    50_000,    // 0.05s
    100_000,   // 0.1s
    250_000,   // 0.25s
    500_000,   // 0.5s
    1_000_000, // 1.0s
    2_500_000, // 2.5s
    5_000_000, // 5.0s
];

const HIST_LABELS: [&str; 13] = [
    "0.0005", "0.001", "0.0025", "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1",
    "2.5", "5",
];

#[derive(Debug, Clone, Copy)]
#[repr(usize)]
pub enum MetricRoute {
    Search = 0,
    Bulk = 1,
    Doc = 2,
    Index = 3,
    Cluster = 4,
    Metrics = 5,
    Other = 6,
}

const ROUTE_LABELS: [&str; NUM_ROUTES] = [
    "search", "bulk", "doc", "index", "cluster", "metrics", "other",
];

const STATUS_LABELS: [&str; NUM_STATUS_CLASSES] = ["2xx", "4xx", "5xx"];

static NEXT_THREAD_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_SHARD_IDX: usize = NEXT_THREAD_SHARD.fetch_add(1, Ordering::Relaxed) & (NUM_SHARDS - 1);
}

#[inline]
fn current_shard_idx() -> usize {
    THREAD_SHARD_IDX.with(|&idx| idx)
}

/// 128-byte cache-line-aligned per-worker shard (eliminates cross-core false sharing on both
/// Apple Silicon 128B cache lines and x86_64 64B cache lines).
#[repr(align(128))]
struct MetricShard {
    inflight: AtomicI64,
    requests: [[AtomicU64; NUM_STATUS_CLASSES]; NUM_ROUTES],
    hist_buckets: [AtomicU64; 14],
    duration_sum_us: AtomicU64,
    duration_count: AtomicU64,
}

impl MetricShard {
    fn new() -> Self {
        Self {
            inflight: AtomicI64::new(0),
            requests: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            hist_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            duration_sum_us: AtomicU64::new(0),
            duration_count: AtomicU64::new(0),
        }
    }
}

/// Lock-free, cache-line-sharded Prometheus metrics collector.
/// Each worker thread writes exclusively to its own 128-byte-aligned shard (zero cross-core
/// atomic contention on the hot path); shards are aggregated only when `/_metrics` is scraped.
pub struct MetricsRegistry {
    start_time: Instant,
    shards: Box<[MetricShard; NUM_SHARDS]>,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),
            shards: Box::new(std::array::from_fn(|_| MetricShard::new())),
        }
    }

    #[inline]
    pub fn inc_inflight(&self) {
        self.shards[current_shard_idx()]
            .inflight
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn dec_inflight(&self) {
        self.shards[current_shard_idx()]
            .inflight
            .fetch_sub(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record(&self, route: MetricRoute, status: StatusCode, elapsed: Duration) {
        let shard = &self.shards[current_shard_idx()];
        let sc = status.as_u16();
        let status_idx = if sc >= 500 {
            2
        } else if sc >= 400 {
            1
        } else {
            0
        };
        shard.requests[route as usize][status_idx].fetch_add(1, Ordering::Relaxed);

        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        shard.duration_sum_us.fetch_add(us, Ordering::Relaxed);
        shard.duration_count.fetch_add(1, Ordering::Relaxed);

        let mut bucket_idx = HIST_BOUNDS_US.len();
        for (i, &bound) in HIST_BOUNDS_US.iter().enumerate() {
            if us <= bound {
                bucket_idx = i;
                break;
            }
        }
        shard.hist_buckets[bucket_idx].fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, engine: &Engine) -> String {
        let mut out = String::with_capacity(4096);

        let uptime = self.start_time.elapsed().as_secs_f64();
        let _ = writeln!(out, "# HELP sam_process_uptime_seconds Process uptime in seconds.");
        let _ = writeln!(out, "# TYPE sam_process_uptime_seconds gauge");
        let _ = writeln!(out, "sam_process_uptime_seconds {:.3}", uptime);

        if let Some(rss) = process_resident_memory_bytes() {
            let _ = writeln!(
                out,
                "# HELP sam_process_resident_memory_bytes Resident memory size in bytes."
            );
            let _ = writeln!(out, "# TYPE sam_process_resident_memory_bytes gauge");
            let _ = writeln!(out, "sam_process_resident_memory_bytes {}", rss);
        }

        let mut inflight_sum = 0i64;
        let mut req_totals = [[0u64; NUM_STATUS_CLASSES]; NUM_ROUTES];
        let mut bucket_totals = [0u64; 14];
        let mut duration_sum_us = 0u64;
        let mut duration_count = 0u64;

        for shard in self.shards.iter() {
            inflight_sum += shard.inflight.load(Ordering::Relaxed);
            for r in 0..NUM_ROUTES {
                for s in 0..NUM_STATUS_CLASSES {
                    req_totals[r][s] += shard.requests[r][s].load(Ordering::Relaxed);
                }
            }
            for b in 0..14 {
                bucket_totals[b] += shard.hist_buckets[b].load(Ordering::Relaxed);
            }
            duration_sum_us += shard.duration_sum_us.load(Ordering::Relaxed);
            duration_count += shard.duration_count.load(Ordering::Relaxed);
        }

        let _ = writeln!(
            out,
            "# HELP sam_http_inflight_requests Current number of in-flight HTTP requests."
        );
        let _ = writeln!(out, "# TYPE sam_http_inflight_requests gauge");
        let _ = writeln!(out, "sam_http_inflight_requests {}", inflight_sum.max(0));

        let _ = writeln!(
            out,
            "# HELP sam_http_requests_total Total HTTP requests handled by route and status class."
        );
        let _ = writeln!(out, "# TYPE sam_http_requests_total counter");
        for (r_idx, r_label) in ROUTE_LABELS.iter().enumerate() {
            for (s_idx, s_label) in STATUS_LABELS.iter().enumerate() {
                let count = req_totals[r_idx][s_idx];
                if count > 0 {
                    let _ = writeln!(
                        out,
                        "sam_http_requests_total{{route=\"{}\",status=\"{}\"}} {}",
                        r_label, s_label, count
                    );
                }
            }
        }

        let _ = writeln!(
            out,
            "# HELP sam_http_request_duration_seconds HTTP request latency histogram in seconds."
        );
        let _ = writeln!(out, "# TYPE sam_http_request_duration_seconds histogram");
        let mut cumulative = 0u64;
        for (i, label) in HIST_LABELS.iter().enumerate() {
            cumulative += bucket_totals[i];
            let _ = writeln!(
                out,
                "sam_http_request_duration_seconds_bucket{{le=\"{}\"}} {}",
                label, cumulative
            );
        }
        cumulative += bucket_totals[HIST_BOUNDS_US.len()];
        let _ = writeln!(
            out,
            "sam_http_request_duration_seconds_bucket{{le=\"+Inf\"}} {}",
            cumulative
        );
        let sum_secs = duration_sum_us as f64 / 1_000_000.0;
        let _ = writeln!(out, "sam_http_request_duration_seconds_sum {:.6}", sum_secs);
        let _ = writeln!(
            out,
            "sam_http_request_duration_seconds_count {}",
            duration_count
        );

        let _ = writeln!(out, "# HELP sam_query_cache_hits_total Query cache hits.");
        let _ = writeln!(out, "# TYPE sam_query_cache_hits_total counter");
        let _ = writeln!(out, "sam_query_cache_hits_total {}", engine.query_cache.hits());

        let _ = writeln!(out, "# HELP sam_query_cache_misses_total Query cache misses.");
        let _ = writeln!(out, "# TYPE sam_query_cache_misses_total counter");
        let _ = writeln!(
            out,
            "sam_query_cache_misses_total {}",
            engine.query_cache.misses()
        );

        let _ = writeln!(
            out,
            "# HELP sam_query_cache_entries Current number of cached query responses."
        );
        let _ = writeln!(out, "# TYPE sam_query_cache_entries gauge");
        let _ = writeln!(out, "sam_query_cache_entries {}", engine.query_cache.entries());

        let indices = engine.list_all_indices();
        let _ = writeln!(out, "# HELP sam_indices_total Number of managed indices.");
        let _ = writeln!(out, "# TYPE sam_indices_total gauge");
        let _ = writeln!(out, "sam_indices_total {}", indices.len());

        let _ = writeln!(
            out,
            "# HELP sam_index_docs_total Number of live searchable documents per index."
        );
        let _ = writeln!(out, "# TYPE sam_index_docs_total gauge");
        let mut seg_lines = String::new();
        for idx in &indices {
            let escaped = escape_prom_label(&idx.name);
            let (docs, segs) = match idx.runtime_if_ready() {
                Ok(Some(rt)) => (rt.num_docs(), rt.num_segments()),
                _ => (0, 0),
            };
            let _ = writeln!(out, "sam_index_docs_total{{index=\"{}\"}} {}", escaped, docs);
            let _ = writeln!(
                seg_lines,
                "sam_index_segments_total{{index=\"{}\"}} {}",
                escaped, segs
            );
        }

        let _ = writeln!(
            out,
            "# HELP sam_index_segments_total Number of searchable Tantivy segments per index."
        );
        let _ = writeln!(out, "# TYPE sam_index_segments_total gauge");
        out.push_str(&seg_lines);

        out
    }
}

fn escape_prom_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Returns current process resident set size (RSS) in bytes.
#[cfg(target_os = "macos")]
pub fn process_resident_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct TimeValue {
        seconds: i32,
        microseconds: i32,
    }

    #[repr(C)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: TimeValue,
        system_time: TimeValue,
        policy: i32,
        suspend_count: i32,
    }

    const MACH_TASK_BASIC_INFO: u32 = 20;
    const KERN_SUCCESS: i32 = 0;

    extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut info = std::mem::MaybeUninit::<MachTaskBasicInfo>::zeroed();
    let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `info` is properly sized and aligned for `MACH_TASK_BASIC_INFO`.
    let kr = unsafe { task_info(mach_task_self(), MACH_TASK_BASIC_INFO, info.as_mut_ptr(), &mut count) };
    if kr == KERN_SUCCESS {
        let info = unsafe { info.assume_init() };
        Some(info.resident_size)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub fn process_resident_memory_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard POSIX query.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size > 0 {
        Some(resident_pages.saturating_mul(page_size as u64))
    } else {
        None
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn process_resident_memory_bytes() -> Option<u64> {
    None
}
