use std::env;
use std::net::SocketAddr;
use std::time::Duration;

use tracing_subscriber::EnvFilter;

use sam_engine::api::auth::AuthConfig;
use sam_engine::api::server::run_multicore_server;
use sam_engine::api::ApiRouter;
use sam_engine::cluster::topology::ClusterConfig;
use sam_engine::cluster::ClusterCoordinator;
use sam_engine::engine::{Engine, EngineConfig};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let bind_addr: SocketAddr = env::var("SAM_BIND_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:9200".to_string())
        .parse()?;

    let refresh_interval = env::var("SAM_REFRESH_INTERVAL_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|ms| {
            if ms == 0 {
                None
            } else {
                Some(Duration::from_millis(ms))
            }
        })
        .unwrap_or(Some(Duration::from_millis(1000)));

    let writer_memory_bytes = env::var("SAM_WRITER_HEAP_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(15_000_000);

    let query_cache_max_entries = env::var("SAM_QUERY_CACHE_MAX_ENTRIES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024);

    let searchable_write_buffer = env::var("SAM_SEARCHABLE_WRITE_BUFFER")
        .ok()
        .map(|v| !(v.eq_ignore_ascii_case("false") || v == "0"))
        .unwrap_or(true);

    let workers = env::var("SAM_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        });

    let config = EngineConfig {
        node_name: env::var("SAM_NODE_NAME").unwrap_or_else(|_| "sam-node-1".to_string()),
        cluster_name: env::var("SAM_CLUSTER_NAME").unwrap_or_else(|_| "sam-cluster".to_string()),
        writer_memory_bytes,
        auto_refresh_interval: refresh_interval,
        query_cache_max_entries,
        searchable_write_buffer,
    };

    let auth = AuthConfig::from_env();
    let node_name = config.node_name.clone();
    let engine = Engine::new_in_memory(config);
    let cluster = ClusterConfig::from_env(&node_name, bind_addr)
        .map(|cfg| ClusterCoordinator::start(std::sync::Arc::clone(&engine), cfg));
    let router = ApiRouter::with_auth_and_cluster(engine, auth, cluster);

    run_multicore_server(bind_addr, router, workers)?;
    Ok(())
}
