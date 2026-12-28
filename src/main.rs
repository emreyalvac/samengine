use std::env;
use std::net::SocketAddr;
use std::time::Duration;

use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

use sam_engine::api::build_router;
use sam_engine::engine::{Engine, EngineConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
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
        .map(|ms| if ms == 0 { None } else { Some(Duration::from_millis(ms)) })
        .unwrap_or(Some(Duration::from_millis(1000)));

    let writer_memory_bytes = env::var("SAM_WRITER_HEAP_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(15_000_000);

    let config = EngineConfig {
        node_name: env::var("SAM_NODE_NAME").unwrap_or_else(|_| "sam-node-1".to_string()),
        cluster_name: env::var("SAM_CLUSTER_NAME").unwrap_or_else(|_| "sam-cluster".to_string()),
        writer_memory_bytes,
        auto_refresh_interval: refresh_interval,
    };

    let engine = Engine::new_in_memory(config);
    let _bg_refresh = engine.spawn_background_refresh();

    let app = build_router(engine.clone());
    let listener = TcpListener::bind(bind_addr).await?;
    info!(
        addr = %bind_addr,
        storage = engine.storage_mode(),
        refresh_ms = ?refresh_interval.map(|d| d.as_millis()),
        "sam_engine listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received, stopping sam_engine");
}
