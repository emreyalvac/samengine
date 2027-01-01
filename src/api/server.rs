//! Zero-copy minimal HTTP/1.1 server built directly on `monoio` (`io_uring` on Linux, `kqueue`
//! on macOS via `FusionDriver`) and SIMD-accelerated `httparse`.

use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use http::{Method, StatusCode};
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::TcpStream;
use socket2::{Domain, Protocol, Socket, Type};
use tracing::{debug, info, warn};

use crate::api::compression::{
    compress_body, decompress_body, negotiate_accept_encoding, parse_content_encoding,
    RequestEncoding, ResponseEncoding,
};
use crate::api::http::{ApiResponse, RequestHeaders};
use crate::api::ApiRouter;

const READ_CHUNK_SIZE: usize = 8192;
const MAX_HEADERS: usize = 64;
const MAX_HEADER_BYTES: usize = 128 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_TRAILER_BYTES: usize = 64 * 1024;
const MAX_RAW_CHUNKED_BYTES: usize = MAX_BODY_BYTES + 1024 * 1024;
const MAX_RETAINED_BUF_CAP: usize = 64 * 1024;
const OFFLOAD_BODY_THRESHOLD: usize = 128 * 1024;
const IDLE_READ_TIMEOUT: Duration = Duration::from_secs(60);
const IO_TIMEOUT: Duration = Duration::from_secs(30);

type BlockingJob = Box<dyn FnOnce() + Send + 'static>;

/// Bounded background thread pool for offloading blocking work (`_bulk`, `_forcemerge`,
/// `_reindex`, `_delete_by_query`, auto-refresh, and large compressed payloads) off the
/// single-threaded `monoio` I/O reactor.
struct BlockingPool {
    tx: flume::Sender<BlockingJob>,
}

impl BlockingPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<BlockingPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(4, 32))
                .unwrap_or(8);
            let (tx, rx) = flume::bounded::<BlockingJob>(1024);
            for idx in 0..num_threads {
                let rx_c = rx.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("sam-blocking-{idx}"))
                    .spawn(move || {
                        while let Ok(job) = rx_c.recv() {
                            job();
                        }
                    });
            }
            Self { tx }
        })
    }

    async fn spawn<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (done_tx, done_rx) = flume::bounded::<Option<R>>(1);
        let job: BlockingJob = Box::new(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok();
            let _ = done_tx.send(res);
        });
        if let Err(err) = self.tx.send_async(job).await {
            (err.into_inner())();
        }
        done_rx.recv_async().await.ok().flatten()
    }
}

fn bind_std_listener(addr: SocketAddr, reuse_port: bool) -> std::io::Result<std::net::TcpListener> {
    let domain = match addr {
        SocketAddr::V4(_) => Domain::IPV4,
        SocketAddr::V6(_) => Domain::IPV6,
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    #[cfg(unix)]
    if reuse_port {
        socket.set_reuse_port(true)?;
    }
    socket.bind(&addr.into())?;
    socket.listen(2048)?;
    Ok(socket.into())
}

/// Runs a `monoio` thread-per-core server pool.
///
/// - On **Linux**, each worker binds its own `SO_REUSEPORT` `monoio::net::TcpListener` on
///   `io_uring` (kernel hashes connections evenly across all cores).
/// - On **macOS / BSD**, where `SO_REUSEPORT` does not load-balance across listeners, a dedicated
///   acceptor thread distributes accepted sockets round-robin across all `monoio` (`kqueue`)
///   worker threads so every CPU core stays evenly utilized.
pub fn run_multicore_server(
    addr: SocketAddr,
    router: Arc<ApiRouter>,
    workers: usize,
) -> std::io::Result<()> {
    let workers = workers.max(1);
    info!(
        %addr,
        workers,
        storage = router.engine().storage_mode(),
        driver = if cfg!(target_os = "linux") {
            "monoio (io_uring/fusion + SO_REUSEPORT)"
        } else {
            "monoio (kqueue/fusion + round-robin multi-core)"
        },
        "sam_engine listening"
    );

    #[cfg(target_os = "linux")]
    {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for worker_id in 1..workers {
            let router_clone = Arc::clone(&router);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("sam-worker-{worker_id}"))
                    .spawn(move || {
                        if let Err(err) = run_reuseport_worker(addr, router_clone, false) {
                            warn!(worker_id, %err, "monoio worker exited with error");
                        }
                    })?,
            );
        }
        run_reuseport_worker(addr, router, true)?;
        for h in handles {
            let _ = h.join();
        }
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    {
        let listener = bind_std_listener(addr, false)?;
        let mut senders = Vec::with_capacity(workers);
        let mut handles = Vec::with_capacity(workers);

        for worker_id in 0..workers {
            let (tx, rx) = flume::unbounded::<std::net::TcpStream>();
            senders.push(tx);
            let router_clone = Arc::clone(&router);
            let enable_refresh = worker_id == 0;
            handles.push(
                std::thread::Builder::new()
                    .name(format!("sam-worker-{worker_id}"))
                    .spawn(move || {
                        if let Err(err) = run_channel_worker(rx, router_clone, enable_refresh) {
                            warn!(worker_id, %err, "monoio worker exited with error");
                        }
                    })?,
            );
        }

        let mut next_worker = 0usize;
        for incoming in listener.incoming() {
            match incoming {
                Ok(std_stream) => {
                    let _ = std_stream.set_nodelay(true);
                    let _ = std_stream.set_nonblocking(true);
                    let target = next_worker % workers;
                    next_worker = next_worker.wrapping_add(1);
                    if senders[target].send(std_stream).is_err() {
                        warn!(target, "worker channel closed");
                    }
                }
                Err(err) => {
                    warn!(%err, "accept error");
                }
            }
        }

        drop(senders);
        for h in handles {
            let _ = h.join();
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn run_reuseport_worker(
    addr: SocketAddr,
    router: Arc<ApiRouter>,
    enable_auto_refresh: bool,
) -> std::io::Result<()> {
    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .enable_timer()
        .build()?;

    rt.block_on(async move {
        spawn_refresh_timer(&router, enable_auto_refresh);
        let std_listener = bind_std_listener(addr, true)?;
        std_listener.set_nonblocking(true)?;
        let listener = monoio::net::TcpListener::from_std(std_listener)?;
        loop {
            match listener.accept().await {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nodelay(true);
                    let router_c = Arc::clone(&router);
                    monoio::spawn(async move {
                        handle_connection(stream, router_c).await;
                    });
                }
                Err(err) => warn!(%err, "accept error"),
            }
        }
    })
}

#[cfg(not(target_os = "linux"))]
fn run_channel_worker(
    rx: flume::Receiver<std::net::TcpStream>,
    router: Arc<ApiRouter>,
    enable_auto_refresh: bool,
) -> std::io::Result<()> {
    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .enable_timer()
        .build()?;

    rt.block_on(async move {
        spawn_refresh_timer(&router, enable_auto_refresh);
        while let Ok(std_stream) = rx.recv_async().await {
            match TcpStream::from_std(std_stream) {
                Ok(stream) => {
                    let router_c = Arc::clone(&router);
                    monoio::spawn(async move {
                        handle_connection(stream, router_c).await;
                    });
                }
                Err(err) => debug!(%err, "failed to adopt tcp stream into monoio"),
            }
        }
        Ok(())
    })
}

fn spawn_refresh_timer(router: &Arc<ApiRouter>, enable_auto_refresh: bool) {
    if !enable_auto_refresh {
        return;
    }
    if let Some(interval_dur) = router.engine().config.auto_refresh_interval {
        let engine = Arc::clone(router.engine());
        monoio::spawn(async move {
            let mut ticker = monoio::time::interval(interval_dur);
            loop {
                ticker.tick().await;
                let eng = Arc::clone(&engine);
                BlockingPool::global()
                    .spawn(move || eng.refresh_dirty_indices())
                    .await;
            }
        });
    }
}

#[derive(Debug, Clone, Copy)]
enum BodyMode {
    Empty,
    ContentLength(usize),
    Chunked,
}

enum ChunkedError {
    BadRequest,
    PayloadTooLarge,
    IoOrTimeout,
}

async fn write_all_timeout(
    stream: &mut TcpStream,
    buf: Vec<u8>,
) -> (Result<(), std::io::Error>, Vec<u8>) {
    match monoio::time::timeout(IO_TIMEOUT, stream.write_all(buf)).await {
        Ok((res, returned)) => (res.map(|_| ()), returned),
        Err(_) => (
            Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "socket write timed out",
            )),
            Vec::new(),
        ),
    }
}

/// Handles a single TCP connection with HTTP/1.1 Keep-Alive, SIMD `httparse` header parsing,
/// reusable read/write buffers (bounded across idle cycles), RFC 9112 framing validation,
/// `Content-Length`, bounded `Transfer-Encoding: chunked`, and `Expect: 100-continue`.
pub async fn handle_connection(mut stream: TcpStream, router: Arc<ApiRouter>) {
    let mut buf: Vec<u8> = Vec::with_capacity(READ_CHUNK_SIZE * 2);
    let mut read_scratch: Vec<u8> = Vec::with_capacity(READ_CHUNK_SIZE);
    let mut write_buf: Vec<u8> = Vec::with_capacity(4096);

    loop {
        let mut reading_first_byte = buf.is_empty();
        let (
            method,
            target,
            _version,
            header_len,
            body_mode,
            keep_alive,
            expect_continue,
            req_encoding,
            resp_encoding,
            authorization,
            x_api_key,
            x_cluster_secret,
        ) = loop {
            if !buf.is_empty() {
                let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
                let mut req = httparse::Request::new(&mut headers);
                match req.parse(&buf) {
                    Ok(httparse::Status::Complete(hdr_len)) => {
                        let method_str = req.method.unwrap_or("GET");
                        let Ok(method) = Method::from_bytes(method_str.as_bytes()) else {
                            let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                            let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                            return;
                        };
                        let target = req.path.unwrap_or("/").to_string();
                        let version = req.version.unwrap_or(1);

                        let mut content_length: Option<usize> = None;
                        let mut bad_content_length = false;
                        let mut is_chunked = false;
                        let mut bad_transfer_encoding = false;
                        let mut conn_close = false;
                        let mut conn_keep_alive = false;
                        let mut expect_100 = false;
                        let mut req_encoding = RequestEncoding::Identity;
                        let mut saw_content_encoding = false;
                        let mut accept_encoding_raw: Option<String> = None;
                        let mut authorization: Option<String> = None;
                        let mut x_api_key: Option<String> = None;
                        let mut x_cluster_secret: Option<String> = None;

                        let auth_enabled = router.auth().is_enabled();
                        let cluster_enabled = router.cluster().is_some();
                        for h in req.headers.iter() {
                            match h.name.len() {
                                6 if h.name.eq_ignore_ascii_case("expect") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        if s.trim().eq_ignore_ascii_case("100-continue") {
                                            expect_100 = true;
                                        }
                                    }
                                }
                                9 if auth_enabled && h.name.eq_ignore_ascii_case("x-api-key") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        x_api_key = Some(s.to_string());
                                    }
                                }
                                20 if cluster_enabled
                                    && h.name.eq_ignore_ascii_case("x-sam-cluster-secret") =>
                                {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        x_cluster_secret = Some(s.to_string());
                                    }
                                }
                                10 if h.name.eq_ignore_ascii_case("connection") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        let low = s.to_ascii_lowercase();
                                        if low.contains("close") {
                                            conn_close = true;
                                        }
                                        if low.contains("keep-alive") {
                                            conn_keep_alive = true;
                                        }
                                    }
                                }
                                13 if auth_enabled
                                    && h.name.eq_ignore_ascii_case("authorization") =>
                                {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        authorization = Some(s.to_string());
                                    }
                                }
                                14 if h.name.eq_ignore_ascii_case("content-length") => {
                                    let parsed = std::str::from_utf8(h.value)
                                        .ok()
                                        .and_then(|s| s.trim().parse::<usize>().ok());
                                    match (content_length, parsed) {
                                        (_, None) => bad_content_length = true,
                                        (Some(prev), Some(val)) if prev != val => {
                                            bad_content_length = true;
                                        }
                                        (None, Some(val)) => content_length = Some(val),
                                        (Some(_), Some(_)) => {}
                                    }
                                }
                                15 if h.name.eq_ignore_ascii_case("accept-encoding") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        match &mut accept_encoding_raw {
                                            Some(existing) => {
                                                existing.push(',');
                                                existing.push_str(s);
                                            }
                                            None => accept_encoding_raw = Some(s.to_string()),
                                        }
                                    }
                                }
                                16 if h.name.eq_ignore_ascii_case("content-encoding") => {
                                    if saw_content_encoding {
                                        req_encoding = RequestEncoding::Unsupported;
                                    } else {
                                        saw_content_encoding = true;
                                        req_encoding = match std::str::from_utf8(h.value) {
                                            Ok(s) => parse_content_encoding(s),
                                            Err(_) => RequestEncoding::Unsupported,
                                        };
                                    }
                                }
                                17 if h.name.eq_ignore_ascii_case("transfer-encoding") => {
                                    if is_chunked {
                                        bad_transfer_encoding = true;
                                    } else if let Ok(s) = std::str::from_utf8(h.value) {
                                        let codings: Vec<&str> = s
                                            .split(',')
                                            .map(|c| c.trim())
                                            .filter(|c| !c.is_empty())
                                            .collect();
                                        if codings
                                            .last()
                                            .is_some_and(|c| c.eq_ignore_ascii_case("chunked"))
                                            && codings.len() == 1
                                        {
                                            is_chunked = true;
                                        } else {
                                            bad_transfer_encoding = true;
                                        }
                                    } else {
                                        bad_transfer_encoding = true;
                                    }
                                }
                                _ => {}
                            }
                        }

                        // RFC 9112 §6.3: reject invalid/conflicting Content-Length or simultaneous
                        // Transfer-Encoding + Content-Length (prevents HTTP request smuggling).
                        if bad_content_length
                            || bad_transfer_encoding
                            || (is_chunked && content_length.is_some())
                        {
                            let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                            let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                            return;
                        }

                        let body_mode = if is_chunked {
                            BodyMode::Chunked
                        } else if let Some(cl) = content_length {
                            if cl > MAX_BODY_BYTES {
                                let resp = ApiResponse::empty(StatusCode::PAYLOAD_TOO_LARGE);
                                let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                                return;
                            }
                            BodyMode::ContentLength(cl)
                        } else {
                            BodyMode::Empty
                        };

                        let resp_encoding = accept_encoding_raw
                            .as_deref()
                            .map(negotiate_accept_encoding)
                            .unwrap_or(ResponseEncoding::Identity);

                        let keep_alive = if version == 1 {
                            !conn_close
                        } else {
                            conn_keep_alive
                        };

                        break (
                            method,
                            target,
                            version,
                            hdr_len,
                            body_mode,
                            keep_alive,
                            expect_100,
                            req_encoding,
                            resp_encoding,
                            authorization,
                            x_api_key,
                            x_cluster_secret,
                        );
                    }
                    Ok(httparse::Status::Partial) => {
                        if buf.len() > MAX_HEADER_BYTES {
                            let resp =
                                ApiResponse::empty(StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE);
                            let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                            return;
                        }
                    }
                    Err(err) => {
                        debug!(%err, "malformed HTTP request");
                        let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                        let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                        return;
                    }
                }
            }

            read_scratch.clear();
            let timeout_dur = if reading_first_byte {
                IDLE_READ_TIMEOUT
            } else {
                IO_TIMEOUT
            };
            let read_out = monoio::time::timeout(timeout_dur, stream.read(read_scratch)).await;
            let (res, returned) = match read_out {
                Ok(pair) => pair,
                Err(_) => return,
            };
            read_scratch = returned;
            match res {
                Ok(0) => return,
                Ok(n) => {
                    reading_first_byte = false;
                    buf.extend_from_slice(&read_scratch[..n]);
                }
                Err(_) => return,
            }
        };

        // Pre-validate auth and Content-Encoding BEFORE sending `100 Continue`.
        if expect_continue {
            if router.auth().is_enabled()
                && !router.auth().authorize(
                    authorization.as_deref(),
                    x_api_key.as_deref(),
                    ApiRouter::is_metrics_target(&target),
                )
            {
                let resp = ApiResponse::unauthorized(false);
                let _ = write_all_timeout(&mut stream, resp.encode_http1(false, method == Method::HEAD)).await;
                return;
            }
            if req_encoding == RequestEncoding::Unsupported {
                let resp = ApiResponse::json(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    &serde_json::json!({
                        "error": {
                            "type": "unsupported_media_type_exception",
                            "reason": "unsupported Content-Encoding; supported values are gzip, zstd, identity"
                        },
                        "status": 415
                    }),
                    false,
                );
                let _ = write_all_timeout(&mut stream, resp.encode_http1(false, method == Method::HEAD)).await;
                return;
            }

            let (res, _) =
                write_all_timeout(&mut stream, b"HTTP/1.1 100 Continue\r\n\r\n".to_vec()).await;
            if res.is_err() {
                return;
            }
        }

        let (body_owned, total_consumed): (Option<Vec<u8>>, usize) = match body_mode {
            BodyMode::Empty => (None, header_len),
            BodyMode::ContentLength(cl) => {
                let needed = header_len + cl;
                while buf.len() < needed {
                    read_scratch.clear();
                    let want = (needed - buf.len()).min(65536).max(READ_CHUNK_SIZE);
                    if read_scratch.capacity() < want {
                        read_scratch.reserve(want - read_scratch.capacity());
                    }
                    let read_out =
                        monoio::time::timeout(IO_TIMEOUT, stream.read(read_scratch)).await;
                    let (res, returned) = match read_out {
                        Ok(pair) => pair,
                        Err(_) => return,
                    };
                    read_scratch = returned;
                    match res {
                        Ok(0) => return,
                        Ok(n) => buf.extend_from_slice(&read_scratch[..n]),
                        Err(_) => return,
                    }
                }
                (None, needed)
            }
            BodyMode::Chunked => {
                // Drop already-parsed headers before incremental chunked decoding so `buf` stays lean.
                if header_len >= buf.len() {
                    buf.clear();
                } else {
                    buf.drain(..header_len);
                }
                match read_chunked_body(&mut stream, &mut buf, &mut read_scratch).await {
                    Ok(decoded) => (Some(decoded), 0),
                    Err(ChunkedError::PayloadTooLarge) => {
                        let resp = ApiResponse::empty(StatusCode::PAYLOAD_TOO_LARGE);
                        let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                        return;
                    }
                    Err(ChunkedError::BadRequest) => {
                        let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                        let _ = write_all_timeout(&mut stream, resp.encode_http1(false, false)).await;
                        return;
                    }
                    Err(ChunkedError::IoOrTimeout) => return,
                }
            }
        };

        let raw_body_len = match &body_owned {
            Some(decoded) => decoded.len(),
            None => total_consumed - header_len,
        };

        let is_head = method == Method::HEAD;

        if req_encoding == RequestEncoding::Unsupported {
            let resp = if router.auth().is_enabled()
                && !router.auth().authorize(
                    authorization.as_deref(),
                    x_api_key.as_deref(),
                    ApiRouter::is_metrics_target(&target),
                )
            {
                ApiResponse::unauthorized(false)
            } else {
                ApiResponse::json(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    &serde_json::json!({
                        "error": {
                            "type": "unsupported_media_type_exception",
                            "reason": "unsupported Content-Encoding; supported values are gzip, zstd, identity"
                        },
                        "status": 415
                    }),
                    false,
                )
            };
            resp.encode_http1_into(keep_alive, is_head, &mut write_buf);
            let (write_res, returned_w) = write_all_timeout(&mut stream, write_buf).await;
            write_buf = returned_w;
            if write_res.is_err() || !keep_alive {
                return;
            }
            consume_and_trim(&mut buf, &mut read_scratch, &mut write_buf, total_consumed);
            continue;
        }

        let offload =
            router.should_offload(&method, &target) || raw_body_len >= OFFLOAD_BODY_THRESHOLD;

        let response: ApiResponse = if offload {
            let raw_body_vec: Vec<u8> = match body_owned {
                Some(v) => v,
                None => buf[header_len..total_consumed].to_vec(),
            };
            let router_c = Arc::clone(&router);
            let method_c = method.clone();
            let target_c = target.clone();
            let auth_c = authorization.clone();
            let key_c = x_api_key.clone();
            let secret_c = x_cluster_secret.clone();
            BlockingPool::global()
                .spawn(move || {
                    let body_res: Result<Vec<u8>, StatusCode> =
                        if req_encoding == RequestEncoding::Identity || raw_body_vec.is_empty() {
                            Ok(raw_body_vec)
                        } else {
                            decompress_body(req_encoding, &raw_body_vec, MAX_BODY_BYTES)
                        };
                    match body_res {
                        Ok(plain) => {
                            let req_headers = RequestHeaders {
                                authorization: auth_c.as_deref(),
                                x_api_key: key_c.as_deref(),
                                x_cluster_secret: secret_c.as_deref(),
                            };
                            let mut resp = router_c.dispatch_with_headers(
                                method_c,
                                &target_c,
                                &plain,
                                req_headers,
                            );
                            if !is_head && resp_encoding != ResponseEncoding::Identity {
                                if let Some((enc_name, compressed)) =
                                    compress_body(resp_encoding, &resp.body)
                                {
                                    resp.body = compressed;
                                    resp.content_encoding = Some(enc_name);
                                }
                            }
                            resp
                        }
                        Err(status) => decompression_error_response(status),
                    }
                })
                .await
                .unwrap_or_else(|| {
                    ApiResponse::from_error(
                        &crate::error::EngineError::Internal(
                            "worker panicked while processing request".to_string(),
                        ),
                        false,
                    )
                })
        } else {
            let raw_body_slice: &[u8] = match &body_owned {
                Some(decoded) => decoded.as_slice(),
                None => &buf[header_len..total_consumed],
            };

            let decompressed_body: Option<Vec<u8>> =
                if req_encoding == RequestEncoding::Identity || raw_body_slice.is_empty() {
                    None
                } else {
                    match decompress_body(req_encoding, raw_body_slice, MAX_BODY_BYTES) {
                        Ok(plain) => Some(plain),
                        Err(status) => {
                            let resp = decompression_error_response(status);
                            resp.encode_http1_into(keep_alive, is_head, &mut write_buf);
                            let (write_res, returned_w) =
                                write_all_timeout(&mut stream, write_buf).await;
                            write_buf = returned_w;
                            if write_res.is_err() || !keep_alive {
                                return;
                            }
                            consume_and_trim(
                                &mut buf,
                                &mut read_scratch,
                                &mut write_buf,
                                total_consumed,
                            );
                            continue;
                        }
                    }
                };

            let body_slice: &[u8] = match &decompressed_body {
                Some(plain) => plain.as_slice(),
                None => raw_body_slice,
            };

            let req_headers = RequestHeaders {
                authorization: authorization.as_deref(),
                x_api_key: x_api_key.as_deref(),
                x_cluster_secret: x_cluster_secret.as_deref(),
            };
            let mut resp =
                router.dispatch_with_headers(method, &target, body_slice, req_headers);
            if !is_head && resp_encoding != ResponseEncoding::Identity {
                if let Some((enc_name, compressed)) = compress_body(resp_encoding, &resp.body) {
                    resp.body = compressed;
                    resp.content_encoding = Some(enc_name);
                }
            }
            resp
        };

        response.encode_http1_into(keep_alive, is_head, &mut write_buf);
        let (write_res, returned_w) = write_all_timeout(&mut stream, write_buf).await;
        write_buf = returned_w;
        if write_res.is_err() {
            return;
        }

        consume_and_trim(&mut buf, &mut read_scratch, &mut write_buf, total_consumed);

        if !keep_alive {
            return;
        }
    }
}

#[inline]
fn consume_and_trim(
    buf: &mut Vec<u8>,
    read_scratch: &mut Vec<u8>,
    write_buf: &mut Vec<u8>,
    total_consumed: usize,
) {
    if total_consumed >= buf.len() {
        buf.clear();
        if buf.capacity() > MAX_RETAINED_BUF_CAP {
            *buf = Vec::with_capacity(READ_CHUNK_SIZE * 2);
        }
    } else if total_consumed > 0 {
        buf.drain(..total_consumed);
    }
    if read_scratch.capacity() > MAX_RETAINED_BUF_CAP {
        *read_scratch = Vec::with_capacity(READ_CHUNK_SIZE);
    }
    if write_buf.capacity() > MAX_RETAINED_BUF_CAP {
        *write_buf = Vec::with_capacity(4096);
    }
}

fn decompression_error_response(status: StatusCode) -> ApiResponse {
    let reason = match status {
        StatusCode::UNSUPPORTED_MEDIA_TYPE => {
            "unsupported Content-Encoding; supported values are gzip, zstd, identity"
        }
        StatusCode::PAYLOAD_TOO_LARGE => "decompressed request body exceeds maximum allowed size",
        _ => "failed to decompress request body",
    };
    ApiResponse::json(
        status,
        &serde_json::json!({
            "error": {
                "type": "illegal_argument_exception",
                "reason": reason
            },
            "status": status.as_u16()
        }),
        false,
    )
}

/// Incrementally decodes an HTTP/1.1 chunked body from `buf`/`stream`, draining consumed bytes
/// from `buf` and reusing `read_scratch` so total raw wire bytes, chunk lines, and trailers remain
/// strictly bounded with minimal allocation churn.
async fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    read_scratch: &mut Vec<u8>,
) -> Result<Vec<u8>, ChunkedError> {
    let mut decoded = Vec::new();
    let mut total_raw_read: usize = buf.len();
    if total_raw_read > MAX_RAW_CHUNKED_BYTES {
        return Err(ChunkedError::PayloadTooLarge);
    }

    loop {
        let line_end = loop {
            if let Some(rel) = find_crlf(buf) {
                if rel > MAX_CHUNK_LINE_BYTES {
                    return Err(ChunkedError::BadRequest);
                }
                break rel;
            }
            if buf.len() > MAX_CHUNK_LINE_BYTES {
                return Err(ChunkedError::BadRequest);
            }
            read_scratch.clear();
            let scratch = std::mem::take(read_scratch);
            let read_out = monoio::time::timeout(IO_TIMEOUT, stream.read(scratch)).await;
            let (res, returned) = match read_out {
                Ok(pair) => pair,
                Err(_) => return Err(ChunkedError::IoOrTimeout),
            };
            *read_scratch = returned;
            match res {
                Ok(0) | Err(_) => return Err(ChunkedError::IoOrTimeout),
                Ok(n) => {
                    total_raw_read = total_raw_read.saturating_add(n);
                    if total_raw_read > MAX_RAW_CHUNKED_BYTES {
                        return Err(ChunkedError::PayloadTooLarge);
                    }
                    buf.extend_from_slice(&read_scratch[..n]);
                }
            }
        };

        let size_line = std::str::from_utf8(&buf[..line_end]).map_err(|_| ChunkedError::BadRequest)?;
        let hex_part = size_line
            .split(';')
            .next()
            .ok_or(ChunkedError::BadRequest)?
            .trim();
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ChunkedError::BadRequest);
        }
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| ChunkedError::BadRequest)?;
        buf.drain(..line_end + 2);

        if chunk_size == 0 {
            let mut trailer_bytes: usize = 0;
            loop {
                let trailer_end = loop {
                    if let Some(rel) = find_crlf(buf) {
                        if trailer_bytes.saturating_add(rel + 2) > MAX_TRAILER_BYTES {
                            return Err(ChunkedError::BadRequest);
                        }
                        break rel;
                    }
                    if trailer_bytes.saturating_add(buf.len()) > MAX_TRAILER_BYTES {
                        return Err(ChunkedError::BadRequest);
                    }
                    read_scratch.clear();
                    let scratch = std::mem::take(read_scratch);
                    let read_out = monoio::time::timeout(IO_TIMEOUT, stream.read(scratch)).await;
                    let (res, returned) = match read_out {
                        Ok(pair) => pair,
                        Err(_) => return Err(ChunkedError::IoOrTimeout),
                    };
                    *read_scratch = returned;
                    match res {
                        Ok(0) | Err(_) => return Err(ChunkedError::IoOrTimeout),
                        Ok(n) => {
                            total_raw_read = total_raw_read.saturating_add(n);
                            if total_raw_read > MAX_RAW_CHUNKED_BYTES {
                                return Err(ChunkedError::PayloadTooLarge);
                            }
                            buf.extend_from_slice(&read_scratch[..n]);
                        }
                    }
                };
                if trailer_end == 0 {
                    buf.drain(..2);
                    return Ok(decoded);
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer_end + 2);
                buf.drain(..trailer_end + 2);
            }
        }

        if decoded.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(ChunkedError::PayloadTooLarge);
        }

        let needed = chunk_size
            .checked_add(2)
            .ok_or(ChunkedError::PayloadTooLarge)?;
        while buf.len() < needed {
            let to_read = (needed - buf.len()).min(65536).max(READ_CHUNK_SIZE);
            read_scratch.clear();
            if read_scratch.capacity() < to_read {
                read_scratch.reserve(to_read - read_scratch.capacity());
            }
            let scratch = std::mem::take(read_scratch);
            let read_out = monoio::time::timeout(IO_TIMEOUT, stream.read(scratch)).await;
            let (res, returned) = match read_out {
                Ok(pair) => pair,
                Err(_) => return Err(ChunkedError::IoOrTimeout),
            };
            *read_scratch = returned;
            match res {
                Ok(0) | Err(_) => return Err(ChunkedError::IoOrTimeout),
                Ok(n) => {
                    total_raw_read = total_raw_read.saturating_add(n);
                    if total_raw_read > MAX_RAW_CHUNKED_BYTES {
                        return Err(ChunkedError::PayloadTooLarge);
                    }
                    buf.extend_from_slice(&read_scratch[..n]);
                }
            }
        }

        if &buf[chunk_size..chunk_size + 2] != b"\r\n" {
            return Err(ChunkedError::BadRequest);
        }
        decoded.extend_from_slice(&buf[..chunk_size]);
        buf.drain(..chunk_size + 2);
    }
}

#[inline]
fn find_crlf(slice: &[u8]) -> Option<usize> {
    let mut i = 0;
    while let Some(rel) = memchr::memchr(b'\r', &slice[i..]) {
        let idx = i + rel;
        if idx + 1 < slice.len() && slice[idx + 1] == b'\n' {
            return Some(idx);
        }
        i = idx + 1;
    }
    None
}
