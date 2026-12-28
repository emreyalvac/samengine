//! Zero-copy minimal HTTP/1.1 server built directly on `monoio` (`io_uring` on Linux, `kqueue`
//! on macOS via `FusionDriver`) and SIMD-accelerated `httparse`.

use std::net::SocketAddr;
use std::sync::Arc;

use http::{Method, StatusCode};
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::{TcpListener, TcpStream};
use socket2::{Domain, Protocol, Socket, Type};
use tracing::{debug, info, warn};

use crate::api::http::ApiResponse;
use crate::api::ApiRouter;

const READ_CHUNK_SIZE: usize = 8192;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Binds a `SO_REUSEADDR` + `SO_REUSEPORT` TCP listener so each thread-per-core `monoio` worker
/// can accept connections independently via kernel load balancing.
pub fn bind_reuseport_listener(addr: SocketAddr) -> std::io::Result<TcpListener> {
    let domain = match addr {
        SocketAddr::V4(_) => Domain::IPV4,
        SocketAddr::V6(_) => Domain::IPV6,
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    #[cfg(unix)]
    socket.set_reuse_port(true)?;
    socket.set_nonblocking(true)?;
    socket.bind(&addr.into())?;
    socket.listen(1024)?;

    let std_listener: std::net::TcpListener = socket.into();
    TcpListener::from_std(std_listener)
}

/// Runs a `monoio` thread-per-core server pool (`workers` threads, each running its own
/// `FusionDriver` runtime with an independent `SO_REUSEPORT` accept loop).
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
        driver = if cfg!(target_os = "linux") { "monoio (io_uring/fusion)" } else { "monoio (kqueue/fusion)" },
        "sam_engine listening"
    );

    let mut handles = Vec::with_capacity(workers.saturating_sub(1));

    for worker_id in 1..workers {
        let router_clone = Arc::clone(&router);
        handles.push(
            std::thread::Builder::new()
                .name(format!("sam-worker-{worker_id}"))
                .spawn(move || {
                    if let Err(err) = run_worker_loop(addr, router_clone, false) {
                        warn!(worker_id, %err, "monoio worker exited with error");
                    }
                })?,
        );
    }

    // Worker 0 runs on the main thread and also drives the background auto-refresh timer.
    run_worker_loop(addr, router, true)?;

    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

/// Runs a single `monoio` `FusionDriver` worker accept loop.
pub fn run_worker_loop(
    addr: SocketAddr,
    router: Arc<ApiRouter>,
    enable_auto_refresh: bool,
) -> std::io::Result<()> {
    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .enable_timer()
        .build()?;

    rt.block_on(async move {
        if enable_auto_refresh {
            if let Some(interval_dur) = router.engine().config.auto_refresh_interval {
                let engine = Arc::clone(router.engine());
                monoio::spawn(async move {
                    let mut ticker = monoio::time::interval(interval_dur);
                    loop {
                        ticker.tick().await;
                        engine.refresh_dirty_indices();
                    }
                });
            }
        }

        let listener = bind_reuseport_listener(addr)?;
        loop {
            match listener.accept().await {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nodelay(true);
                    let router_c = Arc::clone(&router);
                    monoio::spawn(async move {
                        handle_connection(stream, router_c).await;
                    });
                }
                Err(err) => {
                    warn!(%err, "accept error");
                }
            }
        }
    })
}

#[derive(Debug, Clone, Copy)]
enum BodyMode {
    Empty,
    ContentLength(usize),
    Chunked,
}

/// Handles a single TCP connection with HTTP/1.1 Keep-Alive, SIMD `httparse` header parsing,
/// `Content-Length`, `Transfer-Encoding: chunked`, and `Expect: 100-continue`.
pub async fn handle_connection(mut stream: TcpStream, router: Arc<ApiRouter>) {
    let mut buf: Vec<u8> = Vec::with_capacity(READ_CHUNK_SIZE * 2);

    loop {
        // 1. Read until complete HTTP headers are present in `buf`.
        let (method, target, version, header_len, body_mode, keep_alive, expect_continue) = loop {
            if !buf.is_empty() {
                let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
                let mut req = httparse::Request::new(&mut headers);
                match req.parse(&buf) {
                    Ok(httparse::Status::Complete(hdr_len)) => {
                        let method_str = req.method.unwrap_or("GET");
                        let Ok(method) = Method::from_bytes(method_str.as_bytes()) else {
                            let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                            let _ = stream.write_all(resp.encode_http1(false, false)).await;
                            return;
                        };
                        let target = req.path.unwrap_or("/").to_string();
                        let version = req.version.unwrap_or(1);

                        let mut content_length: Option<usize> = None;
                        let mut is_chunked = false;
                        let mut conn_close = false;
                        let mut conn_keep_alive = false;
                        let mut expect_100 = false;

                        for h in req.headers.iter() {
                            if h.name.eq_ignore_ascii_case("content-length") {
                                if let Ok(s) = std::str::from_utf8(h.value) {
                                    content_length = s.trim().parse::<usize>().ok();
                                }
                            } else if h.name.eq_ignore_ascii_case("transfer-encoding") {
                                if let Ok(s) = std::str::from_utf8(h.value) {
                                    if s.to_ascii_lowercase().contains("chunked") {
                                        is_chunked = true;
                                    }
                                }
                            } else if h.name.eq_ignore_ascii_case("connection") {
                                if let Ok(s) = std::str::from_utf8(h.value) {
                                    let low = s.to_ascii_lowercase();
                                    if low.contains("close") {
                                        conn_close = true;
                                    }
                                    if low.contains("keep-alive") {
                                        conn_keep_alive = true;
                                    }
                                }
                            } else if h.name.eq_ignore_ascii_case("expect") {
                                if let Ok(s) = std::str::from_utf8(h.value) {
                                    if s.eq_ignore_ascii_case("100-continue") {
                                        expect_100 = true;
                                    }
                                }
                            }
                        }

                        let body_mode = if is_chunked {
                            BodyMode::Chunked
                        } else if let Some(cl) = content_length {
                            if cl > MAX_BODY_BYTES {
                                let resp = ApiResponse::empty(StatusCode::PAYLOAD_TOO_LARGE);
                                let _ = stream.write_all(resp.encode_http1(false, false)).await;
                                return;
                            }
                            BodyMode::ContentLength(cl)
                        } else {
                            BodyMode::Empty
                        };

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
                        );
                    }
                    Ok(httparse::Status::Partial) => {
                        if buf.len() > 128 * 1024 {
                            let resp =
                                ApiResponse::empty(StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE);
                            let _ = stream.write_all(resp.encode_http1(false, false)).await;
                            return;
                        }
                    }
                    Err(err) => {
                        debug!(%err, "malformed HTTP request");
                        let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                        let _ = stream.write_all(resp.encode_http1(false, false)).await;
                        return;
                    }
                }
            }

            let (res, chunk) = stream.read(Vec::with_capacity(READ_CHUNK_SIZE)).await;
            match res {
                Ok(0) => return, // clean EOF
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return,
            }
        };

        let _ = version;

        if expect_continue {
            let (res, _) = stream
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n".to_vec())
                .await;
            if res.is_err() {
                return;
            }
        }

        // 2. Read request body according to `body_mode`.
        let (body_owned, total_consumed): (Option<Vec<u8>>, usize) = match body_mode {
            BodyMode::Empty => (None, header_len),
            BodyMode::ContentLength(cl) => {
                let needed = header_len + cl;
                while buf.len() < needed {
                    let to_read = (needed - buf.len()).min(65536).max(READ_CHUNK_SIZE);
                    let (res, chunk) = stream.read(Vec::with_capacity(to_read)).await;
                    match res {
                        Ok(0) => return,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        Err(_) => return,
                    }
                }
                (None, needed)
            }
            BodyMode::Chunked => {
                let Some((decoded, consumed_body)) =
                    read_chunked_body(&mut stream, &mut buf, header_len).await
                else {
                    let resp = ApiResponse::empty(StatusCode::BAD_REQUEST);
                    let _ = stream.write_all(resp.encode_http1(false, false)).await;
                    return;
                };
                (Some(decoded), header_len + consumed_body)
            }
        };

        let body_slice: &[u8] = match &body_owned {
            Some(decoded) => decoded.as_slice(),
            None => &buf[header_len..total_consumed],
        };

        // 3. Dispatch synchronously through `matchit` radix tree + engine.
        let is_head = method == Method::HEAD;
        let response = router.dispatch(method, &target, body_slice);
        let wire = response.encode_http1(keep_alive, is_head);

        let (write_res, _) = stream.write_all(wire).await;
        if write_res.is_err() {
            return;
        }

        // 4. Advance connection buffer (supports Keep-Alive & HTTP/1.1 pipelining).
        if total_consumed >= buf.len() {
            buf.clear();
        } else {
            buf.drain(..total_consumed);
        }

        if !keep_alive {
            return;
        }
    }
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body starting at `buf[offset..]`.
/// Returns `Some((decoded_payload, raw_bytes_consumed))` or `None` on framing error / EOF.
async fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    offset: usize,
) -> Option<(Vec<u8>, usize)> {
    let mut decoded = Vec::new();
    let mut pos = offset;

    loop {
        // Ensure chunk-size line (`<hex>\r\n`) is available.
        let line_end = loop {
            if let Some(rel) = find_crlf(&buf[pos..]) {
                break pos + rel;
            }
            let (res, chunk) = stream.read(Vec::with_capacity(READ_CHUNK_SIZE)).await;
            match res {
                Ok(0) | Err(_) => return None,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };

        let size_line = std::str::from_utf8(&buf[pos..line_end]).ok()?;
        let hex_part = size_line.split(';').next()?.trim();
        let chunk_size = usize::from_str_radix(hex_part, 16).ok()?;
        pos = line_end + 2; // skip `\r\n`

        if chunk_size == 0 {
            // Consume trailing headers until empty `\r\n`.
            loop {
                let trailer_end = loop {
                    if let Some(rel) = find_crlf(&buf[pos..]) {
                        break pos + rel;
                    }
                    let (res, chunk) = stream.read(Vec::with_capacity(READ_CHUNK_SIZE)).await;
                    match res {
                        Ok(0) | Err(_) => return None,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                };
                if trailer_end == pos {
                    pos += 2;
                    return Some((decoded, pos - offset));
                }
                pos = trailer_end + 2;
            }
        }

        if decoded.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return None;
        }

        // Ensure `chunk_size + 2` (data + `\r\n`) bytes are buffered.
        let needed = pos + chunk_size + 2;
        while buf.len() < needed {
            let to_read = (needed - buf.len()).min(65536).max(READ_CHUNK_SIZE);
            let (res, chunk) = stream.read(Vec::with_capacity(to_read)).await;
            match res {
                Ok(0) | Err(_) => return None,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }

        decoded.extend_from_slice(&buf[pos..pos + chunk_size]);
        if &buf[pos + chunk_size..pos + chunk_size + 2] != b"\r\n" {
            return None;
        }
        pos += chunk_size + 2;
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
