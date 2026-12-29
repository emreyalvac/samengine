//! Zero-copy minimal HTTP/1.1 server built directly on `monoio` (`io_uring` on Linux, `kqueue`
//! on macOS via `FusionDriver`) and SIMD-accelerated `httparse`.

use std::net::SocketAddr;
use std::sync::Arc;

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
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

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
                        if let Err(err) =
                            run_channel_worker(rx, router_clone, enable_refresh)
                        {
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
                engine.refresh_dirty_indices();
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

/// Handles a single TCP connection with HTTP/1.1 Keep-Alive, SIMD `httparse` header parsing,
/// reusable read/write buffers (zero per-request HTTP framing allocations), `Content-Length`,
/// `Transfer-Encoding: chunked`, and `Expect: 100-continue`.
pub async fn handle_connection(mut stream: TcpStream, router: Arc<ApiRouter>) {
    let mut buf: Vec<u8> = Vec::with_capacity(READ_CHUNK_SIZE * 2);
    let mut read_scratch: Vec<u8> = Vec::with_capacity(READ_CHUNK_SIZE);
    let mut write_buf: Vec<u8> = Vec::with_capacity(4096);

    loop {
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
        ) = loop {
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
                        let mut req_encoding = RequestEncoding::Identity;
                        let mut resp_encoding = ResponseEncoding::Identity;
                        let mut authorization: Option<String> = None;
                        let mut x_api_key: Option<String> = None;

                        let auth_enabled = router.auth().is_enabled();
                        for h in req.headers.iter() {
                            match h.name.len() {
                                6 if h.name.eq_ignore_ascii_case("expect") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        if s.eq_ignore_ascii_case("100-continue") {
                                            expect_100 = true;
                                        }
                                    }
                                }
                                9 if auth_enabled && h.name.eq_ignore_ascii_case("x-api-key") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        x_api_key = Some(s.to_string());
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
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        content_length = s.trim().parse::<usize>().ok();
                                    }
                                }
                                15 if h.name.eq_ignore_ascii_case("accept-encoding") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        resp_encoding = negotiate_accept_encoding(s);
                                    }
                                }
                                16 if h.name.eq_ignore_ascii_case("content-encoding") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        req_encoding = parse_content_encoding(s);
                                    }
                                }
                                17 if h.name.eq_ignore_ascii_case("transfer-encoding") => {
                                    if let Ok(s) = std::str::from_utf8(h.value) {
                                        if s.to_ascii_lowercase().contains("chunked") {
                                            is_chunked = true;
                                        }
                                    }
                                }
                                _ => {}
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
                            req_encoding,
                            resp_encoding,
                            authorization,
                            x_api_key,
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

            read_scratch.clear();
            let (res, returned) = stream.read(read_scratch).await;
            read_scratch = returned;
            match res {
                Ok(0) => return,
                Ok(n) => buf.extend_from_slice(&read_scratch[..n]),
                Err(_) => return,
            }
        };

        if expect_continue {
            let (res, _) = stream
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n".to_vec())
                .await;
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
                    let (res, returned) = stream.read(read_scratch).await;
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

        let raw_body_slice: &[u8] = match &body_owned {
            Some(decoded) => decoded.as_slice(),
            None => &buf[header_len..total_consumed],
        };

        let decompressed_body: Option<Vec<u8>> = if req_encoding == RequestEncoding::Identity
            || raw_body_slice.is_empty()
        {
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
                resp.encode_http1_into(keep_alive, method == Method::HEAD, &mut write_buf);
                let (write_res, returned_w) = stream.write_all(write_buf).await;
                write_buf = returned_w;
                if write_res.is_err() || !keep_alive {
                    return;
                }
                if total_consumed >= buf.len() {
                    buf.clear();
                } else {
                    buf.drain(..total_consumed);
                }
                continue;
            }
            None
        } else {
            match decompress_body(req_encoding, raw_body_slice, MAX_BODY_BYTES) {
                Ok(plain) => Some(plain),
                Err(status) => {
                    let reason = match status {
                        StatusCode::UNSUPPORTED_MEDIA_TYPE => {
                            "unsupported Content-Encoding; supported values are gzip, zstd, identity"
                        }
                        StatusCode::PAYLOAD_TOO_LARGE => {
                            "decompressed request body exceeds maximum allowed size"
                        }
                        _ => "failed to decompress request body",
                    };
                    let resp = ApiResponse::json(
                        status,
                        &serde_json::json!({
                            "error": {
                                "type": "illegal_argument_exception",
                                "reason": reason
                            },
                            "status": status.as_u16()
                        }),
                        false,
                    );
                    resp.encode_http1_into(keep_alive, method == Method::HEAD, &mut write_buf);
                    let (write_res, returned_w) = stream.write_all(write_buf).await;
                    write_buf = returned_w;
                    if write_res.is_err() || !keep_alive {
                        return;
                    }
                    if total_consumed >= buf.len() {
                        buf.clear();
                    } else {
                        buf.drain(..total_consumed);
                    }
                    continue;
                }
            }
        };

        let body_slice: &[u8] = match &decompressed_body {
            Some(plain) => plain.as_slice(),
            None => raw_body_slice,
        };

        let is_head = method == Method::HEAD;
        let req_headers = RequestHeaders {
            authorization: authorization.as_deref(),
            x_api_key: x_api_key.as_deref(),
        };
        let mut response = router.dispatch_with_headers(method, &target, body_slice, req_headers);
        if !is_head && resp_encoding != ResponseEncoding::Identity {
            if let Some((enc_name, compressed)) = compress_body(resp_encoding, &response.body) {
                response.body = compressed;
                response.content_encoding = Some(enc_name);
            }
        }
        response.encode_http1_into(keep_alive, is_head, &mut write_buf);

        let (write_res, returned_w) = stream.write_all(write_buf).await;
        write_buf = returned_w;
        if write_res.is_err() {
            return;
        }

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

async fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    offset: usize,
) -> Option<(Vec<u8>, usize)> {
    let mut decoded = Vec::new();
    let mut pos = offset;

    loop {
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
        pos = line_end + 2;

        if chunk_size == 0 {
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
