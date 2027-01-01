//! Zero-dependency lock-free pooled HTTP/1.1 Keep-Alive RPC transport for inter-pod communication.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use fxhash::FxHashMap;

const MAX_IDLE_PER_PEER: usize = 64;
const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
const IO_TIMEOUT: Duration = Duration::from_secs(15);
const PING_IO_TIMEOUT: Duration = Duration::from_millis(1000);

#[derive(Debug, Clone)]
pub struct PeerResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

struct PeerSlot {
    tx: flume::Sender<TcpStream>,
    rx: flume::Receiver<TcpStream>,
    cached_addr: RwLock<Option<SocketAddr>>,
}

impl PeerSlot {
    fn new() -> Self {
        let (tx, rx) = flume::bounded(MAX_IDLE_PER_PEER);
        Self {
            tx,
            rx,
            cached_addr: RwLock::new(None),
        }
    }

    #[inline]
    fn checkout(&self) -> Option<TcpStream> {
        self.rx.try_recv().ok()
    }

    #[inline]
    fn checkin(&self, stream: TcpStream) {
        let _ = self.tx.try_send(stream);
    }

    fn resolve(&self, peer_addr: &str) -> Result<SocketAddr, String> {
        if let Ok(g) = self.cached_addr.read() {
            if let Some(sa) = *g {
                return Ok(sa);
            }
        }
        // Fast path: literal `ip:port` without calling OS getaddrinfo
        let sa = if let Ok(parsed) = peer_addr.parse::<SocketAddr>() {
            parsed
        } else {
            peer_addr
                .to_socket_addrs()
                .map_err(|e| format!("resolve peer [{peer_addr}] failed: {e}"))?
                .next()
                .ok_or_else(|| format!("peer [{peer_addr}] resolved to no addresses"))?
        };
        if let Ok(mut g) = self.cached_addr.write() {
            *g = Some(sa);
        }
        Ok(sa)
    }

    fn invalidate_addr(&self) {
        if let Ok(mut g) = self.cached_addr.write() {
            *g = None;
        }
    }
}

/// Lock-free per-peer HTTP/1.1 keep-alive client used for shard forwarding, replication,
/// scatter-gather search, heartbeat gossip, and shard rebalance streaming.
pub struct PeerTransport {
    peers: RwLock<FxHashMap<String, Arc<PeerSlot>>>,
    cluster_secret: Option<String>,
}

impl PeerTransport {
    pub fn new(cluster_secret: Option<String>) -> Self {
        Self {
            peers: RwLock::new(FxHashMap::default()),
            cluster_secret,
        }
    }

    #[inline]
    fn slot(&self, peer_addr: &str) -> Arc<PeerSlot> {
        if let Ok(g) = self.peers.read() {
            if let Some(slot) = g.get(peer_addr) {
                return Arc::clone(slot);
            }
        }
        let mut g = self.peers.write().expect("peer pool lock poisoned");
        Arc::clone(
            g.entry(peer_addr.to_string())
                .or_insert_with(|| Arc::new(PeerSlot::new())),
        )
    }

    pub fn get(&self, peer_addr: &str, path: &str) -> Result<PeerResponse, String> {
        self.request(peer_addr, "GET", path, "application/json", &[], IO_TIMEOUT)
    }

    pub fn ping(&self, peer_addr: &str, path: &str) -> Result<PeerResponse, String> {
        self.request(
            peer_addr,
            "GET",
            path,
            "application/json",
            &[],
            PING_IO_TIMEOUT,
        )
    }

    pub fn send(
        &self,
        peer_addr: &str,
        method: &str,
        path: &str,
        content_type: &str,
        body: &[u8],
    ) -> Result<PeerResponse, String> {
        self.request(peer_addr, method, path, content_type, body, IO_TIMEOUT)
    }

    fn connect(slot: &PeerSlot, peer_addr: &str, timeout: Duration) -> Result<TcpStream, String> {
        let sa = slot.resolve(peer_addr)?;
        match TcpStream::connect_timeout(&sa, timeout.min(CONNECT_TIMEOUT)) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                Ok(stream)
            }
            Err(e) => {
                slot.invalidate_addr();
                Err(format!("connect peer [{peer_addr}] failed: {e}"))
            }
        }
    }

    fn request(
        &self,
        peer_addr: &str,
        method: &str,
        path: &str,
        content_type: &str,
        body: &[u8],
        io_timeout: Duration,
    ) -> Result<PeerResponse, String> {
        let slot = self.slot(peer_addr);
        let wire = self.build_request(peer_addr, method, path, content_type, body);

        // Lock-free checkout of a pooled keep-alive socket; retry once on stale EOF/reset.
        if let Some(mut stream) = slot.checkout() {
            if stream.write_all(&wire).is_ok() {
                if let Ok((resp, keep_alive)) = read_http1_response(&mut stream, method == "HEAD") {
                    if keep_alive {
                        slot.checkin(stream);
                    }
                    return Ok(resp);
                }
            }
        }

        let mut stream = Self::connect(&slot, peer_addr, io_timeout)?;
        stream
            .write_all(&wire)
            .map_err(|e| format!("write to peer [{peer_addr}] failed: {e}"))?;
        let (resp, keep_alive) = read_http1_response(&mut stream, method == "HEAD")
            .map_err(|e| format!("read from peer [{peer_addr}] failed: {e}"))?;
        if keep_alive {
            slot.checkin(stream);
        }
        Ok(resp)
    }

    fn build_request(
        &self,
        peer_addr: &str,
        method: &str,
        path: &str,
        content_type: &str,
        body: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(200 + path.len() + body.len());
        buf.extend_from_slice(method.as_bytes());
        buf.push(b' ');
        buf.extend_from_slice(path.as_bytes());
        buf.extend_from_slice(b" HTTP/1.1\r\nHost: ");
        buf.extend_from_slice(peer_addr.as_bytes());
        buf.extend_from_slice(b"\r\nConnection: keep-alive\r\nAccept-Encoding: identity\r\n");
        if let Some(ref secret) = self.cluster_secret {
            buf.extend_from_slice(b"X-Sam-Cluster-Secret: ");
            buf.extend_from_slice(secret.as_bytes());
            buf.extend_from_slice(b"\r\n");
        }
        if !body.is_empty() || matches!(method, "POST" | "PUT") {
            buf.extend_from_slice(b"Content-Type: ");
            buf.extend_from_slice(content_type.as_bytes());
            buf.extend_from_slice(b"\r\nContent-Length: ");
            let mut ib = itoa::Buffer::new();
            buf.extend_from_slice(ib.format(body.len()).as_bytes());
            buf.extend_from_slice(b"\r\n");
        }
        buf.extend_from_slice(b"\r\n");
        buf.extend_from_slice(body);
        buf
    }
}

fn read_http1_response(stream: &mut TcpStream, is_head: bool) -> Result<(PeerResponse, bool), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];

    let header_end = loop {
        if let Some(pos) = find_crlf_crlf(&buf) {
            break pos;
        }
        if buf.len() > 128 * 1024 {
            return Err("response headers exceeded 128 KiB".to_string());
        }
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("unexpected EOF while reading response headers".to_string());
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut parsed = httparse::Response::new(&mut headers);
    let status_res = parsed
        .parse(&buf[..header_end])
        .map_err(|e| format!("http parse error: {e}"))?;
    if !status_res.is_complete() {
        return Err("incomplete HTTP response headers".to_string());
    }
    let status = parsed.code.unwrap_or(500);
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut keep_alive = parsed.version == Some(1);

    for h in parsed.headers.iter() {
        match h.name.len() {
            10 if h.name.eq_ignore_ascii_case("connection") => {
                if let Ok(s) = std::str::from_utf8(h.value) {
                    if s.eq_ignore_ascii_case("close") {
                        keep_alive = false;
                    } else if s.eq_ignore_ascii_case("keep-alive") {
                        keep_alive = true;
                    }
                }
            }
            14 if h.name.eq_ignore_ascii_case("content-length") => {
                if let Ok(s) = std::str::from_utf8(h.value) {
                    content_length = s.trim().parse::<usize>().ok();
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

    if is_head || status == 204 || status == 304 {
        return Ok((
            PeerResponse {
                status,
                body: Vec::new(),
            },
            keep_alive,
        ));
    }

    let mut body = buf.split_off(header_end);

    if is_chunked {
        let decoded = read_chunked_body(stream, &mut body)?;
        return Ok((
            PeerResponse {
                status,
                body: decoded,
            },
            keep_alive,
        ));
    }

    if let Some(cl) = content_length {
        if body.len() < cl {
            let need = cl - body.len();
            let old_len = body.len();
            body.resize(cl, 0);
            stream
                .read_exact(&mut body[old_len..old_len + need])
                .map_err(|e| e.to_string())?;
        } else if body.len() > cl {
            body.truncate(cl);
        }
        return Ok((PeerResponse { status, body }, keep_alive));
    }

    stream.read_to_end(&mut body).map_err(|e| e.to_string())?;
    Ok((PeerResponse { status, body }, false))
}

#[inline]
fn find_crlf_crlf(data: &[u8]) -> Option<usize> {
    if data.len() < 4 {
        return None;
    }
    let mut i = 0;
    while let Some(pos) = memchr::memchr(b'\r', &data[i..data.len() - 3]) {
        let idx = i + pos;
        if &data[idx..idx + 4] == b"\r\n\r\n" {
            return Some(idx + 4);
        }
        i = idx + 1;
    }
    None
}

fn read_chunked_body(stream: &mut TcpStream, rem: &mut Vec<u8>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        let line_end = loop {
            if let Some(pos) = find_crlf(rem) {
                break pos;
            }
            let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("unexpected EOF in chunked body".to_string());
            }
            rem.extend_from_slice(&tmp[..n]);
        };
        let size_line = std::str::from_utf8(&rem[..line_end - 2]).map_err(|e| e.to_string())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|e| format!("invalid chunk size [{hex_part}]: {e}"))?;
        rem.drain(..line_end);

        if chunk_size == 0 {
            while rem.len() < 2 {
                let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                rem.extend_from_slice(&tmp[..n]);
            }
            break;
        }

        let need_total = chunk_size + 2;
        while rem.len() < need_total {
            let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("unexpected EOF in chunk payload".to_string());
            }
            rem.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&rem[..chunk_size]);
        rem.drain(..need_total);
    }
    Ok(out)
}

#[inline]
fn find_crlf(data: &[u8]) -> Option<usize> {
    if data.len() < 2 {
        return None;
    }
    let mut i = 0;
    while let Some(pos) = memchr::memchr(b'\r', &data[i..data.len() - 1]) {
        let idx = i + pos;
        if data[idx + 1] == b'\n' {
            return Some(idx + 2);
        }
        i = idx + 1;
    }
    None
}
