use std::collections::HashMap;
use std::sync::Arc;

use http::{Method, StatusCode};
use serde::Serialize;

use crate::cluster::ClusterCoordinator;
use crate::engine::Engine;
use crate::error::EngineError;

/// Zero-framework HTTP request context handed directly to route handlers.
pub struct ApiRequest<'a> {
    pub engine: &'a Arc<Engine>,
    pub cluster: Option<&'a ClusterCoordinator>,
    pub method: Method,
    pub path: &'a str,
    pub query: Option<&'a str>,
    pub params: Vec<(&'a str, String)>,
    pub body: &'a [u8],
    pub pretty: bool,
}

impl<'a> ApiRequest<'a> {
    #[inline]
    pub fn param(&self, key: &str) -> Option<&str> {
        self.params
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.as_str())
    }

    #[inline]
    pub fn query_map(&self) -> HashMap<String, String> {
        let Some(q) = self.query else {
            return HashMap::new();
        };
        serde_urlencoded::from_str(q).unwrap_or_default()
    }

    #[inline]
    pub fn query_param(&self, key: &str) -> Option<String> {
        let q = self.query?;
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == key {
                    return Some(percent_decode(v));
                }
            } else if pair == key {
                return Some(String::new());
            }
        }
        None
    }

    #[inline]
    pub fn json_ok<T: Serialize>(&self, value: &T) -> ApiResponse {
        ApiResponse::json(StatusCode::OK, value, self.pretty)
    }

    #[inline]
    pub fn json_status<T: Serialize>(&self, status: StatusCode, value: &T) -> ApiResponse {
        ApiResponse::json(status, value, self.pretty)
    }
}

/// Minimal HTTP headers extracted by the server and passed to the router for auth.
#[derive(Debug, Default, Clone, Copy)]
pub struct RequestHeaders<'a> {
    pub authorization: Option<&'a str>,
    pub x_api_key: Option<&'a str>,
    pub x_cluster_secret: Option<&'a str>,
}

/// Minimal HTTP/1.1 response ready to serialize directly into a socket write buffer.
#[derive(Debug)]
pub struct ApiResponse {
    pub status: StatusCode,
    pub content_type: &'static str,
    pub content_encoding: Option<&'static str>,
    pub www_authenticate: Option<&'static str>,
    pub body: Vec<u8>,
}

impl ApiResponse {
    #[inline]
    pub fn json<T: Serialize>(status: StatusCode, value: &T, pretty: bool) -> Self {
        let mut body = if pretty {
            serde_json::to_vec_pretty(value).unwrap_or_else(|_| b"{}".to_vec())
        } else {
            serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec())
        };
        if pretty {
            body.push(b'\n');
        }
        Self {
            status,
            content_type: "application/json",
            content_encoding: None,
            www_authenticate: None,
            body,
        }
    }

    #[inline]
    pub fn raw_json(status: StatusCode, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type: "application/json",
            content_encoding: None,
            www_authenticate: None,
            body,
        }
    }

    #[inline]
    pub fn text(status: StatusCode, text: String) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=UTF-8",
            content_encoding: None,
            www_authenticate: None,
            body: text.into_bytes(),
        }
    }

    #[inline]
    pub fn prometheus(text: String) -> Self {
        Self {
            status: StatusCode::OK,
            content_type: "text/plain; version=0.0.4; charset=utf-8",
            content_encoding: None,
            www_authenticate: None,
            body: text.into_bytes(),
        }
    }

    #[inline]
    pub fn empty(status: StatusCode) -> Self {
        Self {
            status,
            content_type: "application/json",
            content_encoding: None,
            www_authenticate: None,
            body: Vec::new(),
        }
    }

    #[inline]
    pub fn from_error(err: &EngineError, pretty: bool) -> Self {
        Self::json(err.status_code(), &err.to_error_response(), pretty)
    }

    #[inline]
    pub fn unauthorized(pretty: bool) -> Self {
        let mut resp = Self::from_error(
            &EngineError::Unauthorized("missing or invalid authentication credentials".to_string()),
            pretty,
        );
        resp.www_authenticate = Some("Basic realm=\"sam_engine\", ApiKey");
        resp
    }

    /// Writes a complete HTTP/1.1 response into a reusable caller-owned buffer (zero alloc on
    /// steady-state Keep-Alive connections).
    #[inline]
    pub fn encode_http1_into(&self, keep_alive: bool, is_head: bool, out: &mut Vec<u8>) {
        out.clear();
        let reason = self.status.canonical_reason().unwrap_or("OK");
        let body_len = self.body.len();
        let conn = if keep_alive { "keep-alive" } else { "close" };
        let needed = 256 + if is_head { 0 } else { body_len };
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }

        use std::io::Write;
        let _ = write!(
            out,
            "HTTP/1.1 {} {}\r\ncontent-type: {}\r\nx-elastic-product: Elasticsearch\r\n",
            self.status.as_u16(),
            reason,
            self.content_type,
        );
        if let Some(enc) = self.content_encoding {
            let _ = write!(out, "content-encoding: {}\r\nvary: accept-encoding\r\n", enc);
        }
        if let Some(www) = self.www_authenticate {
            let _ = write!(out, "www-authenticate: {}\r\n", www);
        }
        let _ = write!(
            out,
            "content-length: {}\r\nconnection: {}\r\n\r\n",
            body_len, conn
        );
        if !is_head && !self.body.is_empty() {
            out.extend_from_slice(&self.body);
        }
    }

    /// Convenience allocating variant for error paths.
    pub fn encode_http1(&self, keep_alive: bool, is_head: bool) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_http1_into(keep_alive, is_head, &mut out);
        out
    }
}

/// Fast URL percent-decoder (handles `%XX` in path params like `config%3A7.10.2`).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    if memchr::memchr(b'%', bytes).is_none() {
        return input.to_string();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_string())
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
