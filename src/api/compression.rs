use std::io::{Read, Write};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use http::StatusCode;

/// Minimum response payload size (bytes) before applying HTTP response compression.
pub const MIN_COMPRESS_BYTES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestEncoding {
    Identity,
    Gzip,
    Zstd,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseEncoding {
    Identity,
    Gzip,
    Zstd,
}

impl ResponseEncoding {
    #[inline]
    pub fn header_value(self) -> Option<&'static str> {
        match self {
            ResponseEncoding::Identity => None,
            ResponseEncoding::Gzip => Some("gzip"),
            ResponseEncoding::Zstd => Some("zstd"),
        }
    }
}

#[inline]
pub fn parse_content_encoding(header: &str) -> RequestEncoding {
    let val = header.trim();
    if val.is_empty() || val.eq_ignore_ascii_case("identity") {
        RequestEncoding::Identity
    } else if val.eq_ignore_ascii_case("gzip") || val.eq_ignore_ascii_case("x-gzip") {
        RequestEncoding::Gzip
    } else if val.eq_ignore_ascii_case("zstd") {
        RequestEncoding::Zstd
    } else {
        RequestEncoding::Unsupported
    }
}

/// Negotiates response encoding from an `Accept-Encoding` header.
/// Prefers `zstd` over `gzip` when both are accepted with non-zero quality.
#[inline]
pub fn negotiate_accept_encoding(header: &str) -> ResponseEncoding {
    let mut accepts_zstd = false;
    let mut accepts_gzip = false;

    for part in header.split(',') {
        let mut segments = part.split(';');
        let Some(enc) = segments.next().map(|s| s.trim()) else {
            continue;
        };
        let mut rejected = false;
        for param in segments {
            let p = param.trim();
            if let Some(q) = p.strip_prefix("q=").or_else(|| p.strip_prefix("Q=")) {
                if let Ok(qval) = q.trim().parse::<f32>() {
                    if qval <= 0.0 {
                        rejected = true;
                    }
                }
            }
        }
        if rejected {
            continue;
        }
        if enc.eq_ignore_ascii_case("zstd") {
            accepts_zstd = true;
        } else if enc.eq_ignore_ascii_case("gzip") || enc.eq_ignore_ascii_case("x-gzip") {
            accepts_gzip = true;
        }
    }

    if accepts_zstd {
        ResponseEncoding::Zstd
    } else if accepts_gzip {
        ResponseEncoding::Gzip
    } else {
        ResponseEncoding::Identity
    }
}

/// Decompresses an HTTP request body (`gzip` or `zstd`) with a strict output size cap
/// to guard against decompression bombs.
pub fn decompress_body(
    encoding: RequestEncoding,
    raw: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, StatusCode> {
    let limit = (max_bytes as u64).saturating_add(1);
    match encoding {
        RequestEncoding::Identity => Ok(raw.to_vec()),
        RequestEncoding::Unsupported => Err(StatusCode::UNSUPPORTED_MEDIA_TYPE),
        RequestEncoding::Gzip => {
            let mut decoder = GzDecoder::new(raw).take(limit);
            let mut out = Vec::with_capacity(raw.len().saturating_mul(3).min(max_bytes));
            decoder
                .read_to_end(&mut out)
                .map_err(|_| StatusCode::BAD_REQUEST)?;
            if out.len() > max_bytes {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            Ok(out)
        }
        RequestEncoding::Zstd => {
            let decoder = zstd::stream::read::Decoder::new(raw)
                .map_err(|_| StatusCode::BAD_REQUEST)?;
            let mut bounded = decoder.take(limit);
            let mut out = Vec::with_capacity(raw.len().saturating_mul(3).min(max_bytes));
            bounded
                .read_to_end(&mut out)
                .map_err(|_| StatusCode::BAD_REQUEST)?;
            if out.len() > max_bytes {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            Ok(out)
        }
    }
}

/// Compresses an HTTP response body when beneficial (`>= MIN_COMPRESS_BYTES` and smaller than input).
pub fn compress_body(encoding: ResponseEncoding, raw: &[u8]) -> Option<(&'static str, Vec<u8>)> {
    if raw.len() < MIN_COMPRESS_BYTES {
        return None;
    }
    match encoding {
        ResponseEncoding::Identity => None,
        ResponseEncoding::Zstd => {
            let compressed = zstd::bulk::compress(raw, 1).ok()?;
            if compressed.len() < raw.len() {
                Some(("zstd", compressed))
            } else {
                None
            }
        }
        ResponseEncoding::Gzip => {
            let mut encoder =
                GzEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
            encoder.write_all(raw).ok()?;
            let compressed = encoder.finish().ok()?;
            if compressed.len() < raw.len() {
                Some(("gzip", compressed))
            } else {
                None
            }
        }
    }
}
