use std::sync::OnceLock;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

/// Lightweight optional authentication supporting API Keys (`Authorization: ApiKey <k>`,
/// `Authorization: Bearer <k>`, `X-API-Key: <k>`) and HTTP Basic Auth (`Authorization: Basic ...`).
///
/// Configured via environment variables:
/// - `SAM_API_KEY`: comma-separated list of accepted API keys (`\,` escapes literal commas)
/// - `SAM_BASIC_AUTH`: comma-separated list of `user:password` pairs (`\,` escapes literal commas)
/// - `SAM_METRICS_PUBLIC`: set to `true` or `1` to allow unauthenticated scraping of `/_metrics`
///
/// Secrets are stored only as per-process keyed SHA-256 digests (`[u8; 32]`) and compared in
/// fixed 32-byte constant time so neither secret content nor secret length leaks via timing.
#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    api_key_digests: Vec<[u8; 32]>,
    basic_token_digests: Vec<[u8; 32]>,
    pub metrics_public: bool,
}

impl AuthConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(keys) = std::env::var("SAM_API_KEY") {
            for k in split_env_credentials(&keys) {
                if !k.is_empty() {
                    cfg.api_key_digests.push(keyed_digest(k.as_bytes()));
                }
            }
        }
        if let Ok(basic) = std::env::var("SAM_BASIC_AUTH") {
            for pair in split_env_credentials(&basic) {
                if !pair.is_empty() {
                    let encoded = BASE64.encode(pair.as_bytes());
                    cfg.basic_token_digests
                        .push(keyed_digest(encoded.as_bytes()));
                }
            }
        }
        if let Ok(v) = std::env::var("SAM_METRICS_PUBLIC") {
            cfg.metrics_public = v.eq_ignore_ascii_case("true") || v == "1";
        }
        cfg
    }

    pub fn with_api_keys(keys: &[&str]) -> Self {
        Self {
            api_key_digests: keys
                .iter()
                .filter(|k| !k.is_empty())
                .map(|k| keyed_digest(k.as_bytes()))
                .collect(),
            basic_token_digests: Vec::new(),
            metrics_public: false,
        }
    }

    pub fn with_basic_auth(pairs: &[&str]) -> Self {
        Self {
            api_key_digests: Vec::new(),
            basic_token_digests: pairs
                .iter()
                .filter(|p| !p.is_empty())
                .map(|p| keyed_digest(BASE64.encode(p.as_bytes()).as_bytes()))
                .collect(),
            metrics_public: false,
        }
    }

    pub fn with_metrics_public(mut self, public: bool) -> Self {
        self.metrics_public = public;
        self
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.api_key_digests.is_empty() || !self.basic_token_digests.is_empty()
    }

    #[inline]
    pub fn authorize(
        &self,
        authorization_header: Option<&str>,
        x_api_key_header: Option<&str>,
        is_metrics_route: bool,
    ) -> bool {
        if !self.is_enabled() {
            return true;
        }
        if is_metrics_route && self.metrics_public {
            return true;
        }

        if let Some(key) = x_api_key_header {
            let trimmed = key.trim().as_bytes();
            if self.matches_api_key(trimmed) {
                return true;
            }
        }

        if let Some(auth) = authorization_header {
            let auth = auth.trim();
            if let Some((scheme, rest)) = auth.split_once(' ') {
                let token = rest.trim().as_bytes();
                if scheme.eq_ignore_ascii_case("apikey") || scheme.eq_ignore_ascii_case("bearer") {
                    return self.matches_api_key(token);
                }
                if scheme.eq_ignore_ascii_case("basic") {
                    return self.matches_basic(token);
                }
            }
        }

        false
    }

    #[inline]
    fn matches_api_key(&self, candidate: &[u8]) -> bool {
        let cand_digest = keyed_digest(candidate);
        let mut ok = false;
        for expected in &self.api_key_digests {
            ok |= ct_eq_32(&cand_digest, expected);
        }
        ok
    }

    #[inline]
    fn matches_basic(&self, candidate: &[u8]) -> bool {
        let cand_digest = keyed_digest(candidate);
        let mut ok = false;
        for expected in &self.basic_token_digests {
            ok |= ct_eq_32(&cand_digest, expected);
        }
        ok
    }
}

/// Splits comma-separated credentials while supporting `\,` escapes for commas inside passwords.
fn split_env_credentials(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                if next == ',' || next == '\\' {
                    cur.push(next);
                } else {
                    cur.push('\\');
                    cur.push(next);
                }
            } else {
                cur.push('\\');
            }
        } else if c == ',' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

fn process_hmac_key() -> &'static [u8; 32] {
    static KEY: OnceLock<[u8; 32]> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut k = [0u8; 32];
        k[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        k[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        k
    })
}

/// Computes `HMAC-SHA256(process_key, msg)` so credential comparison runs in fixed 32-byte time
/// independent of secret length.
fn keyed_digest(msg: &[u8]) -> [u8; 32] {
    let key = process_hmac_key();
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let inner = sha256_two(&ipad, msg);
    sha256_two(&opad, &inner)
}

/// Fixed 32-byte constant-time equality check (zero length or content timing side-channel).
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

fn sha256_two(prefix: &[u8], data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };

    let mut block = [0u8; 64];
    let mut blen = 0usize;
    let total_len = (prefix.len() as u64).wrapping_add(data.len() as u64);

    for slice in [prefix, data] {
        let mut idx = 0usize;
        while idx < slice.len() {
            let take = (64 - blen).min(slice.len() - idx);
            block[blen..blen + take].copy_from_slice(&slice[idx..idx + take]);
            blen += take;
            idx += take;
            if blen == 64 {
                compress(&mut state, &block);
                blen = 0;
            }
        }
    }

    block[blen] = 0x80;
    blen += 1;
    if blen > 56 {
        block[blen..64].fill(0);
        compress(&mut state, &block);
        block.fill(0);
    } else {
        block[blen..56].fill(0);
    }
    block[56..64].copy_from_slice(&(total_len * 8).to_be_bytes());
    compress(&mut state, &block);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_fips_vector_and_auth_digest() {
        let digest = sha256_two(b"", b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let cfg = AuthConfig::with_api_keys(&["short", "much-longer-secret-token-value"]);
        assert!(cfg.authorize(Some("Bearer short"), None, false));
        assert!(cfg.authorize(None, Some("much-longer-secret-token-value"), false));
        assert!(!cfg.authorize(Some("Bearer short!"), None, false));
        assert_eq!(
            split_env_credentials(r"user:p\,ass,other:pw\\1"),
            vec!["user:p,ass", r"other:pw\1"]
        );
    }
}
