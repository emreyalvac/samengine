use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

/// Lightweight optional authentication supporting API Keys (`Authorization: ApiKey <k>`,
/// `Authorization: Bearer <k>`, `X-API-Key: <k>`) and HTTP Basic Auth (`Authorization: Basic ...`).
///
/// Configured via environment variables:
/// - `SAM_API_KEY`: comma-separated list of accepted API keys
/// - `SAM_BASIC_AUTH`: comma-separated list of `user:password` pairs
/// - `SAM_METRICS_PUBLIC`: set to `true` or `1` to allow unauthenticated scraping of `/_metrics`
///
/// When neither `SAM_API_KEY` nor `SAM_BASIC_AUTH` is configured, `is_enabled()` returns `false`
/// and every request bypasses auth with a single branch check.
#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    api_keys: Vec<Vec<u8>>,
    basic_tokens: Vec<Vec<u8>>,
    pub metrics_public: bool,
}

impl AuthConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(keys) = std::env::var("SAM_API_KEY") {
            for k in keys.split(',') {
                let trimmed = k.trim();
                if !trimmed.is_empty() {
                    cfg.api_keys.push(trimmed.as_bytes().to_vec());
                }
            }
        }
        if let Ok(basic) = std::env::var("SAM_BASIC_AUTH") {
            for pair in basic.split(',') {
                let trimmed = pair.trim();
                if !trimmed.is_empty() {
                    let encoded = BASE64.encode(trimmed.as_bytes());
                    cfg.basic_tokens.push(encoded.into_bytes());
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
            api_keys: keys
                .iter()
                .filter(|k| !k.is_empty())
                .map(|k| k.as_bytes().to_vec())
                .collect(),
            basic_tokens: Vec::new(),
            metrics_public: false,
        }
    }

    pub fn with_basic_auth(pairs: &[&str]) -> Self {
        Self {
            api_keys: Vec::new(),
            basic_tokens: pairs
                .iter()
                .filter(|p| !p.is_empty())
                .map(|p| BASE64.encode(p.as_bytes()).into_bytes())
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
        !self.api_keys.is_empty() || !self.basic_tokens.is_empty()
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
        let mut ok = false;
        for expected in &self.api_keys {
            ok |= ct_eq(candidate, expected);
        }
        ok
    }

    #[inline]
    fn matches_basic(&self, candidate: &[u8]) -> bool {
        let mut ok = false;
        for expected in &self.basic_tokens {
            ok |= ct_eq(candidate, expected);
        }
        ok
    }
}

/// Constant-time byte comparison for auth secrets.
#[inline]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
