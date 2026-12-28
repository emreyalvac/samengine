//! Hardware-accelerated SIMD utilities for hot paths (ARM64 NEON & x86_64 SSE2, with scalar
//! fallbacks on other targets), plus SIMD JSON (`simd-json`) and NDJSON (`memchr`) helpers.

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::{EngineError, EngineResult};

/// Parses a JSON byte slice into `serde_json::Value` using `simd-json` (NEON / AVX2 / SSE4.2).
#[inline]
pub fn parse_json_value(bytes: &[u8]) -> EngineResult<Value> {
    let mut owned = bytes.to_vec();
    simd_json::serde::from_slice(&mut owned)
        .map_err(|e| EngineError::QueryParsing(format!("invalid JSON body: {e}")))
}

/// Parses a JSON byte slice into any `DeserializeOwned` type using `simd-json`.
#[inline]
pub fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> EngineResult<T> {
    let mut owned = bytes.to_vec();
    simd_json::serde::from_slice(&mut owned)
        .map_err(|e| EngineError::QueryParsing(format!("invalid JSON body: {e}")))
}

/// Parses a JSON string into `serde_json::Value` using `simd-json`.
#[inline]
pub fn parse_json_str(s: &str) -> EngineResult<Value> {
    parse_json_value(s.as_bytes())
}

/// Splits NDJSON payload bytes on `\n` using SIMD `memchr`, stripping optional trailing `\r`.
pub fn split_ndjson_lines(raw: &[u8]) -> Vec<&[u8]> {
    let trimmed = raw.strip_suffix(b"\n").unwrap_or(raw);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    for pos in memchr::memchr_iter(b'\n', trimmed) {
        let mut line = &trimmed[start..pos];
        if let Some(stripped) = line.strip_suffix(b"\r") {
            line = stripped;
        }
        lines.push(line);
        start = pos + 1;
    }
    let mut last = &trimmed[start..];
    if let Some(stripped) = last.strip_suffix(b"\r") {
        last = stripped;
    }
    lines.push(last);
    lines
}

/// SIMD check whether all bytes in `bytes` are ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`).
#[inline]
pub fn is_all_ascii_whitespace(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64.
        unsafe { is_all_ascii_whitespace_neon(bytes) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { is_all_ascii_whitespace_sse2(bytes) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        bytes.iter().all(|b| b.is_ascii_whitespace())
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn is_all_ascii_whitespace_neon(bytes: &[u8]) -> bool {
    use std::arch::aarch64::*;

    let len = bytes.len();
    let mut i = 0usize;
    if len >= 16 {
        let sp = vdupq_n_u8(b' ');
        let tab = vdupq_n_u8(b'\t');
        let nl = vdupq_n_u8(b'\n');
        let cr = vdupq_n_u8(b'\r');
        while i + 16 <= len {
            let chunk = vld1q_u8(bytes.as_ptr().add(i));
            let m = vorrq_u8(
                vorrq_u8(vceqq_u8(chunk, sp), vceqq_u8(chunk, tab)),
                vorrq_u8(vceqq_u8(chunk, nl), vceqq_u8(chunk, cr)),
            );
            if vminvq_u8(m) == 0 {
                return false;
            }
            i += 16;
        }
    }
    while i < len {
        if !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn is_all_ascii_whitespace_sse2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let mut i = 0usize;
    if len >= 16 {
        let sp = _mm_set1_epi8(b' ' as i8);
        let tab = _mm_set1_epi8(b'\t' as i8);
        let nl = _mm_set1_epi8(b'\n' as i8);
        let cr = _mm_set1_epi8(b'\r' as i8);
        while i + 16 <= len {
            let chunk = _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i);
            let m = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(chunk, sp), _mm_cmpeq_epi8(chunk, tab)),
                _mm_or_si128(_mm_cmpeq_epi8(chunk, nl), _mm_cmpeq_epi8(chunk, cr)),
            );
            if _mm_movemask_epi8(m) != 0xFFFF {
                return false;
            }
            i += 16;
        }
    }
    while i < len {
        if !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
            return false;
        }
        i += 1;
    }
    true
}

/// SIMD-accelerated ASCII lowercasing (16 bytes/iteration on NEON & SSE2).
pub fn to_ascii_lowercase(input: &str) -> String {
    let mut out = input.as_bytes().to_vec();
    to_ascii_lowercase_in_place(&mut out);
    // SAFETY: Converting ASCII 'A'..'Z' to 'a'..'z' preserves valid UTF-8.
    unsafe { String::from_utf8_unchecked(out) }
}

#[inline]
pub fn to_ascii_lowercase_in_place(bytes: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        to_ascii_lowercase_neon(bytes);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        to_ascii_lowercase_sse2(bytes);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        bytes.make_ascii_lowercase();
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn to_ascii_lowercase_neon(bytes: &mut [u8]) {
    use std::arch::aarch64::*;

    let len = bytes.len();
    let mut i = 0usize;
    if len >= 16 {
        let a_upper = vdupq_n_u8(b'A');
        let z_upper = vdupq_n_u8(b'Z');
        let diff = vdupq_n_u8(0x20);
        while i + 16 <= len {
            let ptr = bytes.as_mut_ptr().add(i);
            let chunk = vld1q_u8(ptr);
            let mask = vandq_u8(vcgeq_u8(chunk, a_upper), vcleq_u8(chunk, z_upper));
            let lowered = vaddq_u8(chunk, vandq_u8(mask, diff));
            vst1q_u8(ptr, lowered);
            i += 16;
        }
    }
    while i < len {
        bytes[i] = bytes[i].to_ascii_lowercase();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn to_ascii_lowercase_sse2(bytes: &mut [u8]) {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let mut i = 0usize;
    if len >= 16 {
        // Signed comparison works for ASCII (< 128).
        let before_a = _mm_set1_epi8((b'A' - 1) as i8);
        let after_z = _mm_set1_epi8((b'Z' + 1) as i8);
        let diff = _mm_set1_epi8(0x20);
        while i + 16 <= len {
            let ptr = bytes.as_mut_ptr().add(i) as *mut __m128i;
            let chunk = _mm_loadu_si128(ptr);
            let ge_a = _mm_cmpgt_epi8(chunk, before_a);
            let le_z = _mm_cmpgt_epi8(after_z, chunk);
            let mask = _mm_and_si128(ge_a, le_z);
            let lowered = _mm_add_epi8(chunk, _mm_and_si128(mask, diff));
            _mm_storeu_si128(ptr, lowered);
            i += 16;
        }
    }
    while i < len {
        bytes[i] = bytes[i].to_ascii_lowercase();
        i += 1;
    }
}

/// SIMD-accelerated validation of index name bytes (checks no uppercase ASCII, no control/space
/// bytes `<= 0x20`, and no forbidden chars `/\*"<>|,?`).
#[inline]
pub fn has_invalid_index_name_bytes(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { has_invalid_index_name_neon(bytes) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        has_invalid_index_name_scalar(bytes)
    }
}

#[inline]
fn is_forbidden_byte(b: u8) -> bool {
    b <= b' '
        || (b'A'..=b'Z').contains(&b)
        || matches!(
            b,
            b'/' | b'\\' | b'*' | b'?' | b'"' | b'<' | b'>' | b'|' | b','
        )
}

#[allow(dead_code)]
fn has_invalid_index_name_scalar(bytes: &[u8]) -> bool {
    bytes.iter().any(|&b| is_forbidden_byte(b))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn has_invalid_index_name_neon(bytes: &[u8]) -> bool {
    use std::arch::aarch64::*;

    let len = bytes.len();
    let mut i = 0usize;
    if len >= 16 {
        let sp = vdupq_n_u8(b' ');
        let a_upper = vdupq_n_u8(b'A');
        let z_upper = vdupq_n_u8(b'Z');
        let f_slash = vdupq_n_u8(b'/');
        let b_slash = vdupq_n_u8(b'\\');
        let star = vdupq_n_u8(b'*');
        let qmark = vdupq_n_u8(b'?');
        let quote = vdupq_n_u8(b'"');
        let lt = vdupq_n_u8(b'<');
        let gt = vdupq_n_u8(b'>');
        let pipe = vdupq_n_u8(b'|');
        let comma = vdupq_n_u8(b',');

        while i + 16 <= len {
            let v = vld1q_u8(bytes.as_ptr().add(i));
            let is_ctrl_or_sp = vcleq_u8(v, sp);
            let is_upper = vandq_u8(vcgeq_u8(v, a_upper), vcleq_u8(v, z_upper));
            let is_sym1 = vorrq_u8(
                vorrq_u8(vceqq_u8(v, f_slash), vceqq_u8(v, b_slash)),
                vorrq_u8(vceqq_u8(v, star), vceqq_u8(v, qmark)),
            );
            let is_sym2 = vorrq_u8(
                vorrq_u8(vceqq_u8(v, quote), vceqq_u8(v, lt)),
                vorrq_u8(
                    vceqq_u8(v, gt),
                    vorrq_u8(vceqq_u8(v, pipe), vceqq_u8(v, comma)),
                ),
            );
            let bad = vorrq_u8(
                vorrq_u8(is_ctrl_or_sp, is_upper),
                vorrq_u8(is_sym1, is_sym2),
            );
            if vmaxvq_u8(bad) != 0 {
                return true;
            }
            i += 16;
        }
    }
    while i < len {
        if is_forbidden_byte(bytes[i]) {
            return true;
        }
        i += 1;
    }
    false
}

/// SIMD-accelerated `max` over a slice of `f32` hit scores (4-wide NEON / SSE).
#[inline]
pub fn max_f32(scores: &[f32]) -> Option<f32> {
    if scores.is_empty() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        Some(unsafe { max_f32_neon(scores) })
    }
    #[cfg(target_arch = "x86_64")]
    {
        Some(unsafe { max_f32_sse(scores) })
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scores.iter().copied().reduce(f32::max)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn max_f32_neon(scores: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let len = scores.len();
    let mut i = 0usize;
    let mut acc = f32::NEG_INFINITY;
    if len >= 4 {
        let mut vacc = vld1q_f32(scores.as_ptr());
        i = 4;
        while i + 4 <= len {
            let v = vld1q_f32(scores.as_ptr().add(i));
            vacc = vmaxq_f32(vacc, v);
            i += 4;
        }
        acc = vmaxvq_f32(vacc);
    }
    while i < len {
        if scores[i] > acc {
            acc = scores[i];
        }
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn max_f32_sse(scores: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = scores.len();
    let mut i = 0usize;
    let mut acc = f32::NEG_INFINITY;
    if len >= 4 {
        let mut vacc = _mm_loadu_ps(scores.as_ptr());
        i = 4;
        while i + 4 <= len {
            let v = _mm_loadu_ps(scores.as_ptr().add(i));
            vacc = _mm_max_ps(vacc, v);
            i += 4;
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), vacc);
        acc = tmp[0].max(tmp[1]).max(tmp[2]).max(tmp[3]);
    }
    while i < len {
        if scores[i] > acc {
            acc = scores[i];
        }
        i += 1;
    }
    acc
}

/// SIMD-accelerated `(sum, min, max)` reduction over `f64` slices (NEON / SSE2).
#[inline]
pub fn sum_min_max_f64(values: &[f64]) -> Option<(f64, f64, f64)> {
    if values.is_empty() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        Some(unsafe { sum_min_max_f64_neon(values) })
    }
    #[cfg(target_arch = "x86_64")]
    {
        Some(unsafe { sum_min_max_f64_sse2(values) })
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sum = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in values {
            sum += v;
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
        Some((sum, min, max))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sum_min_max_f64_neon(values: &[f64]) -> (f64, f64, f64) {
    use std::arch::aarch64::*;

    let len = values.len();
    let mut i = 0usize;
    let mut sum = 0.0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;

    if len >= 2 {
        let mut vsum = vdupq_n_f64(0.0);
        let mut vmin = vld1q_f64(values.as_ptr());
        let mut vmax = vmin;
        vsum = vaddq_f64(vsum, vmin);
        i = 2;
        while i + 2 <= len {
            let v = vld1q_f64(values.as_ptr().add(i));
            vsum = vaddq_f64(vsum, v);
            vmin = vminq_f64(vmin, v);
            vmax = vmaxq_f64(vmax, v);
            i += 2;
        }
        sum = vaddvq_f64(vsum);
        min = vminvq_f64(vmin);
        max = vmaxvq_f64(vmax);
    }

    while i < len {
        let v = values[i];
        sum += v;
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        i += 1;
    }
    (sum, min, max)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sum_min_max_f64_sse2(values: &[f64]) -> (f64, f64, f64) {
    use std::arch::x86_64::*;

    let len = values.len();
    let mut i = 0usize;
    let mut sum = 0.0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;

    if len >= 2 {
        let mut vsum = _mm_setzero_pd();
        let mut vmin = _mm_loadu_pd(values.as_ptr());
        let mut vmax = vmin;
        vsum = _mm_add_pd(vsum, vmin);
        i = 2;
        while i + 2 <= len {
            let v = _mm_loadu_pd(values.as_ptr().add(i));
            vsum = _mm_add_pd(vsum, v);
            vmin = _mm_min_pd(vmin, v);
            vmax = _mm_max_pd(vmax, v);
            i += 2;
        }
        let mut s_arr = [0.0f64; 2];
        let mut mn_arr = [0.0f64; 2];
        let mut mx_arr = [0.0f64; 2];
        _mm_storeu_pd(s_arr.as_mut_ptr(), vsum);
        _mm_storeu_pd(mn_arr.as_mut_ptr(), vmin);
        _mm_storeu_pd(mx_arr.as_mut_ptr(), vmax);
        sum = s_arr[0] + s_arr[1];
        min = mn_arr[0].min(mn_arr[1]);
        max = mx_arr[0].max(mx_arr[1]);
    }

    while i < len {
        let v = values[i];
        sum += v;
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        i += 1;
    }
    (sum, min, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_whitespace() {
        assert!(is_all_ascii_whitespace(b""));
        assert!(is_all_ascii_whitespace(b"   \t\r\n  "));
        assert!(is_all_ascii_whitespace(&vec![b' '; 65]));
        assert!(!is_all_ascii_whitespace(b"                a"));
        assert!(!is_all_ascii_whitespace(b"   {}"));
    }

    #[test]
    fn test_simd_lowercase() {
        let s = "Hello_WORLD-1234567890_ABCDEFGHIJKLMNOP!";
        assert_eq!(to_ascii_lowercase(s), s.to_ascii_lowercase());
        assert_eq!(to_ascii_lowercase("short"), "short");
    }

    #[test]
    fn test_simd_index_name_validation() {
        assert!(!has_invalid_index_name_bytes(b".kibana_task_manager_12345"));
        assert!(has_invalid_index_name_bytes(b"very_long_index_name_WithUpper"));
        assert!(has_invalid_index_name_bytes(b"very_long_index_name_with*star"));
        assert!(has_invalid_index_name_bytes(b"bad space"));
    }

    #[test]
    fn test_simd_max_f32_and_f64_stats() {
        let scores = vec![0.5, 1.2, 3.8, 2.1, 9.4, 0.1, 4.4, 7.7, 8.9];
        assert_eq!(max_f32(&scores), Some(9.4));
        assert_eq!(max_f32(&[]), None);

        let vals = vec![10.0, 20.5, -5.0, 100.0, 3.5];
        let (sum, min, max) = sum_min_max_f64(&vals).unwrap();
        assert!((sum - 129.0).abs() < 1e-9);
        assert_eq!(min, -5.0);
        assert_eq!(max, 100.0);
    }

    #[test]
    fn test_simd_ndjson_split() {
        let data = b"{\"a\":1}\n{\"b\":2}\r\n{\"c\":3}\n";
        let lines = split_ndjson_lines(data);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], br#"{"a":1}"#);
        assert_eq!(lines[1], br#"{"b":2}"#);
        assert_eq!(lines[2], br#"{"c":3}"#);
    }
}
