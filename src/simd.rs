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
        bytes
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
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
        let mut vacc = vdupq_n_f32(f32::NEG_INFINITY);
        while i + 4 <= len {
            let v = vld1q_f32(scores.as_ptr().add(i));
            vacc = vmaxnmq_f32(vacc, v);
            i += 4;
        }
        acc = vmaxnmvq_f32(vacc);
    }
    while i < len {
        if scores[i] > acc {
            acc = scores[i];
        }
        i += 1;
    }
    if acc == f32::NEG_INFINITY && !scores.iter().any(|&x| x == f32::NEG_INFINITY) {
        return f32::NAN;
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
        let mut vacc = _mm_set1_ps(f32::NEG_INFINITY);
        while i + 4 <= len {
            let v = _mm_loadu_ps(scores.as_ptr().add(i));
            // `_mm_max_ps(v, vacc)` returns `vacc` when `v` is NaN, ignoring NaNs consistently.
            vacc = _mm_max_ps(v, vacc);
            i += 4;
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), vacc);
        for x in tmp {
            if x > acc {
                acc = x;
            }
        }
    }
    while i < len {
        if scores[i] > acc {
            acc = scores[i];
        }
        i += 1;
    }
    if acc == f32::NEG_INFINITY && !scores.iter().any(|&x| x == f32::NEG_INFINITY) {
        return f32::NAN;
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
        let mut vmin = vdupq_n_f64(f64::INFINITY);
        let mut vmax = vdupq_n_f64(f64::NEG_INFINITY);
        while i + 2 <= len {
            let v = vld1q_f64(values.as_ptr().add(i));
            vsum = vaddq_f64(vsum, v);
            vmin = vminnmq_f64(vmin, v);
            vmax = vmaxnmq_f64(vmax, v);
            i += 2;
        }
        sum = vaddvq_f64(vsum);
        min = vminnmvq_f64(vmin);
        max = vmaxnmvq_f64(vmax);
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
        let mut vmin = _mm_set1_pd(f64::INFINITY);
        let mut vmax = _mm_set1_pd(f64::NEG_INFINITY);
        while i + 2 <= len {
            let v = _mm_loadu_pd(values.as_ptr().add(i));
            vsum = _mm_add_pd(vsum, v);
            vmin = _mm_min_pd(v, vmin);
            vmax = _mm_max_pd(v, vmax);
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

/// Hardware-accelerated 4×-unrolled SIMD dot product over `f32` slices (16 floats/iter on NEON & SSE2).
#[inline]
pub fn dot_product_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64 and `len <= a.len().min(b.len())`.
        unsafe { dot_product_f32_neon(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64 and `len <= a.len().min(b.len())`.
        unsafe { dot_product_f32_sse2(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        a[..len].iter().zip(&b[..len]).map(|(x, y)| x * y).sum()
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_product_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;

    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    while i + 16 <= len {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= len {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < len {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot_product_f32_sse2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;

    let mut i = 0usize;
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();

    while i + 16 <= len {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i))));
        acc1 = _mm_add_ps(
            acc1,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 4)), _mm_loadu_ps(b.add(i + 4))),
        );
        acc2 = _mm_add_ps(
            acc2,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 8)), _mm_loadu_ps(b.add(i + 8))),
        );
        acc3 = _mm_add_ps(
            acc3,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 12)), _mm_loadu_ps(b.add(i + 12))),
        );
        i += 16;
    }
    acc0 = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    while i + 4 <= len {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i))));
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc0);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while i < len {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// Hardware-accelerated 4×-unrolled SIMD squared L2 (Euclidean) distance over `f32` slices.
#[inline]
pub fn l2_squared_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { l2_squared_f32_neon(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { l2_squared_f32_sse2(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        a[..len]
            .iter()
            .zip(&b[..len])
            .map(|(x, y)| {
                let d = x - y;
                d * d
            })
            .sum()
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn l2_squared_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;

    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    while i + 16 <= len {
        let d0 = vsubq_f32(vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        let d1 = vsubq_f32(vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        let d2 = vsubq_f32(vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
        let d3 = vsubq_f32(vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= len {
        let d = vsubq_f32(vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        acc0 = vfmaq_f32(acc0, d, d);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < len {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn l2_squared_f32_sse2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;

    let mut i = 0usize;
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();

    while i + 16 <= len {
        let d0 = _mm_sub_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i)));
        let d1 = _mm_sub_ps(_mm_loadu_ps(a.add(i + 4)), _mm_loadu_ps(b.add(i + 4)));
        let d2 = _mm_sub_ps(_mm_loadu_ps(a.add(i + 8)), _mm_loadu_ps(b.add(i + 8)));
        let d3 = _mm_sub_ps(_mm_loadu_ps(a.add(i + 12)), _mm_loadu_ps(b.add(i + 12)));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(d2, d2));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(d3, d3));
        i += 16;
    }
    acc0 = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    while i + 4 <= len {
        let d = _mm_sub_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i)));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d, d));
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc0);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while i < len {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

/// Normalizes an `f32` vector in place to unit L2 length and returns its original L2 norm
/// (or `0.0` for zero vectors). Handles huge/subnormal finite vectors without `f32` square overflow.
#[inline]
pub fn normalize_in_place_f32(v: &mut [f32]) -> f32 {
    let norm_sq = dot_product_f32(v, v);
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let norm = norm_sq.sqrt();
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
            for x in v.iter_mut() {
                *x *= inv;
            }
            return norm;
        }
    }

    // Numerically stable fallback when `dot_product_f32(v, v)` overflowed to infinity or
    // underflowed to zero despite finite non-zero components.
    let mut max_abs = 0.0f32;
    for &x in v.iter() {
        if !x.is_finite() {
            return f32::NAN;
        }
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }

    let inv_max = 1.0 / max_abs;
    for x in v.iter_mut() {
        *x *= inv_max;
    }
    let scaled_norm = dot_product_f32(v, v).sqrt();
    if scaled_norm > 0.0 && scaled_norm.is_finite() {
        let inv = 1.0 / scaled_norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
        let full = (max_abs as f64) * (scaled_norm as f64);
        if full.is_finite() {
            full as f32
        } else {
            f32::MAX
        }
    } else {
        0.0
    }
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

    #[test]
    fn test_simd_vector_distances_and_normalize() {
        for dim in [3usize, 17, 128, 385] {
            let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin()).collect();
            let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.29).cos()).collect();

            let expected_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let expected_l2: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();

            assert!(
                (dot_product_f32(&a, &b) - expected_dot).abs()
                    <= 1e-5 * expected_dot.abs().max(1.0)
            );
            assert!(
                (l2_squared_f32(&a, &b) - expected_l2).abs() <= 1e-5 * expected_l2.abs().max(1.0)
            );

            let mut norm_v = a.clone();
            let norm = normalize_in_place_f32(&mut norm_v);
            assert!(norm > 0.0);
            assert!((dot_product_f32(&norm_v, &norm_v) - 1.0).abs() < 1e-4);
        }
    }
}
