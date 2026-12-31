//! Segment-level filter bitset cache (analogous to Lucene's Node Query Cache).
//!
//! Because Tantivy segments are immutable and uniquely identified by `SegmentId`, cached filter
//! doc-sets are valid for the entire lifetime of a segment with zero invalidation overhead.
//!
//! Automatically chooses between:
//! - `Sparse(Vec<u32>)` when density < 12.5% (L1-sequential iteration + galloping `seek()`)
//! - `Dense { words: Vec<u64>, count: u32 }` when density >= 12.5% (O(1) bitset `seek()` via TZCNT)

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use fxhash::{FxHashMap, FxHasher};
use tantivy::query::Scorer;
use tantivy::{DocId, DocSet, Score, SegmentId, TERMINATED};

const NUM_SHARDS: usize = 16;
/// Default per-index heap budget for cached segment filter bitsets (64 MiB).
const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Immutable cached set of matching `DocId`s within a single Tantivy segment.
#[derive(Debug)]
pub enum CachedDocSet {
    Empty,
    /// Sorted `DocId` list for sparse filters (< 12.5% of segment docs).
    Sparse(Vec<u32>),
    /// Packed 64-bit bitset for dense filters (>= 12.5% of segment docs).
    Dense { words: Vec<u64>, count: u32 },
}

impl CachedDocSet {
    /// Materializes a Tantivy `Scorer` into an optimal `CachedDocSet` (`Empty`, `Sparse`, or `Dense`).
    pub fn from_scorer(mut scorer: Box<dyn Scorer>, max_doc: DocId) -> Self {
        let mut doc = scorer.doc();
        if doc == TERMINATED || max_doc == 0 {
            return CachedDocSet::Empty;
        }

        let mut docs: Vec<u32> = Vec::with_capacity((scorer.size_hint() as usize).min(max_doc as usize).min(65_536));
        while doc != TERMINATED {
            docs.push(doc);
            doc = scorer.advance();
        }

        if docs.is_empty() {
            return CachedDocSet::Empty;
        }

        // Choose sparse sorted Vec<u32> when density < 12.5% (smaller/faster sequential scan +
        // galloping seek); otherwise pack into dense u64 bitset.
        let count = docs.len() as u32;
        if docs.len().saturating_mul(8) < max_doc as usize {
            CachedDocSet::Sparse(docs)
        } else {
            let num_words = ((max_doc as usize) + 63) >> 6;
            let mut words = vec![0u64; num_words];
            for d in docs {
                let idx = (d as usize) >> 6;
                if idx < words.len() {
                    words[idx] |= 1u64 << (d & 63);
                }
            }
            CachedDocSet::Dense { words, count }
        }
    }

    #[inline]
    pub fn len(&self) -> u32 {
        match self {
            CachedDocSet::Empty => 0,
            CachedDocSet::Sparse(v) => v.len() as u32,
            CachedDocSet::Dense { count, .. } => *count,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimated heap memory usage in bytes for enforcing the filter cache byte budget.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match self {
            CachedDocSet::Empty => 0,
            CachedDocSet::Sparse(v) => v.capacity() * std::mem::size_of::<u32>(),
            CachedDocSet::Dense { words, .. } => words.capacity() * std::mem::size_of::<u64>(),
        }
    }
}

/// Zero-copy `DocSet` + `Scorer` over an `Arc<CachedDocSet>`.
pub struct CachedDocSetScorer {
    docset: Arc<CachedDocSet>,
    /// For `Sparse`: current index in `Vec<u32>`. For `Dense`: current `u64` word index.
    pos: usize,
    /// For `Dense`: remaining unread set bits in `words[pos]`.
    cur_word: u64,
    current_doc: DocId,
    score: Score,
}

impl CachedDocSetScorer {
    pub fn new(docset: Arc<CachedDocSet>, score: Score) -> Self {
        match docset.as_ref() {
            CachedDocSet::Empty => Self {
                docset,
                pos: 0,
                cur_word: 0,
                current_doc: TERMINATED,
                score,
            },
            CachedDocSet::Sparse(docs) => {
                let first = docs.first().copied().unwrap_or(TERMINATED);
                Self {
                    docset,
                    pos: 0,
                    cur_word: 0,
                    current_doc: first,
                    score,
                }
            }
            CachedDocSet::Dense { words, .. } => {
                let mut pos = 0usize;
                while pos < words.len() && words[pos] == 0 {
                    pos += 1;
                }
                if pos >= words.len() {
                    Self {
                        docset,
                        pos,
                        cur_word: 0,
                        current_doc: TERMINATED,
                        score,
                    }
                } else {
                    let w = words[pos];
                    let tz = w.trailing_zeros();
                    let first = ((pos as u32) << 6) | tz;
                    let remaining = w & (w - 1);
                    Self {
                        docset,
                        pos,
                        cur_word: remaining,
                        current_doc: first,
                        score,
                    }
                }
            }
        }
    }
}

impl DocSet for CachedDocSetScorer {
    #[inline]
    fn advance(&mut self) -> DocId {
        if self.current_doc == TERMINATED {
            return TERMINATED;
        }
        match self.docset.as_ref() {
            CachedDocSet::Empty => TERMINATED,
            CachedDocSet::Sparse(docs) => {
                self.pos += 1;
                if self.pos < docs.len() {
                    // SAFETY: bounds checked above.
                    let d = unsafe { *docs.get_unchecked(self.pos) };
                    self.current_doc = d;
                    d
                } else {
                    self.current_doc = TERMINATED;
                    TERMINATED
                }
            }
            CachedDocSet::Dense { words, .. } => {
                if self.cur_word != 0 {
                    let tz = self.cur_word.trailing_zeros();
                    self.cur_word &= self.cur_word - 1;
                    let d = ((self.pos as u32) << 6) | tz;
                    self.current_doc = d;
                    return d;
                }
                let mut p = self.pos + 1;
                while p < words.len() {
                    let w = unsafe { *words.get_unchecked(p) };
                    if w != 0 {
                        let tz = w.trailing_zeros();
                        self.pos = p;
                        self.cur_word = w & (w - 1);
                        let d = ((p as u32) << 6) | tz;
                        self.current_doc = d;
                        return d;
                    }
                    p += 1;
                }
                self.pos = words.len();
                self.current_doc = TERMINATED;
                TERMINATED
            }
        }
    }

    #[inline]
    fn seek(&mut self, target: DocId) -> DocId {
        if self.current_doc == TERMINATED || target <= self.current_doc {
            return self.current_doc;
        }
        match self.docset.as_ref() {
            CachedDocSet::Empty => TERMINATED,
            CachedDocSet::Sparse(docs) => {
                let len = docs.len();
                // Exponential galloping search from `self.pos + 1` -> O(log(delta))
                let mut lo = self.pos + 1;
                if lo >= len {
                    self.current_doc = TERMINATED;
                    return TERMINATED;
                }
                if docs[lo] >= target {
                    self.pos = lo;
                    self.current_doc = docs[lo];
                    return self.current_doc;
                }
                let mut step = 1usize;
                let mut hi = lo + step;
                while hi < len && docs[hi] < target {
                    lo = hi;
                    step <<= 1;
                    hi = lo + step;
                }
                let bound_hi = hi.min(len);
                let rel = docs[lo..bound_hi].partition_point(|&d| d < target);
                let found = lo + rel;
                if found < len {
                    self.pos = found;
                    self.current_doc = docs[found];
                    self.current_doc
                } else {
                    self.pos = len;
                    self.current_doc = TERMINATED;
                    TERMINATED
                }
            }
            CachedDocSet::Dense { words, .. } => {
                let target_word = (target as usize) >> 6;
                if target_word >= words.len() {
                    self.pos = words.len();
                    self.cur_word = 0;
                    self.current_doc = TERMINATED;
                    return TERMINATED;
                }
                let mask = !0u64 << (target & 63);
                let w = words[target_word] & mask;
                if w != 0 {
                    let tz = w.trailing_zeros();
                    self.pos = target_word;
                    self.cur_word = w & (w - 1);
                    let d = ((target_word as u32) << 6) | tz;
                    self.current_doc = d;
                    return d;
                }
                let mut p = target_word + 1;
                while p < words.len() {
                    let w2 = unsafe { *words.get_unchecked(p) };
                    if w2 != 0 {
                        let tz = w2.trailing_zeros();
                        self.pos = p;
                        self.cur_word = w2 & (w2 - 1);
                        let d = ((p as u32) << 6) | tz;
                        self.current_doc = d;
                        return d;
                    }
                    p += 1;
                }
                self.pos = words.len();
                self.cur_word = 0;
                self.current_doc = TERMINATED;
                TERMINATED
            }
        }
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.current_doc
    }

    #[inline]
    fn size_hint(&self) -> u32 {
        self.docset.len()
    }
}

impl Scorer for CachedDocSetScorer {
    #[inline]
    fn score(&mut self) -> Score {
        self.score
    }
}

struct FilterCacheEntry {
    segment_id: SegmentId,
    canonical_key: String,
    docset: Arc<CachedDocSet>,
    bytes: usize,
}

struct FilterCacheShard {
    map: FxHashMap<u64, FilterCacheEntry>,
    order: VecDeque<u64>,
    bytes_used: usize,
}

impl FilterCacheShard {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
            bytes_used: 0,
        }
    }
}

/// 16-way sharded per-segment filter doc-set cache owned by each `IndexRuntime`.
/// Bounded by both entry count and heap byte budget so broad filters cannot OOM the engine.
pub struct SegmentFilterCache {
    max_entries_per_shard: usize,
    max_bytes_per_shard: usize,
    shards: [RwLock<FilterCacheShard>; NUM_SHARDS],
    hits: AtomicU64,
    misses: AtomicU64,
    entries: AtomicU64,
    bytes_used: AtomicU64,
}

impl SegmentFilterCache {
    pub fn new(max_entries: usize) -> Self {
        Self::with_limits(max_entries, DEFAULT_MAX_BYTES)
    }

    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let per_shard = if max_entries == 0 || max_bytes == 0 {
            0
        } else {
            (max_entries + NUM_SHARDS - 1) / NUM_SHARDS
        };
        let bytes_per_shard = if per_shard == 0 {
            0
        } else {
            ((max_bytes + NUM_SHARDS - 1) / NUM_SHARDS).max(1)
        };
        Self {
            max_entries_per_shard: per_shard,
            max_bytes_per_shard: bytes_per_shard,
            shards: std::array::from_fn(|_| RwLock::new(FilterCacheShard::new())),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            entries: AtomicU64::new(0),
            bytes_used: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_entries_per_shard > 0
    }

    #[inline]
    fn entry_hash(segment_id: SegmentId, key_hash: u64) -> u64 {
        let mut h = FxHasher::default();
        segment_id.hash(&mut h);
        key_hash.hash(&mut h);
        h.finish()
    }

    #[inline]
    pub fn get(
        &self,
        segment_id: SegmentId,
        key_hash: u64,
        canonical_key: &str,
    ) -> Option<Arc<CachedDocSet>> {
        if !self.is_enabled() {
            return None;
        }
        let h = Self::entry_hash(segment_id, key_hash);
        let shard = &self.shards[(h as usize) & (NUM_SHARDS - 1)];
        let guard = shard.read().ok()?;
        if let Some(entry) = guard.map.get(&h) {
            if entry.segment_id == segment_id && entry.canonical_key == canonical_key {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(Arc::clone(&entry.docset));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn insert(
        &self,
        segment_id: SegmentId,
        key_hash: u64,
        canonical_key: String,
        docset: Arc<CachedDocSet>,
    ) {
        if !self.is_enabled() {
            return;
        }
        let entry_bytes = docset.heap_bytes() + canonical_key.capacity() + 64;
        // Skip caching single oversized docsets that exceed a single shard's byte budget.
        if entry_bytes > self.max_bytes_per_shard {
            return;
        }
        let h = Self::entry_hash(segment_id, key_hash);
        let shard = &self.shards[(h as usize) & (NUM_SHARDS - 1)];
        let Ok(mut guard) = shard.write() else {
            return;
        };

        let entry = FilterCacheEntry {
            segment_id,
            canonical_key,
            docset,
            bytes: entry_bytes,
        };
        if let Some(prev) = guard.map.insert(h, entry) {
            guard.bytes_used = guard.bytes_used.saturating_sub(prev.bytes);
            self.bytes_used.fetch_sub(prev.bytes as u64, Ordering::Relaxed);
            if let Some(pos) = guard.order.iter().position(|&k| k == h) {
                guard.order.remove(pos);
            }
            guard.order.push_back(h);
        } else {
            guard.order.push_back(h);
            self.entries.fetch_add(1, Ordering::Relaxed);
        }
        guard.bytes_used = guard.bytes_used.saturating_add(entry_bytes);
        self.bytes_used
            .fetch_add(entry_bytes as u64, Ordering::Relaxed);

        while guard.map.len() > self.max_entries_per_shard
            || guard.bytes_used > self.max_bytes_per_shard
        {
            if let Some(oldest) = guard.order.pop_front() {
                if let Some(removed) = guard.map.remove(&oldest) {
                    guard.bytes_used = guard.bytes_used.saturating_sub(removed.bytes);
                    self.entries.fetch_sub(1, Ordering::Relaxed);
                    self.bytes_used
                        .fetch_sub(removed.bytes as u64, Ordering::Relaxed);
                }
            } else {
                break;
            }
        }
    }

    /// Removes entries belonging to segments that are no longer live in the index reader.
    pub fn retain_segments(&self, live_segments: &[SegmentId]) {
        if !self.is_enabled() {
            return;
        }
        for shard in &self.shards {
            if let Ok(mut guard) = shard.write() {
                let before = guard.map.len();
                let mut reclaimed_bytes = 0usize;
                guard.map.retain(|_, entry| {
                    let keep = live_segments.contains(&entry.segment_id);
                    if !keep {
                        reclaimed_bytes = reclaimed_bytes.saturating_add(entry.bytes);
                    }
                    keep
                });
                let after = guard.map.len();
                if after < before {
                    guard.bytes_used = guard.bytes_used.saturating_sub(reclaimed_bytes);
                    self.entries
                        .fetch_sub((before - after) as u64, Ordering::Relaxed);
                    self.bytes_used
                        .fetch_sub(reclaimed_bytes as u64, Ordering::Relaxed);
                    let remaining_keys = &guard.map;
                    let mut new_order = VecDeque::with_capacity(after);
                    for k in guard.order.iter().copied() {
                        if remaining_keys.contains_key(&k) {
                            new_order.push_back(k);
                        }
                    }
                    guard.order = new_order;
                }
            }
        }
    }

    #[inline]
    pub fn bytes_used(&self) -> u64 {
        self.bytes_used.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn entries(&self) -> u64 {
        self.entries.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cached_docset_sparse_and_dense_seek_and_advance() {
        // Sparse
        let sparse = Arc::new(CachedDocSet::Sparse(vec![2, 5, 10, 100, 101, 500]));
        let mut s = CachedDocSetScorer::new(sparse, 0.0);
        assert_eq!(s.size_hint(), 6);
        assert_eq!(s.doc(), 2);
        assert_eq!(s.advance(), 5);
        assert_eq!(s.seek(10), 10);
        assert_eq!(s.seek(50), 100);
        assert_eq!(s.advance(), 101);
        assert_eq!(s.seek(501), TERMINATED);

        // Dense
        let mut words = vec![0u64; 4];
        for d in [0u32, 3, 63, 64, 127, 200] {
            words[(d >> 6) as usize] |= 1u64 << (d & 63);
        }
        let dense = Arc::new(CachedDocSet::Dense { words, count: 6 });
        let mut d = CachedDocSetScorer::new(dense, 0.0);
        assert_eq!(d.size_hint(), 6);
        assert_eq!(d.doc(), 0);
        assert_eq!(d.advance(), 3);
        assert_eq!(d.seek(63), 63);
        assert_eq!(d.advance(), 64);
        assert_eq!(d.seek(100), 127);
        assert_eq!(d.seek(200), 200);
        assert_eq!(d.advance(), TERMINATED);
    }
}
