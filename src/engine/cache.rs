use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use fxhash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};

const NUM_SHARDS: usize = 16;
const MAX_CACHED_BODY_BYTES: usize = 64 * 1024;
const MAX_CACHED_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

struct CacheEntry {
    pattern: String,
    generations: Vec<(String, u64)>,
    body: Vec<u8>,
    flags: u8,
    response: Arc<Vec<u8>>,
}

struct CacheShard {
    map: FxHashMap<u64, CacheEntry>,
    order: VecDeque<u64>,
}

impl CacheShard {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
        }
    }
}

/// Lock-light, sharded, segment-generation-aware query/filter result cache.
///
/// Every entry is keyed by `(index_pattern, [(index_name, reader_generation)...], raw_query_body,
/// flags)`. Whenever an index commits, refreshes, or force-merges, its `reader_generation`
/// increments atomically, guaranteeing stale results are never served.
pub struct QueryCache {
    max_entries_per_shard: usize,
    shards: [RwLock<CacheShard>; NUM_SHARDS],
    hits: AtomicU64,
    misses: AtomicU64,
    entries: AtomicU64,
}

impl QueryCache {
    pub fn new(max_entries: usize) -> Self {
        let per_shard = if max_entries == 0 {
            0
        } else {
            (max_entries + NUM_SHARDS - 1) / NUM_SHARDS
        };
        let shards = std::array::from_fn(|_| RwLock::new(CacheShard::new()));
        Self {
            max_entries_per_shard: per_shard,
            shards,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            entries: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_entries_per_shard > 0
    }

    /// Returns false for queries containing relative date math (`"now"`) or oversized bodies.
    #[inline]
    pub fn is_cacheable(&self, body: &[u8]) -> bool {
        if !self.is_enabled() || body.len() > MAX_CACHED_BODY_BYTES {
            return false;
        }
        // Fast scan for relative date math `"now"` (e.g. "now-15m")
        !contains_subslice(body, b"\"now")
    }

    #[inline]
    pub fn compute_key_hash(
        pattern: &str,
        generations: &[(String, u64)],
        body: &[u8],
        flags: u8,
    ) -> u64 {
        let mut h = FxHasher::default();
        pattern.hash(&mut h);
        generations.len().hash(&mut h);
        for (name, gen) in generations {
            name.hash(&mut h);
            gen.hash(&mut h);
        }
        body.hash(&mut h);
        flags.hash(&mut h);
        h.finish()
    }

    #[inline]
    pub fn get(
        &self,
        hash: u64,
        pattern: &str,
        generations: &[(String, u64)],
        body: &[u8],
        flags: u8,
    ) -> Option<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return None;
        }
        let shard = &self.shards[(hash as usize) & (NUM_SHARDS - 1)];
        let guard = shard.read().ok()?;
        if let Some(entry) = guard.map.get(&hash) {
            if entry.flags == flags
                && entry.pattern == pattern
                && entry.body.as_slice() == body
                && entry.generations.as_slice() == generations
            {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(Arc::clone(&entry.response));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn insert(
        &self,
        hash: u64,
        pattern: String,
        generations: Vec<(String, u64)>,
        body: Vec<u8>,
        flags: u8,
        response: Arc<Vec<u8>>,
    ) {
        if !self.is_enabled() || response.len() > MAX_CACHED_RESPONSE_BYTES {
            return;
        }
        let shard = &self.shards[(hash as usize) & (NUM_SHARDS - 1)];
        let Ok(mut guard) = shard.write() else {
            return;
        };

        let entry = CacheEntry {
            pattern,
            generations,
            body,
            flags,
            response,
        };

        if guard.map.insert(hash, entry).is_none() {
            guard.order.push_back(hash);
            self.entries.fetch_add(1, Ordering::Relaxed);

            while guard.map.len() > self.max_entries_per_shard {
                if let Some(oldest) = guard.order.pop_front() {
                    if guard.map.remove(&oldest).is_some() {
                        self.entries.fetch_sub(1, Ordering::Relaxed);
                    }
                } else {
                    break;
                }
            }
        }
    }

    pub fn clear(&self) {
        for shard in &self.shards {
            if let Ok(mut guard) = shard.write() {
                let removed = guard.map.len() as u64;
                guard.map.clear();
                guard.order.clear();
                if removed > 0 {
                    self.entries.fetch_sub(removed, Ordering::Relaxed);
                }
            }
        }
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

#[inline]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let first = needle[0];
    let mut pos = 0;
    while let Some(rel) = memchr::memchr(first, &haystack[pos..]) {
        let idx = pos + rel;
        if idx + needle.len() <= haystack.len() && &haystack[idx..idx + needle.len()] == needle {
            return true;
        }
        pos = idx + 1;
    }
    false
}
