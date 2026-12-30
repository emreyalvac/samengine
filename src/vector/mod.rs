//! Pure-Rust, contiguous-memory, SIMD-accelerated HNSW + exact-scan vector index for
//! Elasticsearch-compatible `dense_vector` fields and `knn` / hybrid RRF search.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::RwLock;

use fxhash::{hash64, FxHashMap, FxHashSet};

use crate::error::{EngineError, EngineResult};
use crate::simd::{dot_product_f32, l2_squared_f32, normalize_in_place_f32};

/// Below this slot count, exact SIMD linear scan over the contiguous `Vec<f32>` is both faster
/// than graph traversal and guarantees 100% recall.
const EXACT_SCAN_THRESHOLD: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorSimilarity {
    Cosine,
    DotProduct,
    L2Norm,
}

impl VectorSimilarity {
    pub fn from_es_str(s: &str) -> EngineResult<Self> {
        match s {
            "cosine" => Ok(VectorSimilarity::Cosine),
            "dot_product" => Ok(VectorSimilarity::DotProduct),
            "l2_norm" => Ok(VectorSimilarity::L2Norm),
            other => Err(EngineError::MapperParsing(format!(
                "unsupported dense_vector similarity [{other}]; supported values are: cosine, dot_product, l2_norm"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            VectorSimilarity::Cosine => "cosine",
            VectorSimilarity::DotProduct => "dot_product",
            VectorSimilarity::L2Norm => "l2_norm",
        }
    }

    /// Converts an internal distance (smaller = closer) into an Elasticsearch 8.x positive score
    /// (larger = better).
    #[inline]
    pub fn distance_to_score(self, dist: f32) -> f32 {
        match self {
            VectorSimilarity::Cosine => {
                // `dist = 1.0 - cos_sim`, so `cos_sim = 1.0 - dist` and ES score = `(1 + cos) / 2`.
                ((2.0 - dist) * 0.5).clamp(0.0, 1.0)
            }
            VectorSimilarity::DotProduct => {
                let dot = -dist;
                if dot > 0.0 {
                    dot + 1.0
                } else {
                    1.0 / (1.0 - dot)
                }
            }
            VectorSimilarity::L2Norm => 1.0 / (1.0 + dist.max(0.0)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VectorFieldSpec {
    pub dims: usize,
    pub similarity: VectorSimilarity,
    pub m: usize,
    pub ef_construction: usize,
}

impl VectorFieldSpec {
    pub fn new(dims: usize, similarity: VectorSimilarity) -> Self {
        Self {
            dims,
            similarity,
            m: 16,
            ef_construction: 100,
        }
    }
}

/// Min-heap candidate (closest distance popped first).
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: f32,
    slot: u32,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for BinaryHeap -> smallest distance is popped first.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

/// Max-heap candidate (farthest distance popped first, used for bounded top-ef / top-k).
#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    dist: f32,
    slot: u32,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MaxCandidate {}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

/// Contiguous SIMD HNSW + exact-scan index for a single `dense_vector` field.
pub struct VectorFieldIndex {
    pub spec: VectorFieldSpec,
    /// Flat contiguous vector storage: slot `i` lives at `vectors[i*dims .. (i+1)*dims]`.
    vectors: Vec<f32>,
    /// Maps slot index -> document `_id`.
    slot_doc_ids: Vec<String>,
    /// Tombstone flags for superseded or deleted slots.
    deleted: Vec<bool>,
    /// Active `_id` -> latest slot index.
    id_to_slot: FxHashMap<String, usize>,
    /// Active `fxhash::hash64(_id)` -> latest slot index for zero-allocation filtered kNN.
    hash_to_slot: FxHashMap<u64, usize>,
    /// Multi-layer adjacency lists: `neighbors[slot][level] = neighbor slots`.
    neighbors: Vec<Vec<Vec<u32>>>,
    entry_point: Option<u32>,
    max_level: usize,
    level_mult: f64,
    rng_state: u64,
    live_count: usize,
}

impl VectorFieldIndex {
    pub fn new(spec: VectorFieldSpec) -> Self {
        let m = spec.m.clamp(4, 64);
        let level_mult = 1.0 / (m as f64).ln();
        Self {
            spec: VectorFieldSpec { m, ..spec },
            vectors: Vec::new(),
            slot_doc_ids: Vec::new(),
            deleted: Vec::new(),
            id_to_slot: FxHashMap::default(),
            hash_to_slot: FxHashMap::default(),
            neighbors: Vec::new(),
            entry_point: None,
            max_level: 0,
            level_mult,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            live_count: 0,
        }
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    #[inline]
    fn vec_slice(&self, slot: usize) -> &[f32] {
        let start = slot * self.spec.dims;
        &self.vectors[start..start + self.spec.dims]
    }

    #[inline]
    fn distance(&self, query: &[f32], slot: usize) -> f32 {
        let v = self.vec_slice(slot);
        match self.spec.similarity {
            VectorSimilarity::Cosine => 1.0 - dot_product_f32(query, v),
            VectorSimilarity::DotProduct => -dot_product_f32(query, v),
            VectorSimilarity::L2Norm => l2_squared_f32(query, v),
        }
    }

    fn prepare_vector(&self, raw: &[f32]) -> EngineResult<Vec<f32>> {
        if raw.len() != self.spec.dims {
            return Err(EngineError::MapperParsing(format!(
                "vector dimension mismatch: expected [{}], got [{}]",
                self.spec.dims,
                raw.len()
            )));
        }
        for &x in raw {
            if !x.is_finite() {
                return Err(EngineError::MapperParsing(
                    "dense_vector values must be finite numbers".to_string(),
                ));
            }
        }
        let mut prepared = raw.to_vec();
        if self.spec.similarity == VectorSimilarity::Cosine {
            let norm = normalize_in_place_f32(&mut prepared);
            if norm == 0.0 {
                return Err(EngineError::MapperParsing(
                    "cosine dense_vector cannot be a zero vector".to_string(),
                ));
            }
        }
        Ok(prepared)
    }

    #[inline]
    fn sample_level(&mut self) -> usize {
        // Fast xorshift64* PRNG -> uniform (0, 1] -> exponential HNSW level distribution
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((bits >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        ((-u.ln()) * self.level_mult).floor().min(16.0) as usize
    }

    /// Upserts a document's vector. Supersedes any previous vector for the same `_id`.
    pub fn upsert(&mut self, doc_id: &str, raw_vec: &[f32]) -> EngineResult<()> {
        let prepared = self.prepare_vector(raw_vec)?;

        let new_slot = self.slot_doc_ids.len();
        if let Some(old_slot) = self.id_to_slot.insert(doc_id.to_string(), new_slot) {
            if !self.deleted[old_slot] {
                self.deleted[old_slot] = true;
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
        self.hash_to_slot.insert(hash64(doc_id.as_bytes()), new_slot);

        let new_slot_u32 = new_slot as u32;
        self.vectors.extend_from_slice(&prepared);
        self.slot_doc_ids.push(doc_id.to_string());
        self.deleted.push(false);
        self.live_count += 1;

        let level = self.sample_level();
        self.neighbors.push(vec![Vec::new(); level + 1]);

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_slot_u32);
            self.max_level = level;
            return Ok(());
        };

        let mut curr_dist = self.distance(&prepared, curr_ep as usize);

        // Phase 1: greedy descent from top layer down to `level + 1`.
        for lc in (level + 1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(&prepared, curr_ep, curr_dist, lc);
            curr_ep = next_ep;
            curr_dist = next_dist;
        }

        // Phase 2: beam search & bidirectional linking from `min(level, max_level)` down to 0.
        let top_connect = level.min(self.max_level);
        for lc in (0..=top_connect).rev() {
            let m_max = if lc == 0 {
                self.spec.m * 2
            } else {
                self.spec.m
            };
            let candidates =
                self.search_layer(&prepared, curr_ep, self.spec.ef_construction, lc, None);
            if let Some(best) = candidates.first() {
                curr_ep = best.slot;
            }
            let selected = self.select_neighbors_simple(&candidates, m_max);

            self.neighbors[new_slot][lc] = selected.clone();

            for &nb in &selected {
                let nb_idx = nb as usize;
                if lc >= self.neighbors[nb_idx].len() {
                    continue;
                }
                self.neighbors[nb_idx][lc].push(new_slot_u32);
                if self.neighbors[nb_idx][lc].len() > m_max {
                    // Prune neighbor's adjacency list to closest `m_max` nodes.
                    let nb_vec = self.vec_slice(nb_idx).to_vec();
                    let mut scored: Vec<(f32, u32)> = self.neighbors[nb_idx][lc]
                        .iter()
                        .map(|&n| (self.distance(&nb_vec, n as usize), n))
                        .collect();
                    scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    scored.truncate(m_max);
                    self.neighbors[nb_idx][lc] = scored.into_iter().map(|(_, n)| n).collect();
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_slot_u32);
        }

        Ok(())
    }

    /// Marks a document's vector as deleted (tombstoned).
    pub fn delete(&mut self, doc_id: &str) {
        if let Some(slot) = self.id_to_slot.remove(doc_id) {
            self.hash_to_slot.remove(&hash64(doc_id.as_bytes()));
            if !self.deleted[slot] {
                self.deleted[slot] = true;
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
    }

    /// Ultra-fast filtered kNN search using `u64` `_id` hashes collected directly from Tantivy's
    /// columnar `_id_hash` fast field (zero Zstd `_source` decompression and zero string hashing
    /// during graph traversal).
    pub fn search_with_allowed_hashes(
        &self,
        raw_query: &[f32],
        k: usize,
        num_candidates: usize,
        allowed_hashes: &[u64],
    ) -> EngineResult<Vec<(String, f32)>> {
        if k == 0 || self.live_count == 0 || allowed_hashes.is_empty() {
            return Ok(Vec::new());
        }
        let query = self.prepare_vector(raw_query)?;

        // Map allowed doc hashes -> active vector slots in O(|allowed|).
        if allowed_hashes.len() <= EXACT_SCAN_THRESHOLD {
            let mut heap: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(k + 1);
            for &h in allowed_hashes {
                let Some(&slot) = self.hash_to_slot.get(&h) else {
                    continue;
                };
                if self.deleted[slot] {
                    continue;
                }
                let dist = self.distance(&query, slot);
                if heap.len() < k {
                    heap.push(MaxCandidate {
                        dist,
                        slot: slot as u32,
                    });
                } else if let Some(&worst) = heap.peek() {
                    if dist < worst.dist {
                        heap.pop();
                        heap.push(MaxCandidate {
                            dist,
                            slot: slot as u32,
                        });
                    }
                }
            }
            let mut sorted = heap.into_vec();
            sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
            return Ok(sorted
                .into_iter()
                .map(|c| {
                    (
                        self.slot_doc_ids[c.slot as usize].clone(),
                        self.spec.similarity.distance_to_score(c.dist),
                    )
                })
                .collect());
        }

        // Build compact O(1) slot mask for HNSW beam traversal.
        let mut allowed_mask = vec![false; self.slot_doc_ids.len()];
        let mut matched_slots = Vec::with_capacity(allowed_hashes.len().min(self.live_count));
        for &h in allowed_hashes {
            if let Some(&slot) = self.hash_to_slot.get(&h) {
                if !self.deleted[slot] && !allowed_mask[slot] {
                    allowed_mask[slot] = true;
                    matched_slots.push(slot);
                }
            }
        }
        if matched_slots.is_empty() {
            return Ok(Vec::new());
        }

        if self.slot_doc_ids.len() <= EXACT_SCAN_THRESHOLD
            || matched_slots.len() <= EXACT_SCAN_THRESHOLD
        {
            return Ok(self.exact_scan_slots(&query, k, &matched_slots));
        }

        let Some(mut ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        let mut ep_dist = self.distance(&query, ep as usize);
        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(&query, ep, ep_dist, lc);
            ep = next_ep;
            ep_dist = next_dist;
        }

        let ef = num_candidates.max(k).max(16);
        let candidates = self.search_layer_masked(&query, ep, ef, 0, &allowed_mask);
        let mut results: Vec<(String, f32)> = Vec::with_capacity(k.min(candidates.len()));
        for cand in candidates {
            let slot = cand.slot as usize;
            if self.deleted[slot] || !allowed_mask[slot] {
                continue;
            }
            results.push((
                self.slot_doc_ids[slot].clone(),
                self.spec.similarity.distance_to_score(cand.dist),
            ));
            if results.len() >= k {
                break;
            }
        }

        if results.len() < k {
            return Ok(self.exact_scan_slots(&query, k, &matched_slots));
        }
        Ok(results)
    }

    fn exact_scan_slots(&self, query: &[f32], k: usize, slots: &[usize]) -> Vec<(String, f32)> {
        let mut heap: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(k + 1);
        for &slot in slots {
            let dist = self.distance(query, slot);
            if heap.len() < k {
                heap.push(MaxCandidate {
                    dist,
                    slot: slot as u32,
                });
            } else if let Some(&worst) = heap.peek() {
                if dist < worst.dist {
                    heap.pop();
                    heap.push(MaxCandidate {
                        dist,
                        slot: slot as u32,
                    });
                }
            }
        }
        let mut sorted = heap.into_vec();
        sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        sorted
            .into_iter()
            .map(|c| {
                (
                    self.slot_doc_ids[c.slot as usize].clone(),
                    self.spec.similarity.distance_to_score(c.dist),
                )
            })
            .collect()
    }

    fn search_layer_masked(
        &self,
        query: &[f32],
        entry: u32,
        ef: usize,
        level: usize,
        allowed_mask: &[bool],
    ) -> Vec<MinCandidate> {
        let mut visited: FxHashSet<u32> = FxHashSet::default();
        let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(ef + 1);

        let ep_dist = self.distance(query, entry as usize);
        visited.insert(entry);
        candidates.push(MinCandidate {
            dist: ep_dist,
            slot: entry,
        });

        if !self.deleted[entry as usize] && allowed_mask[entry as usize] {
            results.push(MaxCandidate {
                dist: ep_dist,
                slot: entry,
            });
        }

        while let Some(curr) = candidates.pop() {
            if results.len() >= ef {
                if let Some(&worst) = results.peek() {
                    if curr.dist > worst.dist {
                        break;
                    }
                }
            }

            let curr_idx = curr.slot as usize;
            if level >= self.neighbors[curr_idx].len() {
                continue;
            }
            for &nb in &self.neighbors[curr_idx][level] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.distance(query, nb as usize);
                let worst_dist = if results.len() >= ef {
                    results.peek().map_or(f32::INFINITY, |w| w.dist)
                } else {
                    f32::INFINITY
                };
                if d < worst_dist || results.len() < ef {
                    candidates.push(MinCandidate { dist: d, slot: nb });
                    if !self.deleted[nb as usize] && allowed_mask[nb as usize] {
                        results.push(MaxCandidate { dist: d, slot: nb });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<MinCandidate> = results
            .into_vec()
            .into_iter()
            .map(|c| MinCandidate {
                dist: c.dist,
                slot: c.slot,
            })
            .collect();
        out.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        out
    }

    /// Searches for the top `k` nearest documents (returning `(doc_id, es_score)` sorted by score
    /// descending). Automatically picks exact SIMD scan for small indices / small pre-filters and
    /// HNSW beam search for large indices.
    pub fn search(
        &self,
        raw_query: &[f32],
        k: usize,
        num_candidates: usize,
        allowed_ids: Option<&FxHashSet<String>>,
    ) -> EngineResult<Vec<(String, f32)>> {
        if k == 0 || self.live_count == 0 {
            return Ok(Vec::new());
        }
        let query = self.prepare_vector(raw_query)?;

        // Fast exact SIMD scan over filtered subset when pre-filter is small/selective
        if let Some(allowed) = allowed_ids {
            if allowed.is_empty() {
                return Ok(Vec::new());
            }
            if allowed.len() <= EXACT_SCAN_THRESHOLD {
                return Ok(self.exact_scan_filtered(&query, k, allowed));
            }
        }

        // Exact SIMD linear scan for small/medium indices (100% recall, zero graph overhead)
        if self.slot_doc_ids.len() <= EXACT_SCAN_THRESHOLD {
            return Ok(self.exact_scan_all(&query, k, allowed_ids));
        }

        // Large-scale HNSW search
        let Some(mut ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        let mut ep_dist = self.distance(&query, ep as usize);
        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(&query, ep, ep_dist, lc);
            ep = next_ep;
            ep_dist = next_dist;
        }

        let ef = num_candidates.max(k).max(16);
        let candidates = self.search_layer(&query, ep, ef, 0, allowed_ids);

        let mut results: Vec<(String, f32)> = Vec::with_capacity(k.min(candidates.len()));
        for cand in candidates {
            let slot = cand.slot as usize;
            if self.deleted[slot] {
                continue;
            }
            let doc_id = &self.slot_doc_ids[slot];
            if let Some(allowed) = allowed_ids {
                if !allowed.contains(doc_id) {
                    continue;
                }
            }
            results.push((doc_id.clone(), self.spec.similarity.distance_to_score(cand.dist)));
            if results.len() >= k {
                break;
            }
        }

        // If a selective filter starved HNSW below `k`, fall back to exact scan over `allowed_ids`.
        if results.len() < k {
            if let Some(allowed) = allowed_ids {
                return Ok(self.exact_scan_filtered(&query, k, allowed));
            }
        }

        Ok(results)
    }

    fn exact_scan_all(
        &self,
        query: &[f32],
        k: usize,
        allowed_ids: Option<&FxHashSet<String>>,
    ) -> Vec<(String, f32)> {
        let mut heap: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(k + 1);
        for slot in 0..self.slot_doc_ids.len() {
            if self.deleted[slot] {
                continue;
            }
            if let Some(allowed) = allowed_ids {
                if !allowed.contains(&self.slot_doc_ids[slot]) {
                    continue;
                }
            }
            let dist = self.distance(query, slot);
            if heap.len() < k {
                heap.push(MaxCandidate {
                    dist,
                    slot: slot as u32,
                });
            } else if let Some(&worst) = heap.peek() {
                if dist < worst.dist {
                    heap.pop();
                    heap.push(MaxCandidate {
                        dist,
                        slot: slot as u32,
                    });
                }
            }
        }

        let mut sorted = heap.into_vec();
        sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        sorted
            .into_iter()
            .map(|c| {
                (
                    self.slot_doc_ids[c.slot as usize].clone(),
                    self.spec.similarity.distance_to_score(c.dist),
                )
            })
            .collect()
    }

    fn exact_scan_filtered(
        &self,
        query: &[f32],
        k: usize,
        allowed_ids: &FxHashSet<String>,
    ) -> Vec<(String, f32)> {
        let mut heap: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(k + 1);
        for doc_id in allowed_ids {
            let Some(&slot) = self.id_to_slot.get(doc_id) else {
                continue;
            };
            if self.deleted[slot] {
                continue;
            }
            let dist = self.distance(query, slot);
            if heap.len() < k {
                heap.push(MaxCandidate {
                    dist,
                    slot: slot as u32,
                });
            } else if let Some(&worst) = heap.peek() {
                if dist < worst.dist {
                    heap.pop();
                    heap.push(MaxCandidate {
                        dist,
                        slot: slot as u32,
                    });
                }
            }
        }

        let mut sorted = heap.into_vec();
        sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        sorted
            .into_iter()
            .map(|c| {
                (
                    self.slot_doc_ids[c.slot as usize].clone(),
                    self.spec.similarity.distance_to_score(c.dist),
                )
            })
            .collect()
    }

    #[inline]
    fn greedy_search_layer(&self, query: &[f32], mut ep: u32, mut ep_dist: f32, level: usize) -> (u32, f32) {
        loop {
            let mut improved = false;
            let ep_idx = ep as usize;
            if level < self.neighbors[ep_idx].len() {
                for &nb in &self.neighbors[ep_idx][level] {
                    let d = self.distance(query, nb as usize);
                    if d < ep_dist {
                        ep = nb;
                        ep_dist = d;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (ep, ep_dist)
    }

    fn search_layer(
        &self,
        query: &[f32],
        entry: u32,
        ef: usize,
        level: usize,
        allowed_ids: Option<&FxHashSet<String>>,
    ) -> Vec<MinCandidate> {
        let mut visited: FxHashSet<u32> = FxHashSet::default();
        let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(ef + 1);

        let ep_dist = self.distance(query, entry as usize);
        visited.insert(entry);
        candidates.push(MinCandidate {
            dist: ep_dist,
            slot: entry,
        });

        let entry_ok = !self.deleted[entry as usize]
            && allowed_ids.map_or(true, |a| a.contains(&self.slot_doc_ids[entry as usize]));
        if entry_ok {
            results.push(MaxCandidate {
                dist: ep_dist,
                slot: entry,
            });
        }

        while let Some(curr) = candidates.pop() {
            if results.len() >= ef {
                if let Some(&worst) = results.peek() {
                    if curr.dist > worst.dist {
                        break;
                    }
                }
            }

            let curr_idx = curr.slot as usize;
            if level >= self.neighbors[curr_idx].len() {
                continue;
            }
            for &nb in &self.neighbors[curr_idx][level] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.distance(query, nb as usize);
                let worst_dist = if results.len() >= ef {
                    results.peek().map_or(f32::INFINITY, |w| w.dist)
                } else {
                    f32::INFINITY
                };
                if d < worst_dist || results.len() < ef {
                    candidates.push(MinCandidate { dist: d, slot: nb });
                    let nb_ok = !self.deleted[nb as usize]
                        && allowed_ids
                            .map_or(true, |a| a.contains(&self.slot_doc_ids[nb as usize]));
                    if nb_ok {
                        results.push(MaxCandidate { dist: d, slot: nb });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<MinCandidate> = results
            .into_vec()
            .into_iter()
            .map(|c| MinCandidate {
                dist: c.dist,
                slot: c.slot,
            })
            .collect();
        out.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        out
    }

    #[inline]
    fn select_neighbors_simple(&self, candidates: &[MinCandidate], max_m: usize) -> Vec<u32> {
        candidates.iter().take(max_m).map(|c| c.slot).collect()
    }
}

/// Per-index collection of `dense_vector` HNSW indexes (one independent `RwLock` per vector field).
pub struct VectorStore {
    fields: BTreeMap<String, RwLock<VectorFieldIndex>>,
}

impl VectorStore {
    pub fn from_specs(specs: &BTreeMap<String, VectorFieldSpec>) -> Self {
        let mut fields = BTreeMap::new();
        for (name, &spec) in specs {
            fields.insert(name.clone(), RwLock::new(VectorFieldIndex::new(spec)));
        }
        Self { fields }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    pub fn has_field(&self, field: &str) -> bool {
        self.fields.contains_key(field)
    }

    pub fn upsert_vectors(&self, doc_id: &str, vectors: &[(String, Vec<f32>)]) -> EngineResult<()> {
        for (field_name, vec_data) in vectors {
            if let Some(lock) = self.fields.get(field_name) {
                let mut guard = lock
                    .write()
                    .map_err(|_| EngineError::Internal("vector index lock poisoned".to_string()))?;
                guard.upsert(doc_id, vec_data)?;
            }
        }
        Ok(())
    }

    pub fn delete_doc(&self, doc_id: &str) {
        for lock in self.fields.values() {
            if let Ok(mut guard) = lock.write() {
                guard.delete(doc_id);
            }
        }
    }

    pub fn search_with_allowed_hashes(
        &self,
        field: &str,
        query_vector: &[f32],
        k: usize,
        num_candidates: usize,
        allowed_hashes: &[u64],
    ) -> EngineResult<Vec<(String, f32)>> {
        let lock = self.fields.get(field).ok_or_else(|| {
            EngineError::IllegalArgument(format!(
                "field [{field}] is not a mapped dense_vector field"
            ))
        })?;
        let guard = lock
            .read()
            .map_err(|_| EngineError::Internal("vector index lock poisoned".to_string()))?;
        guard.search_with_allowed_hashes(query_vector, k, num_candidates, allowed_hashes)
    }

    pub fn search(
        &self,
        field: &str,
        query_vector: &[f32],
        k: usize,
        num_candidates: usize,
        allowed_ids: Option<&FxHashSet<String>>,
    ) -> EngineResult<Vec<(String, f32)>> {
        let lock = self.fields.get(field).ok_or_else(|| {
            EngineError::IllegalArgument(format!(
                "field [{field}] is not a mapped dense_vector field"
            ))
        })?;
        let guard = lock
            .read()
            .map_err(|_| EngineError::Internal("vector index lock poisoned".to_string()))?;
        guard.search(query_vector, k, num_candidates, allowed_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_exact_and_hnsw_cosine_dot_l2() {
        let mut idx = VectorFieldIndex::new(VectorFieldSpec::new(4, VectorSimilarity::Cosine));
        idx.upsert("a", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        idx.upsert("b", &[0.0, 1.0, 0.0, 0.0]).unwrap();
        idx.upsert("c", &[0.9, 0.1, 0.0, 0.0]).unwrap();

        let res = idx.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].0, "a");
        assert!((res[0].1 - 1.0).abs() < 1e-4);
        assert_eq!(res[1].0, "c");

        // Upsert overwrites old vector cleanly
        idx.upsert("a", &[0.0, 0.0, 1.0, 0.0]).unwrap();
        let res2 = idx.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();
        assert_eq!(res2[0].0, "c");

        // Delete removes from search
        idx.delete("c");
        let res3 = idx.search(&[1.0, 0.0, 0.0, 0.0], 2, 10, None).unwrap();
        assert!(res3.iter().all(|(id, _)| id != "c"));
    }

    #[test]
    fn test_hnsw_recall_above_threshold() {
        let dims = 32;
        let n = 2500; // exceeds EXACT_SCAN_THRESHOLD so exercises HNSW graph!
        let mut idx = VectorFieldIndex::new(VectorFieldSpec::new(dims, VectorSimilarity::Cosine));

        let mut seed = 42u64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };

        let mut target_vec = Vec::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dims).map(|_| next_f()).collect();
            if i == 1234 {
                target_vec = v.clone();
            }
            idx.upsert(&format!("doc-{i}"), &v).unwrap();
        }

        let res = idx.search(&target_vec, 5, 100, None).unwrap();
        assert_eq!(res.len(), 5);
        assert_eq!(res[0].0, "doc-1234");
        assert!((res[0].1 - 1.0).abs() < 1e-3);
    }
}
