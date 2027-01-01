use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde_json::{json, Value};
use tracing::warn;

use crate::engine::cache::QueryCache;
use crate::engine::index::{IndexRuntime, ManagedIndex};
use crate::engine::storage::{IndexStorage, RamStorage};
use crate::error::{EngineError, EngineResult};
use crate::mapping::IndexMapping;
use crate::models::CreateIndexRequest;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub node_name: String,
    pub cluster_name: String,
    pub writer_memory_bytes: usize,
    pub auto_refresh_interval: Option<Duration>,
    /// Maximum number of cached search responses across all shards (`0` disables cache).
    pub query_cache_max_entries: usize,
    /// When `true` (default), uncommitted writes/deletes in the write buffer are immediately
    /// visible to `_search` and `_count` before `_refresh` / commit.
    pub searchable_write_buffer: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            node_name: "sam-node-1".to_string(),
            cluster_name: "sam-cluster".to_string(),
            writer_memory_bytes: 15_000_000,
            auto_refresh_interval: Some(Duration::from_millis(1000)),
            query_cache_max_entries: 1024,
            searchable_write_buffer: true,
        }
    }
}

pub struct Engine {
    pub config: EngineConfig,
    pub cluster_uuid: String,
    pub node_id: String,
    pub query_cache: QueryCache,
    storage: Arc<dyn IndexStorage>,
    indices: Arc<RwLock<HashMap<String, Arc<ManagedIndex>>>>,
    /// Physical shard indices owned locally in cluster mode: `(logical_index, shard_id)`.
    /// Kept isolated from `indices` so standalone mode has zero overhead and internal shards
    /// never leak into `_cat/indices` or wildcard index resolution.
    shards: Arc<RwLock<HashMap<(String, u32), Arc<ManagedIndex>>>>,
    /// alias_name -> set of concrete index names
    aliases: Arc<RwLock<BTreeMap<String, BTreeSet<String>>>>,
    /// Legacy `_template/{name}` store
    templates: Arc<RwLock<BTreeMap<String, Value>>>,
    /// Composable `_index_template/{name}` store
    index_templates: Arc<RwLock<BTreeMap<String, Value>>>,
    /// Cluster settings (`persistent` & `transient`)
    cluster_settings: Arc<RwLock<Value>>,
}

impl Engine {
    pub fn new_in_memory(config: EngineConfig) -> Arc<Self> {
        Self::with_storage(config, Arc::new(RamStorage))
    }

    pub fn with_storage(config: EngineConfig, storage: Arc<dyn IndexStorage>) -> Arc<Self> {
        let cache_max = config.query_cache_max_entries;
        Arc::new(Self {
            config,
            cluster_uuid: uuid::Uuid::new_v4().to_string(),
            node_id: uuid::Uuid::new_v4().to_string().replace('-', "")[..22].to_string(),
            query_cache: QueryCache::new(cache_max),
            storage,
            indices: Arc::new(RwLock::new(HashMap::new())),
            shards: Arc::new(RwLock::new(HashMap::new())),
            aliases: Arc::new(RwLock::new(BTreeMap::new())),
            templates: Arc::new(RwLock::new(BTreeMap::new())),
            index_templates: Arc::new(RwLock::new(BTreeMap::new())),
            cluster_settings: Arc::new(RwLock::new(json!({
                "persistent": {},
                "transient": {}
            }))),
        })
    }

    pub fn storage_mode(&self) -> &'static str {
        self.storage.mode_name()
    }

    /// Commits and reloads all dirty indices (and cluster shards). Called periodically by the `monoio` timer loop.
    pub fn refresh_dirty_indices(&self) {
        let snapshot: Vec<Arc<ManagedIndex>> = match self.indices.read() {
            Ok(map) => map.values().cloned().collect(),
            Err(_) => return,
        };
        for idx in snapshot {
            if let Ok(Some(rt)) = idx.runtime_if_ready() {
                if let Err(err) = rt.refresh_if_dirty() {
                    warn!(index = %idx.name, %err, "background auto-refresh failed");
                }
            }
        }
        let shard_snapshot: Vec<((String, u32), Arc<ManagedIndex>)> = match self.shards.read() {
            Ok(map) => map.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
            Err(_) => return,
        };
        for ((index_name, shard_id), idx) in shard_snapshot {
            if let Ok(Some(rt)) = idx.runtime_if_ready() {
                if let Err(err) = rt.refresh_if_dirty() {
                    warn!(index = %index_name, shard = shard_id, %err, "background shard auto-refresh failed");
                }
            }
        }
    }

    /// Creates or returns an existing local physical shard `(index, shard_id)` for cluster mode.
    pub fn create_or_ensure_shard(
        &self,
        index: &str,
        shard_id: u32,
        mut req: CreateIndexRequest,
    ) -> EngineResult<Arc<ManagedIndex>> {
        if let Ok(g) = self.shards.read() {
            if let Some(existing) = g.get(&(index.to_string(), shard_id)) {
                return Ok(Arc::clone(existing));
            }
        }

        self.apply_matching_templates(index, &mut req);
        let mapping_opt = IndexMapping::from_spec(req.mappings.as_ref())?;
        let dynamic = IndexMapping::dynamic_from_spec(req.mappings.as_ref())?;
        let source_enabled = IndexMapping::source_enabled_from_spec(req.mappings.as_ref());

        let mut g = self
            .shards
            .write()
            .map_err(|_| EngineError::Internal("shards registry lock poisoned".to_string()))?;
        let key = (index.to_string(), shard_id);
        if let Some(existing) = g.get(&key) {
            return Ok(Arc::clone(existing));
        }

        let managed = match mapping_opt {
            Some(mapping) => {
                let runtime = IndexRuntime::create(
                    index.to_string(),
                    mapping,
                    self.storage.as_ref(),
                    self.config.writer_memory_bytes,
                    self.config.searchable_write_buffer,
                )?;
                ManagedIndex::new_ready(runtime, req.settings)
            }
            None => ManagedIndex::new_pending(
                index.to_string(),
                dynamic,
                source_enabled,
                req.settings,
            ),
        };
        let arc = Arc::new(managed);
        g.insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    /// Looks up a local physical shard `(index, shard_id)`.
    pub fn get_shard(&self, index: &str, shard_id: u32) -> Option<Arc<ManagedIndex>> {
        self.shards
            .read()
            .ok()
            .and_then(|g| g.get(&(index.to_string(), shard_id)).cloned())
    }

    /// Returns or initializes the `IndexRuntime` for a local physical shard.
    pub fn get_or_init_shard_runtime(
        &self,
        index: &str,
        shard_id: u32,
        first_doc: &Value,
    ) -> EngineResult<Arc<IndexRuntime>> {
        let managed = self.get_shard(index, shard_id).ok_or_else(|| {
            EngineError::IndexNotFound(format!("{index}[shard {shard_id}]"))
        })?;
        managed.get_or_init_runtime(
            first_doc,
            self.storage.as_ref(),
            self.config.writer_memory_bytes,
            self.config.searchable_write_buffer,
        )
    }

    /// Deletes a single local physical shard (used after rebalance cutover).
    pub fn delete_shard(&self, index: &str, shard_id: u32) -> EngineResult<bool> {
        let mut g = self
            .shards
            .write()
            .map_err(|_| EngineError::Internal("shards registry lock poisoned".to_string()))?;
        let removed = g.remove(&(index.to_string(), shard_id)).is_some();
        if removed {
            self.query_cache.clear();
        }
        Ok(removed)
    }

    /// Deletes all local physical shards belonging to `index`.
    pub fn delete_all_shards_for_index(&self, index: &str) -> EngineResult<usize> {
        let mut g = self
            .shards
            .write()
            .map_err(|_| EngineError::Internal("shards registry lock poisoned".to_string()))?;
        let keys: Vec<(String, u32)> = g
            .keys()
            .filter(|(idx, _)| idx == index)
            .cloned()
            .collect();
        let count = keys.len();
        for k in keys {
            g.remove(&k);
        }
        if count > 0 {
            self.query_cache.clear();
        }
        Ok(count)
    }

    /// Lists all locally hosted physical shards.
    pub fn list_local_shards(&self) -> Vec<(String, u32, Arc<ManagedIndex>)> {
        self.shards
            .read()
            .map(|g| {
                g.iter()
                    .map(|((idx, s), m)| (idx.clone(), *s, Arc::clone(m)))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn create_index(&self, name: &str, mut req: CreateIndexRequest) -> EngineResult<()> {
        validate_index_name(name)?;

        // Apply matching stored `_index_template` or legacy `_template` defaults when omitted.
        self.apply_matching_templates(name, &mut req);

        let mapping_opt = IndexMapping::from_spec(req.mappings.as_ref())?;
        let dynamic = IndexMapping::dynamic_from_spec(req.mappings.as_ref())?;
        let source_enabled = IndexMapping::source_enabled_from_spec(req.mappings.as_ref());
        let initial_aliases = req.aliases.clone();
        if let Some(ref alias_map) = initial_aliases {
            for alias_name in alias_map.keys() {
                validate_index_name(alias_name)?;
                if alias_name == name {
                    return Err(EngineError::InvalidIndexName(
                        alias_name.clone(),
                        "an index exists with the same name as the alias".to_string(),
                    ));
                }
            }
        }

        {
            let mut guard = self
                .indices
                .write()
                .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
            let mut alias_guard = self
                .aliases
                .write()
                .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;

            if guard.contains_key(name) {
                return Err(EngineError::IndexAlreadyExists(name.to_string()));
            }
            if alias_guard.contains_key(name) {
                return Err(EngineError::InvalidIndexName(
                    name.to_string(),
                    "already exists as alias".to_string(),
                ));
            }
            if let Some(ref alias_map) = initial_aliases {
                for alias_name in alias_map.keys() {
                    if guard.contains_key(alias_name) {
                        return Err(EngineError::InvalidIndexName(
                            alias_name.clone(),
                            "an index exists with the same name as the alias".to_string(),
                        ));
                    }
                }
            }

            let managed = match mapping_opt {
                Some(mapping) => {
                    let runtime = IndexRuntime::create(
                        name.to_string(),
                        mapping,
                        self.storage.as_ref(),
                        self.config.writer_memory_bytes,
                        self.config.searchable_write_buffer,
                    )?;
                    ManagedIndex::new_ready(runtime, req.settings)
                }
                None => ManagedIndex::new_pending(
                    name.to_string(),
                    dynamic,
                    source_enabled,
                    req.settings,
                ),
            };

            guard.insert(name.to_string(), Arc::new(managed));
            if let Some(alias_map) = initial_aliases {
                for alias_name in alias_map.keys() {
                    alias_guard
                        .entry(alias_name.clone())
                        .or_default()
                        .insert(name.to_string());
                }
            }
        }

        Ok(())
    }

    fn apply_matching_templates(&self, index_name: &str, req: &mut CreateIndexRequest) {
        // Check composable `_index_template` first (highest priority wins), then legacy `_template`
        // (all matching legacy templates merge in ascending `order`, with request fields winning).
        let mut composable: Vec<(i64, Value)> = Vec::new();
        if let Ok(g) = self.index_templates.read() {
            for tpl in g.values() {
                let matches = tpl
                    .get("index_patterns")
                    .and_then(|v| v.as_array())
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(|p| p.as_str())
                            .any(|pat| wildcard_match(pat, index_name))
                    });
                if matches {
                    let prio = tpl.get("priority").and_then(|v| v.as_i64()).unwrap_or(0);
                    if let Some(inner) = tpl.get("template") {
                        composable.push((prio, inner.clone()));
                    }
                }
            }
        }

        let ordered_templates: Vec<Value> = if !composable.is_empty() {
            composable.sort_by_key(|(prio, _)| *prio);
            composable.pop().into_iter().map(|(_, v)| v).collect()
        } else {
            let mut legacy: Vec<(i64, Value)> = Vec::new();
            if let Ok(g) = self.templates.read() {
                for tpl in g.values() {
                    let matches = tpl
                        .get("index_patterns")
                        .and_then(|v| v.as_array())
                        .is_some_and(|arr| {
                            arr.iter()
                                .filter_map(|p| p.as_str())
                                .any(|pat| wildcard_match(pat, index_name))
                        });
                    if matches {
                        let order = tpl.get("order").and_then(|v| v.as_i64()).unwrap_or(0);
                        legacy.push((order, tpl.clone()));
                    }
                }
            }
            legacy.sort_by_key(|(order, _)| *order);
            legacy.into_iter().map(|(_, v)| v).collect()
        };

        if ordered_templates.is_empty() {
            return;
        }

        let mut merged_settings = Value::Object(serde_json::Map::new());
        let mut has_tpl_settings = false;
        let mut merged_mappings = Value::Object(serde_json::Map::new());
        let mut has_tpl_mappings = false;

        for tpl in &ordered_templates {
            if let Some(s) = tpl.get("settings") {
                crate::engine::index::merge_json_objects(&mut merged_settings, s);
                has_tpl_settings = true;
            }
            if let Some(m) = tpl.get("mappings") {
                crate::engine::index::merge_json_objects(&mut merged_mappings, m);
                has_tpl_mappings = true;
            }
        }

        if has_tpl_settings {
            if let Some(ref req_settings) = req.settings {
                crate::engine::index::merge_json_objects(&mut merged_settings, req_settings);
            }
            req.settings = Some(merged_settings);
        }

        if has_tpl_mappings {
            if let Some(ref req_mappings) = req.mappings {
                if let Ok(req_val) = serde_json::to_value(req_mappings) {
                    if let Value::Object(req_map) = req_val {
                        let filtered: serde_json::Map<String, Value> = req_map
                            .into_iter()
                            .filter(|(_, v)| !v.is_null())
                            .collect();
                        crate::engine::index::merge_json_objects(
                            &mut merged_mappings,
                            &Value::Object(filtered),
                        );
                    }
                }
            }
            if let Ok(spec) = serde_json::from_value(merged_mappings) {
                req.mappings = Some(spec);
            }
        }
    }

    pub fn delete_index(&self, name: &str) -> EngineResult<()> {
        let mut guard = self
            .indices
            .write()
            .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
        let mut alias_guard = self
            .aliases
            .write()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;

        // Resolve ONLY concrete indices (matching Elasticsearch: `DELETE /{alias}` is rejected
        // rather than silently deleting the underlying concrete index).
        let parts: Vec<&str> = name
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let mut targets: BTreeSet<String> = BTreeSet::new();
        for part in parts {
            if part == "*" || part == "_all" {
                targets.extend(guard.keys().cloned());
            } else if let Some(neg) = part.strip_prefix('-') {
                targets.retain(|idx| !wildcard_match(neg, idx));
            } else if part.contains('*') || part.contains('?') {
                for idx in guard.keys() {
                    if wildcard_match(part, idx) {
                        targets.insert(idx.clone());
                    }
                }
            } else if guard.contains_key(part) {
                targets.insert(part.to_string());
            } else if alias_guard.contains_key(part) {
                return Err(EngineError::IllegalArgument(format!(
                    "The provided expression [{part}] matches an alias, specify the corresponding concrete indices instead."
                )));
            } else {
                return Err(EngineError::IndexNotFound(part.to_string()));
            }
        }

        if targets.is_empty() {
            return Err(EngineError::IndexNotFound(name.to_string()));
        }

        for target in &targets {
            if guard.remove(target).is_some() {
                self.storage.delete_index(target)?;
            }
            for set in alias_guard.values_mut() {
                set.remove(target);
            }
        }
        alias_guard.retain(|_, set| !set.is_empty());
        self.query_cache.clear();
        Ok(())
    }

    /// Resolves a single target name (concrete index or single-target alias) to a concrete
    /// `ManagedIndex`. Rejects ambiguous multi-index aliases for write operations.
    pub fn get_write_index(&self, name: &str) -> EngineResult<Arc<ManagedIndex>> {
        {
            let guard = self
                .indices
                .read()
                .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
            if let Some(idx) = guard.get(name) {
                return Ok(Arc::clone(idx));
            }
        }

        let target_name = {
            let alias_guard = self
                .aliases
                .read()
                .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;
            if let Some(set) = alias_guard.get(name) {
                if set.len() > 1 {
                    return Err(EngineError::IllegalArgument(format!(
                        "alias [{name}] has more than one index associated with it ({:?}), can't execute a single index write",
                        set.iter().collect::<Vec<_>>()
                    )));
                }
                set.iter().next().cloned()
            } else {
                None
            }
        };

        if let Some(concrete) = target_name {
            let guard = self
                .indices
                .read()
                .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
            if let Some(idx) = guard.get(&concrete) {
                return Ok(Arc::clone(idx));
            }
        }

        Err(EngineError::IndexNotFound(name.to_string()))
    }

    /// Resolves a single target name (concrete index or alias) to all backing `ManagedIndex`es
    /// (for read point lookups like `GET /{alias}/_doc/{id}` across multi-index aliases).
    pub fn get_indices_for_lookup(&self, name: &str) -> EngineResult<Vec<Arc<ManagedIndex>>> {
        let guard = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
        if let Some(idx) = guard.get(name) {
            return Ok(vec![Arc::clone(idx)]);
        }
        let alias_guard = self
            .aliases
            .read()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;
        if let Some(set) = alias_guard.get(name) {
            let mut out = Vec::with_capacity(set.len());
            for concrete in set.iter().rev() {
                if let Some(idx) = guard.get(concrete) {
                    out.push(Arc::clone(idx));
                }
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }
        Err(EngineError::IndexNotFound(name.to_string()))
    }

    /// Resolves a single target name (concrete index or alias) to a concrete `ManagedIndex`.
    pub fn get_index(&self, name: &str) -> EngineResult<Arc<ManagedIndex>> {
        self.get_write_index(name)
    }

    /// Resolves an index pattern (exact name, alias, comma-separated list, `*`, `_all`, or wildcard
    /// glob like `.kibana*` / `products*`) into matching concrete index names.
    pub fn resolve_index_names(&self, pattern: &str) -> EngineResult<Vec<String>> {
        let guard = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
        let alias_guard = self
            .aliases
            .read()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;

        let mut matched: BTreeSet<String> = BTreeSet::new();
        let parts: Vec<&str> = pattern
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        if parts.is_empty() {
            return Ok(guard.keys().cloned().collect());
        }

        let mut exact_missing: Option<String> = None;

        for part in parts {
            if part == "*" || part == "_all" {
                for name in guard.keys() {
                    matched.insert(name.clone());
                }
                continue;
            }
            if let Some(neg) = part.strip_prefix('-') {
                matched.retain(|name| !wildcard_match(neg, name));
                if let Some(backing) = alias_guard.get(neg) {
                    for idx_name in backing {
                        matched.remove(idx_name);
                    }
                }
                continue;
            }
            if part.contains('*') || part.contains('?') {
                for name in guard.keys() {
                    if wildcard_match(part, name) {
                        matched.insert(name.clone());
                    }
                }
                for (alias_name, backing) in alias_guard.iter() {
                    if wildcard_match(part, alias_name) {
                        for idx_name in backing {
                            if guard.contains_key(idx_name) {
                                matched.insert(idx_name.clone());
                            }
                        }
                    }
                }
            } else if guard.contains_key(part) {
                matched.insert(part.to_string());
            } else if let Some(backing) = alias_guard.get(part) {
                for idx_name in backing {
                    if guard.contains_key(idx_name) {
                        matched.insert(idx_name.clone());
                    }
                }
            } else if exact_missing.is_none() {
                exact_missing = Some(part.to_string());
            }
        }

        if let Some(missing) = exact_missing {
            return Err(EngineError::IndexNotFound(missing));
        }

        Ok(matched.into_iter().collect())
    }

    pub fn resolve_indices(&self, pattern: &str) -> EngineResult<Vec<Arc<ManagedIndex>>> {
        let names = self.resolve_index_names(pattern)?;
        let guard = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            if let Some(idx) = guard.get(&name) {
                out.push(Arc::clone(idx));
            }
        }
        Ok(out)
    }

    pub fn list_all_indices(&self) -> Vec<Arc<ManagedIndex>> {
        self.indices
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn index_or_alias_exists(&self, name: &str) -> bool {
        if let Ok(guard) = self.indices.read() {
            if guard.contains_key(name) {
                return true;
            }
        }
        if let Ok(alias_guard) = self.aliases.read() {
            if alias_guard.get(name).is_some_and(|s| !s.is_empty()) {
                return true;
            }
        }
        false
    }

    pub fn get_or_init_runtime(
        &self,
        index_name: &str,
        first_doc: &Value,
    ) -> EngineResult<Arc<IndexRuntime>> {
        let managed = self.get_index(index_name)?;
        managed.get_or_init_runtime(
            first_doc,
            self.storage.as_ref(),
            self.config.writer_memory_bytes,
            self.config.searchable_write_buffer,
        )
    }

    pub fn apply_mapping_to_pending(
        &self,
        managed: &ManagedIndex,
        spec: &crate::models::MappingsSpec,
    ) -> EngineResult<Option<Arc<IndexRuntime>>> {
        managed.apply_mapping_if_pending(
            spec,
            self.storage.as_ref(),
            self.config.writer_memory_bytes,
            self.config.searchable_write_buffer,
        )
    }

    pub fn refresh_index(&self, pattern: &str) -> EngineResult<()> {
        let targets = self.resolve_indices(pattern)?;
        for managed in targets {
            if let Some(rt) = managed.runtime_if_ready()? {
                rt.refresh()?;
            }
        }
        Ok(())
    }

    pub fn refresh_all(&self) -> EngineResult<()> {
        for managed in self.list_all_indices() {
            if let Some(rt) = managed.runtime_if_ready()? {
                rt.refresh()?;
            }
        }
        Ok(())
    }

    pub fn force_merge_index(&self, pattern: &str, max_num_segments: usize) -> EngineResult<u32> {
        let targets = self.resolve_indices(pattern)?;
        let mut merged = 0u32;
        for managed in targets {
            if let Some(rt) = managed.runtime_if_ready()? {
                rt.force_merge(max_num_segments)?;
                merged += 1;
            }
        }
        Ok(merged)
    }

    pub fn force_merge_all(&self, max_num_segments: usize) -> EngineResult<u32> {
        let mut merged = 0u32;
        for managed in self.list_all_indices() {
            if let Some(rt) = managed.runtime_if_ready()? {
                rt.force_merge(max_num_segments)?;
                merged += 1;
            }
        }
        Ok(merged)
    }

    // --- Alias Management ---

    pub fn add_alias(&self, index_pattern: &str, alias: &str) -> EngineResult<()> {
        validate_index_name(alias)?;
        let targets = self.resolve_index_names(index_pattern)?;
        if targets.is_empty() {
            return Err(EngineError::IndexNotFound(index_pattern.to_string()));
        }
        let idx_guard = self
            .indices
            .read()
            .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?;
        if idx_guard.contains_key(alias) {
            return Err(EngineError::InvalidIndexName(
                alias.to_string(),
                "an index exists with the same name as the alias".to_string(),
            ));
        }
        let mut guard = self
            .aliases
            .write()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;
        let entry = guard.entry(alias.to_string()).or_default();
        for t in targets {
            entry.insert(t);
        }
        Ok(())
    }

    pub fn remove_alias(&self, index_pattern: &str, alias: &str) -> EngineResult<()> {
        let targets = self.resolve_index_names(index_pattern).unwrap_or_default();
        let mut guard = self
            .aliases
            .write()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;
        if let Some(set) = guard.get_mut(alias) {
            for t in &targets {
                set.remove(t);
            }
            if set.is_empty() {
                guard.remove(alias);
            }
        }
        Ok(())
    }

    pub fn aliases_for_index(&self, index_name: &str) -> Vec<String> {
        let Ok(guard) = self.aliases.read() else {
            return Vec::new();
        };
        guard
            .iter()
            .filter_map(|(alias, indices)| {
                if indices.contains(index_name) {
                    Some(alias.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn get_aliases_matching(
        &self,
        index_pattern: Option<&str>,
        alias_pattern: Option<&str>,
    ) -> EngineResult<BTreeMap<String, Vec<String>>> {
        let indices: Vec<String> = match index_pattern {
            Some(pat) => self.resolve_index_names(pat)?,
            None => self
                .indices
                .read()
                .map_err(|_| EngineError::Internal("index registry lock poisoned".to_string()))?
                .keys()
                .cloned()
                .collect(),
        };

        let alias_guard = self
            .aliases
            .read()
            .map_err(|_| EngineError::Internal("aliases lock poisoned".to_string()))?;

        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for idx_name in indices {
            let matched_aliases: Vec<String> = alias_guard
                .iter()
                .filter_map(|(a_name, backing)| {
                    if !backing.contains(&idx_name) {
                        return None;
                    }
                    if let Some(ap) = alias_pattern {
                        if ap != "*" && !wildcard_match(ap, a_name) {
                            return None;
                        }
                    }
                    Some(a_name.clone())
                })
                .collect();

            if alias_pattern.is_none() || !matched_aliases.is_empty() {
                out.insert(idx_name, matched_aliases);
            }
        }
        Ok(out)
    }

    // --- Templates & Cluster Settings ---

    pub fn put_template(&self, name: &str, body: Value) {
        if let Ok(mut g) = self.templates.write() {
            g.insert(name.to_string(), body);
        }
    }

    pub fn get_template(&self, name: Option<&str>) -> BTreeMap<String, Value> {
        let Ok(g) = self.templates.read() else {
            return BTreeMap::new();
        };
        match name {
            None | Some("*") => g.clone(),
            Some(pat) => g
                .iter()
                .filter(|(k, _)| wildcard_match(pat, k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }

    pub fn delete_template(&self, name: &str) -> bool {
        self.templates
            .write()
            .ok()
            .and_then(|mut g| g.remove(name))
            .is_some()
    }

    pub fn put_index_template(&self, name: &str, body: Value) {
        if let Ok(mut g) = self.index_templates.write() {
            g.insert(name.to_string(), body);
        }
    }

    pub fn get_index_templates(&self, name: Option<&str>) -> Vec<Value> {
        let Ok(g) = self.index_templates.read() else {
            return Vec::new();
        };
        g.iter()
            .filter(|(k, _)| match name {
                None | Some("*") => true,
                Some(pat) => wildcard_match(pat, k),
            })
            .map(|(k, v)| json!({ "name": k, "index_template": v }))
            .collect()
    }

    pub fn delete_index_template(&self, name: &str) -> bool {
        self.index_templates
            .write()
            .ok()
            .and_then(|mut g| g.remove(name))
            .is_some()
    }

    pub fn get_cluster_settings(&self) -> Value {
        self.cluster_settings
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| json!({ "persistent": {}, "transient": {} }))
    }

    pub fn update_cluster_settings(&self, body: &Value) -> Value {
        if let Ok(mut g) = self.cluster_settings.write() {
            for section in ["persistent", "transient"] {
                if let Some(src) = body.get(section).and_then(|v| v.as_object()) {
                    if let Some(dst) = g.get_mut(section).and_then(|v| v.as_object_mut()) {
                        for (k, v) in src {
                            if v.is_null() {
                                dst.remove(k);
                            } else {
                                dst.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
            return json!({
                "acknowledged": true,
                "persistent": body.get("persistent").cloned().unwrap_or_else(|| json!({})),
                "transient": body.get("transient").cloned().unwrap_or_else(|| json!({}))
            });
        }
        json!({ "acknowledged": true, "persistent": {}, "transient": {} })
    }
}

pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx: usize = 0;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn validate_index_name(name: &str) -> EngineResult<()> {
    if name.is_empty() {
        return Err(EngineError::InvalidIndexName(
            name.to_string(),
            "index name must not be empty".to_string(),
        ));
    }
    if name.len() > 255 {
        return Err(EngineError::InvalidIndexName(
            name.to_string(),
            "index name must not exceed 255 bytes".to_string(),
        ));
    }
    if name == "." || name == ".." {
        return Err(EngineError::InvalidIndexName(
            name.to_string(),
            "index name must not be '.' or '..'".to_string(),
        ));
    }
    if name.starts_with('_') || name.starts_with('-') || name.starts_with('+') {
        return Err(EngineError::InvalidIndexName(
            name.to_string(),
            "index name must not start with '_', '-', or '+'".to_string(),
        ));
    }
    if crate::simd::has_invalid_index_name_bytes(name.as_bytes())
        || name
            .bytes()
            .any(|b| b == b'#' || b == b':' || b == 0x7f)
        || name.chars().any(|c| c.is_uppercase() || c.is_whitespace())
    {
        return Err(EngineError::InvalidIndexName(
            name.to_string(),
            "index name must be lowercase and contain no invalid characters".to_string(),
        ));
    }
    Ok(())
}
