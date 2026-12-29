pub mod aggs;
pub mod query;
pub mod sort;

use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime as ChronoDateTime, Utc};
use serde_json::{Map, Value};
use tantivy::aggregation::AggregationCollector;
use tantivy::collector::{Count, TopDocs};
use tantivy::schema::Value as TantivyValue;
use tantivy::{DateTime as TantivyDateTime, DocAddress, Order, Score, TantivyDocument};

use crate::dsl::aggs::parse_and_validate_aggs;
use crate::dsl::query::{build_tantivy_query, parse_query, QueryNode};
use crate::dsl::sort::{parse_sort, MultiSortCollector, SortClause, SortOrder, SortTarget};
use crate::engine::IndexRuntime;
use crate::error::{EngineError, EngineResult};
use crate::mapping::{parse_date_value, FieldType};
use crate::models::{HitsEnvelope, SearchHit, SearchResponse, ShardsInfo, TotalHits};

#[derive(Debug, Clone)]
pub enum SourceFilter {
    All,
    None,
    Filtered {
        includes: Vec<String>,
        excludes: Vec<String>,
    },
}

impl SourceFilter {
    pub fn parse(val: Option<&Value>) -> EngineResult<Self> {
        let Some(v) = val else {
            return Ok(SourceFilter::All);
        };
        match v {
            Value::Bool(true) => Ok(SourceFilter::All),
            Value::Bool(false) => Ok(SourceFilter::None),
            Value::String(pattern) => Ok(SourceFilter::Filtered {
                includes: vec![pattern.clone()],
                excludes: vec![],
            }),
            Value::Array(arr) => {
                let mut includes = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        EngineError::QueryParsing(
                            "_source array elements must be strings".to_string(),
                        )
                    })?;
                    includes.push(s.to_string());
                }
                Ok(SourceFilter::Filtered {
                    includes,
                    excludes: vec![],
                })
            }
            Value::Object(obj) => {
                let mut includes = Vec::new();
                let mut excludes = Vec::new();
                for (k, v) in obj {
                    match k.as_str() {
                        "includes" => includes = parse_pattern_list(v, "_source.includes")?,
                        "excludes" => excludes = parse_pattern_list(v, "_source.excludes")?,
                        other => {
                            return Err(EngineError::QueryParsing(format!(
                                "_source does not support parameter [{other}]"
                            )));
                        }
                    }
                }
                Ok(SourceFilter::Filtered { includes, excludes })
            }
            _ => Err(EngineError::QueryParsing(
                "_source must be a boolean, string, array of strings, or object".to_string(),
            )),
        }
    }

    pub fn apply(&self, source: Value) -> Option<Value> {
        match self {
            SourceFilter::None => None,
            SourceFilter::All => Some(source),
            SourceFilter::Filtered { includes, excludes } => {
                Some(filter_json_value("", source, includes, excludes))
            }
        }
    }
}

fn parse_pattern_list(v: &Value, field: &str) -> EngineResult<Vec<String>> {
    match v {
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(arr) => arr
            .iter()
            .map(|item| {
                item.as_str().map(|s| s.to_string()).ok_or_else(|| {
                    EngineError::QueryParsing(format!("{field} elements must be strings"))
                })
            })
            .collect(),
        _ => Err(EngineError::QueryParsing(format!(
            "{field} must be a string or array of strings"
        ))),
    }
}

fn filter_json_value(
    prefix: &str,
    value: Value,
    includes: &[String],
    excludes: &[String],
) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if matches_any(&path, excludes) {
                    continue;
                }
                if includes.is_empty() || matches_any(&path, includes) {
                    if v.is_object() && !excludes.is_empty() {
                        let nested = filter_json_value(&path, v, &[], excludes);
                        out.insert(k, nested);
                    } else {
                        out.insert(k, v);
                    }
                } else if v.is_object() && has_descendant_include(&path, includes) {
                    let nested = filter_json_value(&path, v, includes, excludes);
                    if let Value::Object(ref nm) = nested {
                        if !nm.is_empty() {
                            out.insert(k, nested);
                        }
                    }
                }
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn matches_any(path: &str, patterns: &[String]) -> bool {
    patterns.iter().any(|p| crate::engine::wildcard_match(p, path))
}

fn has_descendant_include(prefix: &str, includes: &[String]) -> bool {
    let dot_prefix = format!("{prefix}.");
    includes.iter().any(|p| p.starts_with(&dot_prefix))
}

#[derive(Debug, Clone)]
pub struct DocValueFieldSpec {
    pub field: String,
    pub format: Option<String>,
}

#[derive(Debug)]
pub struct ParsedSearchRequest {
    pub query: QueryNode,
    pub from: usize,
    pub size: usize,
    pub sort_raw: Option<Value>,
    pub source_filter: SourceFilter,
    pub aggs_raw: Option<Value>,
    pub include_version: bool,
    pub include_seq_no: bool,
    pub docvalue_fields: Vec<DocValueFieldSpec>,
}

pub fn parse_search_request(body: Option<&Value>) -> EngineResult<ParsedSearchRequest> {
    let Some(val) = body else {
        return Ok(ParsedSearchRequest {
            query: QueryNode::MatchAll { boost: None },
            from: 0,
            size: 10,
            sort_raw: None,
            source_filter: SourceFilter::All,
            aggs_raw: None,
            include_version: false,
            include_seq_no: false,
            docvalue_fields: Vec::new(),
        });
    };

    let obj = val.as_object().ok_or_else(|| {
        EngineError::QueryParsing("search request body must be a JSON object".to_string())
    })?;

    let mut query = QueryNode::MatchAll { boost: None };
    let mut from: usize = 0;
    let mut size: usize = 10;
    let mut sort_raw: Option<Value> = None;
    let mut source_filter = SourceFilter::All;
    let mut aggs_raw: Option<Value> = None;
    let mut include_version = false;
    let mut include_seq_no = false;
    let mut docvalue_fields = Vec::new();

    for (k, v) in obj {
        match k.as_str() {
            "query" => query = parse_query(v)?,
            "from" => {
                from = v.as_u64().ok_or_else(|| {
                    EngineError::QueryParsing("[from] must be a non-negative integer".to_string())
                })? as usize;
            }
            "size" => {
                size = v.as_u64().ok_or_else(|| {
                    EngineError::QueryParsing("[size] must be a non-negative integer".to_string())
                })? as usize;
            }
            "sort" => sort_raw = Some(v.clone()),
            "_source" => source_filter = SourceFilter::parse(Some(v))?,
            "aggs" | "aggregations" => {
                if aggs_raw.is_some() {
                    return Err(EngineError::QueryParsing(
                        "search request cannot specify both [aggs] and [aggregations]".to_string(),
                    ));
                }
                aggs_raw = Some(v.clone());
            }
            "version" => {
                include_version = v.as_bool().unwrap_or(false);
            }
            "seq_no_primary_term" => {
                include_seq_no = v.as_bool().unwrap_or(false);
            }
            "docvalue_fields" => {
                if let Some(arr) = v.as_array() {
                    for item in arr {
                        match item {
                            Value::String(s) => docvalue_fields.push(DocValueFieldSpec {
                                field: s.clone(),
                                format: None,
                            }),
                            Value::Object(m) => {
                                if let Some(f) = m.get("field").and_then(|x| x.as_str()) {
                                    docvalue_fields.push(DocValueFieldSpec {
                                        field: f.to_string(),
                                        format: m
                                            .get("format")
                                            .and_then(|x| x.as_str())
                                            .map(|s| s.to_string()),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "script_fields" => {
                // Kibana Discover sends empty `"script_fields": {}`; allow empty, reject scripts.
                if let Some(m) = v.as_object() {
                    if !m.is_empty() {
                        return Err(EngineError::QueryParsing(
                            "script_fields are not supported in sam_engine".to_string(),
                        ));
                    }
                } else {
                    return Err(EngineError::QueryParsing(
                        "script_fields must be a JSON object".to_string(),
                    ));
                }
            }
            "track_total_hits"
            | "stored_fields"
            | "highlight"
            | "timeout"
            | "terminate_after"
            | "search_after"
            | "fields"
            | "track_scores"
            | "post_filter"
            | "explain" => {}
            other => {
                return Err(EngineError::QueryParsing(format!(
                    "unknown top-level search parameter [{other}]"
                )));
            }
        }
    }

    if size > 10_000 {
        return Err(EngineError::IllegalArgument(
            "size must not exceed 10000 in MVP mode".to_string(),
        ));
    }

    Ok(ParsedSearchRequest {
        query,
        from,
        size,
        sort_raw,
        source_filter,
        aggs_raw,
        include_version,
        include_seq_no,
        docvalue_fields,
    })
}

/// Executes a parsed search request against an active `IndexRuntime` using a lock-free Tantivy
/// `Searcher` snapshot.
pub fn execute_search(
    runtime: &IndexRuntime,
    req: &ParsedSearchRequest,
) -> EngineResult<SearchResponse> {
    let start = Instant::now();
    let tantivy_query = build_tantivy_query(&req.query, runtime)?;
    let sort_clauses = parse_sort(req.sort_raw.as_ref(), runtime)?;
    let aggs_req = match req.aggs_raw.as_ref() {
        Some(raw) => Some(parse_and_validate_aggs(raw, runtime)?),
        None => None,
    };

    let searcher = runtime.searcher();

    let is_default_score_sort = sort_clauses.is_empty()
        || (sort_clauses.len() == 1
            && matches!(sort_clauses[0].target, SortTarget::Score)
            && sort_clauses[0].order == SortOrder::Desc);

    let (total_hits, collected_hits, agg_json): (
        usize,
        Vec<(DocAddress, Option<Score>, Option<Vec<Value>>)>,
        Option<Value>,
    ) = if req.size == 0 {
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, agg_res) = searcher.search(&tantivy_query, &(Count, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            (count, Vec::new(), Some(val))
        } else {
            let count = searcher.search(&tantivy_query, &Count)?;
            (count, Vec::new(), None)
        }
    } else if is_default_score_sort {
        let top_docs = TopDocs::with_limit(req.size).and_offset(req.from);
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, docs, agg_res) =
                searcher.search(&tantivy_query, &(Count, top_docs, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, Some(val))
        } else {
            let (count, docs) = searcher.search(&tantivy_query, &(Count, top_docs))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, None)
        }
    } else if sort_clauses.len() == 1
        && matches!(
            &sort_clauses[0].target,
            SortTarget::FastField {
                field_type: FieldType::Long
                    | FieldType::Integer
                    | FieldType::Float
                    | FieldType::Double
                    | FieldType::Date
                    | FieldType::Boolean,
                ..
            }
        )
    {
        // Zero-allocation fast path using Tantivy's native typed columnar TopDocs collector.
        let (field_name, field_type) = match &sort_clauses[0].target {
            SortTarget::FastField { name, field_type } => (name.as_str(), *field_type),
            _ => unreachable!(),
        };
        let order = match sort_clauses[0].order {
            SortOrder::Asc => Order::Asc,
            SortOrder::Desc => Order::Desc,
        };
        let base_top = TopDocs::with_limit(req.size).and_offset(req.from);

        macro_rules! run_typed_sort {
            ($ty:ty, $to_json:expr) => {{
                let top_docs = base_top.order_by_fast_field::<$ty>(field_name, order);
                if let Some(aggs) = aggs_req {
                    let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
                    let (count, docs, agg_res) =
                        searcher.search(&tantivy_query, &(Count, top_docs, agg_collector))?;
                    let val = serde_json::to_value(&agg_res)
                        .map_err(|e| EngineError::Internal(e.to_string()))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some(vec![$to_json(v)])))
                        .collect();
                    (count, hits, Some(val))
                } else {
                    let (count, docs) = searcher.search(&tantivy_query, &(Count, top_docs))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some(vec![$to_json(v)])))
                        .collect();
                    (count, hits, None)
                }
            }};
        }

        match field_type {
            FieldType::Float | FieldType::Double => {
                run_typed_sort!(f64, |v: f64| serde_json::json!(v))
            }
            FieldType::Long | FieldType::Integer => {
                run_typed_sort!(i64, |v: i64| serde_json::json!(v))
            }
            FieldType::Date => {
                run_typed_sort!(TantivyDateTime, |dt: TantivyDateTime| serde_json::json!(
                    dt.into_timestamp_millis()
                ))
            }
            FieldType::Boolean => {
                run_typed_sort!(bool, |b: bool| serde_json::json!(b))
            }
            _ => unreachable!(),
        }
    } else {
        let include_score = sort_clauses
            .iter()
            .any(|c: &SortClause| matches!(c.target, SortTarget::Score));
        let sort_collector = MultiSortCollector::new(sort_clauses, req.size, req.from);
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, sorted_hits, agg_res) =
                searcher.search(&tantivy_query, &(Count, sort_collector, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            let hits = sorted_hits
                .into_iter()
                .map(|h| {
                    let s = if include_score { Some(h.score) } else { None };
                    let sv = Some(h.sort_values.iter().map(|v| v.to_json()).collect());
                    (h.doc_address, s, sv)
                })
                .collect();
            (count, hits, Some(val))
        } else {
            let (count, sorted_hits) =
                searcher.search(&tantivy_query, &(Count, sort_collector))?;
            let hits = sorted_hits
                .into_iter()
                .map(|h| {
                    let s = if include_score { Some(h.score) } else { None };
                    let sv = Some(h.sort_values.iter().map(|v| v.to_json()).collect());
                    (h.doc_address, s, sv)
                })
                .collect();
            (count, hits, None)
        }
    };

    let mut scores_buf = Vec::with_capacity(collected_hits.len());
    let mut hits_out = Vec::with_capacity(collected_hits.len());

    for (doc_addr, score_opt, sort_vals) in collected_hits {
        if let Some(sc) = score_opt {
            scores_buf.push(sc);
        }

        let retrieved: TantivyDocument = searcher.doc(doc_addr)?;
        let id = retrieved
            .get_first(runtime.handles.id_field)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();

        let (source_opt, fields_out) = if let Some(sf) = runtime.handles.source_field {
            if matches!(req.source_filter, SourceFilter::None) && req.docvalue_fields.is_empty() {
                (None, None)
            } else {
                let raw_source = retrieved
                    .get_first(sf)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        EngineError::Internal(format!("missing _source for doc [{id}]"))
                    })?;
                let parsed_source: Value = crate::simd::parse_json_str(raw_source)?;
                let fields = build_docvalue_fields(&parsed_source, &req.docvalue_fields);
                let src = req.source_filter.apply(parsed_source);
                (src, fields)
            }
        } else {
            (None, None)
        };

        let meta = if req.include_version || req.include_seq_no {
            runtime.doc_meta(&id)
        } else {
            None
        };
        let version_opt = if req.include_version {
            Some(meta.map(|m| m.version).unwrap_or(1))
        } else {
            None
        };
        let (seq_no_opt, primary_term_opt) = if req.include_seq_no {
            let m = meta.unwrap_or(crate::engine::DocMeta {
                version: 1,
                seq_no: 0,
                primary_term: 1,
            });
            (Some(m.seq_no), Some(m.primary_term))
        } else {
            (None, None)
        };

        hits_out.push(SearchHit {
            _index: runtime.name.clone(),
            _type: "_doc".to_string(),
            _id: id,
            _version: version_opt,
            _seq_no: seq_no_opt,
            _primary_term: primary_term_opt,
            _score: score_opt,
            _source: source_opt,
            fields: fields_out,
            sort: sort_vals,
        });
    }

    let max_score = crate::simd::max_f32(&scores_buf);

    Ok(SearchResponse {
        took: start.elapsed().as_millis() as u64,
        timed_out: false,
        _shards: ShardsInfo::single_ok(),
        hits: HitsEnvelope {
            total: TotalHits {
                value: total_hits as u64,
                relation: "eq".to_string(),
            },
            max_score,
            hits: hits_out,
        },
        aggregations: agg_json,
    })
}

/// Executes a search across multiple resolved index runtimes (for wildcard / comma-separated /
/// `_all` searches used by Kibana Discover and Index Patterns).
pub fn execute_multi_search(
    runtimes: &[Arc<IndexRuntime>],
    req: &ParsedSearchRequest,
) -> EngineResult<SearchResponse> {
    if runtimes.is_empty() {
        return Ok(SearchResponse {
            took: 0,
            timed_out: false,
            _shards: ShardsInfo {
                total: 0,
                successful: 0,
                skipped: 0,
                failed: 0,
            },
            hits: HitsEnvelope {
                total: TotalHits {
                    value: 0,
                    relation: "eq".to_string(),
                },
                max_score: None,
                hits: Vec::new(),
            },
            aggregations: None,
        });
    }
    if runtimes.len() == 1 {
        return execute_search(&runtimes[0], req);
    }

    let start = Instant::now();
    let per_index_req = ParsedSearchRequest {
        query: req.query.clone(),
        from: 0,
        size: req.from.saturating_add(req.size).min(10_000),
        sort_raw: req.sort_raw.clone(),
        source_filter: req.source_filter.clone(),
        aggs_raw: req.aggs_raw.clone(),
        include_version: req.include_version,
        include_seq_no: req.include_seq_no,
        docvalue_fields: req.docvalue_fields.clone(),
    };

    let mut total_value: u64 = 0;
    let mut max_score: Option<f32> = None;
    let mut all_hits: Vec<SearchHit> = Vec::new();
    let mut merged_aggs: Option<Value> = None;
    let mut shards_ok: u32 = 0;

    for rt in runtimes {
        if let Ok(resp) = execute_search(rt, &per_index_req) {
            shards_ok += 1;
            total_value += resp.hits.total.value;
            if let Some(ms) = resp.hits.max_score {
                max_score = Some(max_score.map_or(ms, |cur| cur.max(ms)));
            }
            all_hits.extend(resp.hits.hits);
            if merged_aggs.is_none() && resp.aggregations.is_some() {
                merged_aggs = resp.aggregations;
            }
        }
    }

    // Sort merged hits by `_score` desc if no custom sort values are present.
    if req.sort_raw.is_none() {
        all_hits.sort_by(|a, b| {
            b._score
                .unwrap_or(0.0)
                .total_cmp(&a._score.unwrap_or(0.0))
        });
    }

    let sliced = if req.from >= all_hits.len() {
        Vec::new()
    } else {
        let end = req.from.saturating_add(req.size).min(all_hits.len());
        all_hits.drain(req.from..end).collect()
    };

    Ok(SearchResponse {
        took: start.elapsed().as_millis() as u64,
        timed_out: false,
        _shards: ShardsInfo {
            total: shards_ok,
            successful: shards_ok,
            skipped: 0,
            failed: 0,
        },
        hits: HitsEnvelope {
            total: TotalHits {
                value: total_value,
                relation: "eq".to_string(),
            },
            max_score,
            hits: sliced,
        },
        aggregations: merged_aggs,
    })
}

fn build_docvalue_fields(
    source: &Value,
    specs: &[DocValueFieldSpec],
) -> Option<Map<String, Value>> {
    if specs.is_empty() {
        return None;
    }
    let mut out = Map::new();
    for spec in specs {
        if let Some(val) = lookup_dotted_value(source, &spec.field) {
            let formatted = if spec.format.as_deref() == Some("date_time") {
                if let Some(dt) = parse_date_value(val) {
                    let ms = dt.into_timestamp_millis();
                    let chrono_dt = ChronoDateTime::<Utc>::from_timestamp_millis(ms)
                        .unwrap_or_else(Utc::now);
                    Value::String(chrono_dt.to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
                } else {
                    val.clone()
                }
            } else {
                val.clone()
            };
            out.insert(spec.field.clone(), Value::Array(vec![formatted]));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn lookup_dotted_value<'a>(source: &'a Value, dotted: &str) -> Option<&'a Value> {
    let mut cur = source;
    for part in dotted.split('.') {
        cur = cur.as_object()?.get(part)?;
    }
    Some(cur)
}

/// Returns an empty search response for an index that exists but has not yet received any documents
/// (pending deferred schema). Still validates the query syntax cleanly.
pub fn empty_search_response(req: &ParsedSearchRequest) -> EngineResult<SearchResponse> {
    if !matches!(req.query, QueryNode::MatchAll { .. }) {
        return Err(EngineError::QueryParsing(
            "index has no mapping yet (no documents indexed); only match_all is valid on an unmapped empty index".to_string(),
        ));
    }

    Ok(SearchResponse {
        took: 0,
        timed_out: false,
        _shards: ShardsInfo::single_ok(),
        hits: HitsEnvelope {
            total: TotalHits {
                value: 0,
                relation: "eq".to_string(),
            },
            max_score: None,
            hits: Vec::new(),
        },
        aggregations: None,
    })
}

#[derive(Debug)]
enum FastSortVal {
    F64(f64),
    I64(i64),
    Bool(bool),
    Multi(Vec<Value>),
}

/// Zero-`Value` direct JSON search serializer for single-index compact responses.
///
/// Writes the entire Elasticsearch `_search` JSON payload straight into a pre-sized `Vec<u8>`:
/// - Formats integers via `itoa` and floats via `ryu` directly into the byte buffer.
/// - When `_source` projection is `All` and `docvalue_fields` is empty, splices Tantivy's stored
///   raw JSON bytes verbatim into `"_source":...` with ZERO JSON parsing or `serde_json::Value`
///   allocations.
/// - Streams Tantivy `AggregationResults` directly into `&mut out` via `serde_json::to_writer`
///   without building an intermediate `serde_json::Value` tree.
pub fn execute_search_compact_json(
    runtime: &IndexRuntime,
    req: &ParsedSearchRequest,
    rest_total_hits_as_int: bool,
) -> EngineResult<Vec<u8>> {
    let start = Instant::now();
    let tantivy_query = build_tantivy_query(&req.query, runtime)?;
    let sort_clauses = parse_sort(req.sort_raw.as_ref(), runtime)?;
    let aggs_req = match req.aggs_raw.as_ref() {
        Some(raw) => Some(parse_and_validate_aggs(raw, runtime)?),
        None => None,
    };

    let searcher = runtime.searcher();

    let is_default_score_sort = sort_clauses.is_empty()
        || (sort_clauses.len() == 1
            && matches!(sort_clauses[0].target, SortTarget::Score)
            && sort_clauses[0].order == SortOrder::Desc);

    let (total_hits, collected_hits, agg_res_opt): (
        usize,
        Vec<(DocAddress, Option<Score>, Option<FastSortVal>)>,
        Option<tantivy::aggregation::agg_result::AggregationResults>,
    ) = if req.size == 0 {
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, agg_res) = searcher.search(&tantivy_query, &(Count, agg_collector))?;
            (count, Vec::new(), Some(agg_res))
        } else {
            let count = searcher.search(&tantivy_query, &Count)?;
            (count, Vec::new(), None)
        }
    } else if is_default_score_sort {
        let top_docs = TopDocs::with_limit(req.size).and_offset(req.from);
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, docs, agg_res) =
                searcher.search(&tantivy_query, &(Count, top_docs, agg_collector))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, Some(agg_res))
        } else {
            let (count, docs) = searcher.search(&tantivy_query, &(Count, top_docs))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, None)
        }
    } else if sort_clauses.len() == 1
        && matches!(
            &sort_clauses[0].target,
            SortTarget::FastField {
                field_type: FieldType::Long
                    | FieldType::Integer
                    | FieldType::Float
                    | FieldType::Double
                    | FieldType::Date
                    | FieldType::Boolean,
                ..
            }
        )
    {
        let (field_name, field_type) = match &sort_clauses[0].target {
            SortTarget::FastField { name, field_type } => (name.as_str(), *field_type),
            _ => unreachable!(),
        };
        let order = match sort_clauses[0].order {
            SortOrder::Asc => Order::Asc,
            SortOrder::Desc => Order::Desc,
        };
        let base_top = TopDocs::with_limit(req.size).and_offset(req.from);

        macro_rules! run_fast_typed {
            ($ty:ty, $wrap:expr) => {{
                let top_docs = base_top.order_by_fast_field::<$ty>(field_name, order);
                if let Some(aggs) = aggs_req {
                    let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
                    let (count, docs, agg_res) =
                        searcher.search(&tantivy_query, &(Count, top_docs, agg_collector))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some($wrap(v))))
                        .collect();
                    (count, hits, Some(agg_res))
                } else {
                    let (count, docs) = searcher.search(&tantivy_query, &(Count, top_docs))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some($wrap(v))))
                        .collect();
                    (count, hits, None)
                }
            }};
        }

        match field_type {
            FieldType::Float | FieldType::Double => run_fast_typed!(f64, FastSortVal::F64),
            FieldType::Long | FieldType::Integer => run_fast_typed!(i64, FastSortVal::I64),
            FieldType::Date => run_fast_typed!(TantivyDateTime, |dt: TantivyDateTime| {
                FastSortVal::I64(dt.into_timestamp_millis())
            }),
            FieldType::Boolean => run_fast_typed!(bool, FastSortVal::Bool),
            _ => unreachable!(),
        }
    } else {
        let include_score = sort_clauses
            .iter()
            .any(|c: &SortClause| matches!(c.target, SortTarget::Score));
        let sort_collector = MultiSortCollector::new(sort_clauses, req.size, req.from);
        if let Some(aggs) = aggs_req {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, sorted_hits, agg_res) =
                searcher.search(&tantivy_query, &(Count, sort_collector, agg_collector))?;
            let hits = sorted_hits
                .into_iter()
                .map(|h| {
                    let s = if include_score { Some(h.score) } else { None };
                    let sv = Some(FastSortVal::Multi(
                        h.sort_values.iter().map(|v| v.to_json()).collect(),
                    ));
                    (h.doc_address, s, sv)
                })
                .collect();
            (count, hits, Some(agg_res))
        } else {
            let (count, sorted_hits) =
                searcher.search(&tantivy_query, &(Count, sort_collector))?;
            let hits = sorted_hits
                .into_iter()
                .map(|h| {
                    let s = if include_score { Some(h.score) } else { None };
                    let sv = Some(FastSortVal::Multi(
                        h.sort_values.iter().map(|v| v.to_json()).collect(),
                    ));
                    (h.doc_address, s, sv)
                })
                .collect();
            (count, hits, None)
        }
    };

    let mut scores_buf = Vec::with_capacity(collected_hits.len());
    for (_, sc, _) in &collected_hits {
        if let Some(s) = sc {
            scores_buf.push(*s);
        }
    }
    let max_score = crate::simd::max_f32(&scores_buf);

    let mut out = Vec::with_capacity(256 + collected_hits.len() * 256);
    let mut ibuf = itoa::Buffer::new();
    let mut fbuf = ryu::Buffer::new();

    let took = start.elapsed().as_millis() as u64;
    out.extend_from_slice(b"{\"took\":");
    out.extend_from_slice(ibuf.format(took).as_bytes());
    out.extend_from_slice(
        b",\"timed_out\":false,\"_shards\":{\"total\":1,\"successful\":1,\"skipped\":0,\"failed\":0},\"hits\":{\"total\":",
    );
    if rest_total_hits_as_int {
        out.extend_from_slice(ibuf.format(total_hits as u64).as_bytes());
    } else {
        out.extend_from_slice(b"{\"value\":");
        out.extend_from_slice(ibuf.format(total_hits as u64).as_bytes());
        out.extend_from_slice(b",\"relation\":\"eq\"}");
    }
    out.extend_from_slice(b",\"max_score\":");
    match max_score {
        Some(ms) if ms.is_finite() => out.extend_from_slice(fbuf.format(ms).as_bytes()),
        _ => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"hits\":[");

    let mut index_escaped = Vec::with_capacity(runtime.name.len() + 2);
    write_json_str(&mut index_escaped, &runtime.name);

    let fast_raw_source =
        matches!(req.source_filter, SourceFilter::All) && req.docvalue_fields.is_empty();
    let skip_source_entirely =
        matches!(req.source_filter, SourceFilter::None) && req.docvalue_fields.is_empty();

    for (idx, (doc_addr, score_opt, sort_val)) in collected_hits.into_iter().enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        let retrieved: TantivyDocument = searcher.doc(doc_addr)?;
        let id = retrieved
            .get_first(runtime.handles.id_field)
            .and_then(|v| v.as_str())
            .unwrap_or_default();

        out.extend_from_slice(b"{\"_index\":");
        out.extend_from_slice(&index_escaped);
        out.extend_from_slice(b",\"_type\":\"_doc\",\"_id\":");
        write_json_str(&mut out, id);

        if req.include_version || req.include_seq_no {
            let meta = runtime.doc_meta(id).unwrap_or(crate::engine::DocMeta {
                version: 1,
                seq_no: 0,
                primary_term: 1,
            });
            if req.include_version {
                out.extend_from_slice(b",\"_version\":");
                out.extend_from_slice(ibuf.format(meta.version).as_bytes());
            }
            if req.include_seq_no {
                out.extend_from_slice(b",\"_seq_no\":");
                out.extend_from_slice(ibuf.format(meta.seq_no).as_bytes());
                out.extend_from_slice(b",\"_primary_term\":");
                out.extend_from_slice(ibuf.format(meta.primary_term).as_bytes());
            }
        }

        out.extend_from_slice(b",\"_score\":");
        match score_opt {
            Some(sc) if sc.is_finite() => out.extend_from_slice(fbuf.format(sc).as_bytes()),
            _ => out.extend_from_slice(b"null"),
        }

        if let Some(sf) = runtime.handles.source_field {
            if !skip_source_entirely {
                if let Some(raw_source) = retrieved.get_first(sf).and_then(|v| v.as_str()) {
                    if fast_raw_source {
                        // Zero-parse, zero-allocation raw JSON splice!
                        out.extend_from_slice(b",\"_source\":");
                        out.extend_from_slice(raw_source.trim().as_bytes());
                    } else {
                        let parsed_source: Value = crate::simd::parse_json_str(raw_source)?;
                        let fields_out = build_docvalue_fields(&parsed_source, &req.docvalue_fields);
                        if let Some(src_val) = req.source_filter.apply(parsed_source) {
                            out.extend_from_slice(b",\"_source\":");
                            serde_json::to_writer(&mut out, &src_val)
                                .map_err(|e| EngineError::Internal(e.to_string()))?;
                        }
                        if let Some(fmap) = fields_out {
                            out.extend_from_slice(b",\"fields\":");
                            serde_json::to_writer(&mut out, &fmap)
                                .map_err(|e| EngineError::Internal(e.to_string()))?;
                        }
                    }
                }
            }
        }

        if let Some(sv) = sort_val {
            out.extend_from_slice(b",\"sort\":[");
            match sv {
                FastSortVal::F64(v) => {
                    if v.is_finite() {
                        out.extend_from_slice(fbuf.format(v).as_bytes());
                    } else {
                        out.extend_from_slice(b"null");
                    }
                }
                FastSortVal::I64(v) => out.extend_from_slice(ibuf.format(v).as_bytes()),
                FastSortVal::Bool(b) => {
                    out.extend_from_slice(if b { b"true" } else { b"false" });
                }
                FastSortVal::Multi(vals) => {
                    for (vi, v) in vals.iter().enumerate() {
                        if vi > 0 {
                            out.push(b',');
                        }
                        serde_json::to_writer(&mut out, v)
                            .map_err(|e| EngineError::Internal(e.to_string()))?;
                    }
                }
            }
            out.push(b']');
        }

        out.push(b'}');
    }

    out.extend_from_slice(b"]}");

    if let Some(agg_res) = agg_res_opt {
        out.extend_from_slice(b",\"aggregations\":");
        serde_json::to_writer(&mut out, &agg_res)
            .map_err(|e| EngineError::Internal(e.to_string()))?;
    }

    out.push(b'}');
    Ok(out)
}

#[inline]
pub fn write_json_str(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0x00..=0x1f => {
                if i > start {
                    out.extend_from_slice(&bytes[start..i]);
                }
                let hex = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    hex[(b >> 4) as usize],
                    hex[(b & 0x0f) as usize],
                ]);
                start = i + 1;
                continue;
            }
            _ => None,
        };
        if let Some(rep) = esc {
            if i > start {
                out.extend_from_slice(&bytes[start..i]);
            }
            out.extend_from_slice(rep);
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
    out.push(b'"');
}
