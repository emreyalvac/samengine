pub mod aggs;
pub mod buffer;
pub mod query;
pub mod sort;

use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime as ChronoDateTime, Utc};
use fxhash::{FxHashMap, FxHashSet};
use serde_json::{Map, Value};
use tantivy::aggregation::AggregationCollector;
use tantivy::collector::{Collector, Count, DocSetCollector, SegmentCollector, TopDocs};
use tantivy::query::{BooleanQuery, EmptyQuery, Occur, Query, TermQuery, TermSetQuery};
use tantivy::schema::{IndexRecordOption, Value as TantivyValue};
use tantivy::{
    DateTime as TantivyDateTime, DocAddress, DocId, Order, Score, SegmentOrdinal, SegmentReader,
    TantivyDocument, Term,
};

use crate::dsl::aggs::parse_and_validate_aggs;
use crate::dsl::buffer::{
    collect_field_values, eval_query_on_doc, extract_sort_values, merge_aggs_with_buffer,
    merge_multi_index_aggs, rewrite_avg_to_stats,
};
use crate::dsl::query::{build_tantivy_query, parse_query, QueryNode};
use crate::dsl::sort::{
    compare_sort_json_values, parse_sort, parse_sort_orders_only, MissingOrder, MultiSortCollector,
    SortClause, SortMode, SortOrder, SortTarget, SortValue,
};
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
                    if !excludes.is_empty() && (v.is_object() || v.is_array()) {
                        let nested = filter_json_value(&path, v, &[], excludes);
                        out.insert(k, nested);
                    } else {
                        out.insert(k, v);
                    }
                } else if (v.is_object() || v.is_array()) && has_descendant_include(&path, includes)
                {
                    let nested = filter_json_value(&path, v, includes, excludes);
                    let keep = match &nested {
                        Value::Object(nm) => !nm.is_empty(),
                        Value::Array(arr) => !arr.is_empty(),
                        _ => false,
                    };
                    if keep {
                        out.insert(k, nested);
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Object(_) | Value::Array(_) => {
                        let filtered = filter_json_value(prefix, item, includes, excludes);
                        let keep = match &filtered {
                            Value::Object(m) => !m.is_empty() || includes.is_empty(),
                            Value::Array(a) => !a.is_empty() || includes.is_empty(),
                            _ => true,
                        };
                        if keep {
                            out.push(filtered);
                        }
                    }
                    other => {
                        if includes.is_empty() || matches_any(prefix, includes) {
                            out.push(other);
                        }
                    }
                }
            }
            Value::Array(out)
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

#[derive(Debug, Clone)]
pub struct KnnSpec {
    pub field: String,
    pub query_vector: Vec<f32>,
    pub k: usize,
    pub num_candidates: usize,
    pub boost: f32,
    pub filter: Option<QueryNode>,
}

#[derive(Debug, Clone, Copy)]
pub struct RrfSpec {
    pub window_size: usize,
    pub rank_constant: usize,
}

#[derive(Debug)]
pub struct ParsedSearchRequest {
    pub query: QueryNode,
    pub has_explicit_query: bool,
    pub post_filter: Option<QueryNode>,
    pub knn: Vec<KnnSpec>,
    pub rrf: Option<RrfSpec>,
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
            has_explicit_query: false,
            post_filter: None,
            knn: Vec::new(),
            rrf: None,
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
    let mut has_explicit_query = false;
    let mut post_filter: Option<QueryNode> = None;
    let mut knn_raw: Option<&Value> = None;
    let mut rrf: Option<RrfSpec> = None;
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
            "query" => {
                query = parse_query(v)?;
                has_explicit_query = true;
            }
            "post_filter" => {
                post_filter = Some(parse_query(v)?);
            }
            "knn" => {
                knn_raw = Some(v);
            }
            "rank" => {
                rrf = Some(parse_rank_spec(v)?);
            }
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
            "search_after" => {
                return Err(EngineError::QueryParsing(
                    "search_after is not supported in sam_engine".to_string(),
                ));
            }
            "track_total_hits"
            | "stored_fields"
            | "highlight"
            | "timeout"
            | "terminate_after"
            | "fields"
            | "track_scores"
            | "explain" => {}
            other => {
                return Err(EngineError::QueryParsing(format!(
                    "unknown top-level search parameter [{other}]"
                )));
            }
        }
    }

    if size > 10_000 || from.saturating_add(size) > 10_000 {
        return Err(EngineError::IllegalArgument(
            "result window [from + size] must not exceed 10000".to_string(),
        ));
    }

    let knn = match knn_raw {
        Some(v) => parse_knn_specs(v, size)?,
        None => Vec::new(),
    };

    Ok(ParsedSearchRequest {
        query,
        has_explicit_query,
        post_filter,
        knn,
        rrf,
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

fn parse_rank_spec(val: &Value) -> EngineResult<RrfSpec> {
    let obj = val.as_object().ok_or_else(|| {
        EngineError::QueryParsing("[rank] must be a JSON object".to_string())
    })?;
    let rrf_val = obj.get("rrf").ok_or_else(|| {
        EngineError::QueryParsing("only [rank.rrf] is supported".to_string())
    })?;
    let rrf_obj = rrf_val.as_object().ok_or_else(|| {
        EngineError::QueryParsing("[rank.rrf] must be a JSON object".to_string())
    })?;
    let window_size = rrf_obj
        .get("window_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(100) as usize;
    let rank_constant = rrf_obj
        .get("rank_constant")
        .and_then(|v| v.as_u64())
        .unwrap_or(60) as usize;
    if window_size == 0 || window_size > 10_000 {
        return Err(EngineError::IllegalArgument(
            "rank.rrf.window_size must be between 1 and 10000".to_string(),
        ));
    }
    if rank_constant == 0 {
        return Err(EngineError::IllegalArgument(
            "rank.rrf.rank_constant must be >= 1".to_string(),
        ));
    }
    Ok(RrfSpec {
        window_size,
        rank_constant,
    })
}

fn parse_knn_specs(val: &Value, default_size: usize) -> EngineResult<Vec<KnnSpec>> {
    match val {
        Value::Object(_) => Ok(vec![parse_single_knn(val, default_size)?]),
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(EngineError::QueryParsing(
                    "[knn] array must not be empty".to_string(),
                ));
            }
            arr.iter()
                .map(|item| parse_single_knn(item, default_size))
                .collect()
        }
        _ => Err(EngineError::QueryParsing(
            "[knn] must be a JSON object or array of objects".to_string(),
        )),
    }
}

fn parse_single_knn(val: &Value, default_size: usize) -> EngineResult<KnnSpec> {
    let obj = val.as_object().ok_or_else(|| {
        EngineError::QueryParsing("each [knn] entry must be a JSON object".to_string())
    })?;

    let field = obj
        .get("field")
        .and_then(|v| v.as_str())
        .ok_or_else(|| EngineError::QueryParsing("[knn] requires string [field]".to_string()))?
        .to_string();

    let qv_arr = obj
        .get("query_vector")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            EngineError::QueryParsing("[knn] requires array [query_vector]".to_string())
        })?;
    if qv_arr.is_empty() {
        return Err(EngineError::QueryParsing(
            "[knn.query_vector] must not be empty".to_string(),
        ));
    }
    let mut query_vector = Vec::with_capacity(qv_arr.len());
    for item in qv_arr {
        let f = item.as_f64().ok_or_else(|| {
            EngineError::QueryParsing("[knn.query_vector] elements must be numbers".to_string())
        })? as f32;
        if !f.is_finite() {
            return Err(EngineError::QueryParsing(
                "[knn.query_vector] elements must be finite".to_string(),
            ));
        }
        query_vector.push(f);
    }

    let k = match obj.get("k") {
        Some(v) => v.as_u64().ok_or_else(|| {
            EngineError::QueryParsing("[knn.k] must be a positive integer".to_string())
        })? as usize,
        None => default_size.max(1),
    };
    if k == 0 || k > 10_000 {
        return Err(EngineError::IllegalArgument(
            "[knn.k] must be between 1 and 10000".to_string(),
        ));
    }

    let num_candidates = match obj.get("num_candidates") {
        Some(v) => v.as_u64().ok_or_else(|| {
            EngineError::QueryParsing("[knn.num_candidates] must be a positive integer".to_string())
        })? as usize,
        None => (k * 4).max(100),
    };
    if num_candidates < k {
        return Err(EngineError::IllegalArgument(format!(
            "[knn.num_candidates] ({num_candidates}) must be >= [knn.k] ({k})"
        )));
    }

    let boost = match obj.get("boost") {
        Some(v) => {
            let b = v.as_f64().ok_or_else(|| {
                EngineError::QueryParsing("[knn.boost] must be a number".to_string())
            })? as f32;
            if !b.is_finite() || b < 0.0 {
                return Err(EngineError::IllegalArgument(
                    "[knn.boost] must be a non-negative finite number".to_string(),
                ));
            }
            b
        }
        None => 1.0,
    };

    let filter = match obj.get("filter") {
        None => None,
        Some(Value::Object(_)) => Some(parse_query(obj.get("filter").unwrap())?),
        Some(Value::Array(arr)) => {
            let mut clauses = Vec::with_capacity(arr.len());
            for item in arr {
                clauses.push(parse_query(item)?);
            }
            Some(QueryNode::Bool {
                must: Vec::new(),
                filter: clauses,
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: None,
            })
        }
        Some(_) => {
            return Err(EngineError::QueryParsing(
                "[knn.filter] must be a query object or array of query objects".to_string(),
            ));
        }
    };

    Ok(KnnSpec {
        field,
        query_vector,
        k,
        num_candidates,
        boost,
        filter,
    })
}

/// Returns `true` only when every segment in `searcher` has a `Cardinality::Full` column for the
/// single-column numeric/date/bool fast field (so Tantivy's zero-alloc `TopDocs::order_by_fast_field`
/// cannot distort or drop documents with missing values).
fn can_use_fast_field_top_docs<'a>(
    searcher: &tantivy::Searcher,
    clause: &'a SortClause,
) -> Option<(&'a str, FieldType, Order)> {
    if clause.missing != MissingOrder::Last {
        return None;
    }
    let SortTarget::FastField { name, field_type } = &clause.target else {
        return None;
    };
    if !matches!(
        field_type,
        FieldType::Long
            | FieldType::Integer
            | FieldType::Float
            | FieldType::Double
            | FieldType::Date
            | FieldType::Boolean
    ) {
        return None;
    }
    let segs = searcher.segment_readers();
    if segs.is_empty() {
        return None;
    }
    for seg in segs {
        let ff = seg.fast_fields();
        let is_full = match field_type {
            FieldType::Long | FieldType::Integer => ff
                .i64(name)
                .ok()
                .is_some_and(|c| c.index.get_cardinality() == tantivy::columnar::Cardinality::Full),
            FieldType::Float | FieldType::Double => ff
                .f64(name)
                .ok()
                .is_some_and(|c| c.index.get_cardinality() == tantivy::columnar::Cardinality::Full),
            FieldType::Date => ff
                .date(name)
                .ok()
                .is_some_and(|c| c.index.get_cardinality() == tantivy::columnar::Cardinality::Full),
            FieldType::Boolean => ff
                .bool(name)
                .ok()
                .is_some_and(|c| c.index.get_cardinality() == tantivy::columnar::Cardinality::Full),
            _ => false,
        };
        if !is_full {
            return None;
        }
    }
    let order = match clause.order {
        SortOrder::Asc => Order::Asc,
        SortOrder::Desc => Order::Desc,
    };
    Some((name.as_str(), *field_type, order))
}

/// Executes a parsed search request against an active `IndexRuntime` using a lock-free Tantivy
/// `Searcher` snapshot (and SIMD HNSW `VectorStore` for `knn` / hybrid RRF search).
pub fn execute_search(
    runtime: &IndexRuntime,
    req: &ParsedSearchRequest,
) -> EngineResult<SearchResponse> {
    if !req.knn.is_empty() {
        return execute_knn_or_hybrid_search(runtime, req);
    }
    if runtime.has_searchable_buffer() {
        return execute_search_with_write_buffer(runtime, req);
    }
    let start = Instant::now();
    let tantivy_query = build_tantivy_query(&req.query, runtime)?;
    let sort_clauses = parse_sort(req.sort_raw.as_ref(), runtime)?;
    let aggs_req = match req.aggs_raw.as_ref() {
        Some(raw) => Some(parse_and_validate_aggs(raw, runtime)?),
        None => None,
    };

    let searcher = runtime.searcher();

    // When `post_filter` is present, run aggregations on `tantivy_query` and hits on `query AND post_filter`.
    let (hits_query, precomputed_aggs): (Box<dyn Query>, Option<Value>) =
        if let Some(ref pf) = req.post_filter {
            let agg_val = if let Some(aggs) = aggs_req.clone() {
                let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
                let agg_res = searcher.search(&tantivy_query, &agg_collector)?;
                Some(
                    serde_json::to_value(&agg_res)
                        .map_err(|e| EngineError::Internal(e.to_string()))?,
                )
            } else {
                None
            };
            let pf_q = build_tantivy_query(pf, runtime)?;
            let combined: Box<dyn Query> = Box::new(BooleanQuery::new(vec![
                (Occur::Must, tantivy_query),
                (
                    Occur::Must,
                    Box::new(tantivy::query::ConstScoreQuery::new(pf_q, 0.0)),
                ),
            ]));
            (combined, agg_val)
        } else {
            (tantivy_query, None)
        };
    let aggs_for_hits = if req.post_filter.is_some() {
        None
    } else {
        aggs_req
    };

    let is_default_score_sort = sort_clauses.is_empty()
        || (sort_clauses.len() == 1
            && matches!(sort_clauses[0].target, SortTarget::Score)
            && sort_clauses[0].order == SortOrder::Desc);

    let (total_hits, collected_hits, agg_json): (
        usize,
        Vec<(DocAddress, Option<Score>, Option<Vec<Value>>)>,
        Option<Value>,
    ) = if req.size == 0 {
        if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, agg_res) = searcher.search(&hits_query, &(Count, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            (count, Vec::new(), Some(val))
        } else {
            let count = searcher.search(&hits_query, &Count)?;
            (count, Vec::new(), precomputed_aggs)
        }
    } else if is_default_score_sort {
        let top_docs = TopDocs::with_limit(req.size).and_offset(req.from);
        if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, docs, agg_res) =
                searcher.search(&hits_query, &(Count, top_docs, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, Some(val))
        } else {
            let (count, docs) = searcher.search(&hits_query, &(Count, top_docs))?;
            let hits = docs
                .into_iter()
                .map(|(score, addr)| (addr, Some(score), None))
                .collect();
            (count, hits, precomputed_aggs)
        }
    } else if sort_clauses.len() == 1
        && can_use_fast_field_top_docs(&searcher, &sort_clauses[0]).is_some()
    {
        // Zero-allocation fast path when every segment column is `Cardinality::Full`.
        let (field_name, field_type, order) =
            can_use_fast_field_top_docs(&searcher, &sort_clauses[0]).unwrap();
        let base_top = TopDocs::with_limit(req.size).and_offset(req.from);

        macro_rules! run_typed_sort {
            ($ty:ty, $to_json:expr) => {{
                let top_docs = base_top.order_by_fast_field::<$ty>(field_name, order);
                if let Some(aggs) = aggs_for_hits {
                    let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
                    let (count, docs, agg_res) =
                        searcher.search(&hits_query, &(Count, top_docs, agg_collector))?;
                    let val = serde_json::to_value(&agg_res)
                        .map_err(|e| EngineError::Internal(e.to_string()))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some(vec![$to_json(v)])))
                        .collect();
                    (count, hits, Some(val))
                } else {
                    let (count, docs) = searcher.search(&hits_query, &(Count, top_docs))?;
                    let hits = docs
                        .into_iter()
                        .map(|(v, addr)| (addr, None, Some(vec![$to_json(v)])))
                        .collect();
                    (count, hits, precomputed_aggs)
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
        if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (count, sorted_hits, agg_res) =
                searcher.search(&hits_query, &(Count, sort_collector, agg_collector))?;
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
                searcher.search(&hits_query, &(Count, sort_collector))?;
            let hits = sorted_hits
                .into_iter()
                .map(|h| {
                    let s = if include_score { Some(h.score) } else { None };
                    let sv = Some(h.sort_values.iter().map(|v| v.to_json()).collect());
                    (h.doc_address, s, sv)
                })
                .collect();
            (count, hits, precomputed_aggs)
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
                let fields = build_docvalue_fields_for_doc(
                    Some(&searcher),
                    Some(doc_addr),
                    Some(&parsed_source),
                    runtime,
                    &req.docvalue_fields,
                );
                let src = req.source_filter.apply(parsed_source);
                (src, fields)
            }
        } else {
            let fields = build_docvalue_fields_for_doc(
                Some(&searcher),
                Some(doc_addr),
                None,
                runtime,
                &req.docvalue_fields,
            );
            (None, fields)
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
/// `_all` searches used by Kibana Discover and Index Patterns), merging sorted hits and
/// aggregations across ALL matched indices.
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
    // Rewrite `avg` -> `stats` for per-index execution so cross-index average merging is exact.
    let rewritten_aggs = req.aggs_raw.as_ref().map(rewrite_avg_to_stats);
    let per_index_req = ParsedSearchRequest {
        query: req.query.clone(),
        has_explicit_query: req.has_explicit_query,
        post_filter: req.post_filter.clone(),
        knn: req.knn.clone(),
        rrf: req.rrf,
        from: 0,
        size: req.from.saturating_add(req.size),
        sort_raw: req.sort_raw.clone(),
        source_filter: req.source_filter.clone(),
        aggs_raw: rewritten_aggs,
        include_version: req.include_version,
        include_seq_no: req.include_seq_no,
        docvalue_fields: req.docvalue_fields.clone(),
    };

    let mut total_value: u64 = 0;
    let mut max_score: Option<f32> = None;
    let mut all_hits: Vec<SearchHit> = Vec::new();
    let mut per_index_aggs: Vec<Value> = Vec::new();
    let mut shards_ok: u32 = 0;
    let mut first_err: Option<EngineError> = None;

    for rt in runtimes {
        match execute_search(rt, &per_index_req) {
            Ok(resp) => {
                shards_ok += 1;
                total_value += resp.hits.total.value;
                if let Some(ms) = resp.hits.max_score {
                    max_score = Some(max_score.map_or(ms, |cur| cur.max(ms)));
                }
                all_hits.extend(resp.hits.hits);
                if let Some(aggs) = resp.aggregations {
                    per_index_aggs.push(aggs);
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    if shards_ok == 0 {
        if let Some(err) = first_err {
            return Err(err);
        }
    }

    // Sort merged hits across indices using actual `sort` values if present, else `_score` desc.
    // Note: explicit `sort: ["_score"]` / `[{"_score": "desc"}]` uses the default score fast path
    // with `hit.sort == None`, so checking `has_sort_values` preserves `_score` ordering!
    let has_sort_values = all_hits.iter().any(|h| h.sort.is_some());
    if has_sort_values {
        if let Some(ref sort_raw) = req.sort_raw {
            let sort_specs = parse_sort_orders_only(sort_raw);
            if !sort_specs.is_empty() {
                all_hits.sort_by(|a, b| {
                    let sa = a.sort.as_deref().unwrap_or(&[]);
                    let sb = b.sort.as_deref().unwrap_or(&[]);
                    for (idx, &(ord, missing)) in sort_specs.iter().enumerate() {
                        let cmp =
                            compare_sort_json_values(sa.get(idx), sb.get(idx), ord, missing);
                        if cmp != std::cmp::Ordering::Equal {
                            return cmp;
                        }
                    }
                    a._index.cmp(&b._index).then_with(|| a._id.cmp(&b._id))
                });
            }
        }
    } else {
        all_hits.sort_by(|a, b| {
            b._score
                .unwrap_or(0.0)
                .total_cmp(&a._score.unwrap_or(0.0))
                .then_with(|| a._index.cmp(&b._index))
                .then_with(|| a._id.cmp(&b._id))
        });
    }

    let sliced = if req.from >= all_hits.len() {
        Vec::new()
    } else {
        let end = req.from.saturating_add(req.size).min(all_hits.len());
        all_hits.drain(req.from..end).collect()
    };

    let merged_aggs = match req.aggs_raw.as_ref() {
        Some(spec) if !per_index_aggs.is_empty() => merge_multi_index_aggs(spec, &per_index_aggs),
        _ => None,
    };

    let failed = (runtimes.len() as u32).saturating_sub(shards_ok);
    Ok(SearchResponse {
        took: start.elapsed().as_millis() as u64,
        timed_out: false,
        _shards: ShardsInfo {
            total: runtimes.len() as u32,
            successful: shards_ok,
            skipped: 0,
            failed,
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

fn format_docvalue(val: &Value, format: Option<&str>) -> Value {
    if format == Some("date_time") {
        if let Some(dt) = parse_date_value(val) {
            let ms = dt.into_timestamp_millis();
            let chrono_dt =
                ChronoDateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_else(Utc::now);
            return Value::String(chrono_dt.to_rfc3339_opts(chrono::SecondsFormat::Millis, true));
        }
    }
    val.clone()
}

fn read_fast_field_docvalues(
    searcher: &tantivy::Searcher,
    doc_addr: DocAddress,
    field: &str,
    ftype: FieldType,
    format: Option<&str>,
) -> Vec<Value> {
    let seg = searcher.segment_reader(doc_addr.segment_ord);
    let ff = seg.fast_fields();
    let doc = doc_addr.doc_id;
    let mut out = Vec::new();
    match ftype {
        FieldType::Long | FieldType::Integer => {
            if let Ok(col) = ff.i64(field) {
                for v in col.values_for_doc(doc) {
                    out.push(serde_json::json!(v));
                }
            }
        }
        FieldType::Float | FieldType::Double => {
            if let Ok(col) = ff.f64(field) {
                for v in col.values_for_doc(doc) {
                    out.push(serde_json::json!(v));
                }
            }
        }
        FieldType::Boolean => {
            if let Ok(col) = ff.bool(field) {
                for v in col.values_for_doc(doc) {
                    out.push(serde_json::json!(v));
                }
            }
        }
        FieldType::Date => {
            if let Ok(col) = ff.date(field) {
                for dt in col.values_for_doc(doc) {
                    let ms = dt.into_timestamp_millis();
                    if format == Some("date_time") {
                        let chrono_dt = ChronoDateTime::<Utc>::from_timestamp_millis(ms)
                            .unwrap_or_else(Utc::now);
                        out.push(Value::String(
                            chrono_dt.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
                        ));
                    } else {
                        out.push(serde_json::json!(ms));
                    }
                }
            }
        }
        FieldType::Keyword => {
            if let Ok(Some(col)) = ff.str(field) {
                for ord in col.term_ords(doc) {
                    let mut buf = String::new();
                    if col.ord_to_str(ord, &mut buf).is_ok() {
                        out.push(Value::String(buf));
                    }
                }
            }
        }
        FieldType::Text => {}
    }
    out
}

fn build_docvalue_fields_for_doc(
    searcher: Option<&tantivy::Searcher>,
    doc_addr: Option<DocAddress>,
    source: Option<&Value>,
    runtime: &IndexRuntime,
    specs: &[DocValueFieldSpec],
) -> Option<Map<String, Value>> {
    if specs.is_empty() {
        return None;
    }
    let mut out = Map::new();
    for spec in specs {
        let mut values: Vec<Value> = Vec::new();
        if let (Some(s), Some(addr), Some(ft)) =
            (searcher, doc_addr, runtime.mapping.field_type(&spec.field))
        {
            if ft.is_fast() {
                values = read_fast_field_docvalues(s, addr, &spec.field, ft, spec.format.as_deref());
            }
        }
        if values.is_empty() {
            if let Some(src) = source {
                for v in collect_field_values(src, &spec.field, runtime) {
                    values.push(format_docvalue(v, spec.format.as_deref()));
                }
            }
        }
        if !values.is_empty() {
            out.insert(spec.field.clone(), Value::Array(values));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Scans all matching document IDs (and optionally `_source`) from an index without the 10,000
/// pagination window limit, used internally by `_delete_by_query` and `_reindex`.
pub fn scan_all_matching_docs(
    runtime: &IndexRuntime,
    query: &QueryNode,
    include_source: bool,
    max_docs: Option<usize>,
) -> EngineResult<Vec<(String, Option<Value>)>> {
    let base_q = build_tantivy_query(query, runtime)?;
    let snap = if runtime.has_searchable_buffer() {
        runtime.uncommitted_snapshot()?
    } else {
        Vec::new()
    };
    let searcher = runtime.searcher();

    let committed_q: Box<dyn Query> = if snap.is_empty() {
        base_q
    } else {
        let shadowed: Vec<Term> = snap
            .iter()
            .map(|(id, _)| Term::from_field_text(runtime.handles.id_field, id))
            .collect();
        Box::new(BooleanQuery::new(vec![
            (Occur::Must, base_q),
            (Occur::MustNot, Box::new(TermSetQuery::new(shadowed))),
        ]))
    };

    let doc_addrs = searcher.search(&committed_q, &DocSetCollector)?;
    let cap = max_docs.unwrap_or(usize::MAX);
    let mut out = Vec::with_capacity(doc_addrs.len().min(cap));

    for addr in doc_addrs {
        if out.len() >= cap {
            break;
        }
        let retrieved: TantivyDocument = searcher.doc(addr)?;
        let Some(id) = retrieved
            .get_first(runtime.handles.id_field)
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        let src = if include_source {
            runtime
                .handles
                .source_field
                .and_then(|sf| retrieved.get_first(sf).and_then(|v| v.as_str()))
                .map(crate::simd::parse_json_str)
                .transpose()?
        } else {
            None
        };
        out.push((id.to_string(), src));
    }

    for (id, raw_opt) in snap {
        if out.len() >= cap {
            break;
        }
        let Some(raw) = raw_opt else {
            continue;
        };
        let parsed = crate::simd::parse_json_str(&raw)?;
        if eval_query_on_doc(query, &id, &parsed, runtime)?.is_some() {
            let src = if include_source && runtime.mapping.source_enabled {
                Some(parsed)
            } else {
                None
            };
            out.push((id, src));
        }
    }

    Ok(out)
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
    if !req.knn.is_empty() || runtime.has_searchable_buffer() || req.post_filter.is_some() {
        let resp = execute_search(runtime, req)?;
        if rest_total_hits_as_int {
            let mut val =
                serde_json::to_value(resp).map_err(|e| EngineError::Internal(e.to_string()))?;
            crate::api::kibana::convert_total_hits_to_int(&mut val);
            return serde_json::to_vec(&val).map_err(|e| EngineError::Internal(e.to_string()));
        }
        return serde_json::to_vec(&resp).map_err(|e| EngineError::Internal(e.to_string()));
    }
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
        && can_use_fast_field_top_docs(&searcher, &sort_clauses[0]).is_some()
    {
        let (field_name, field_type, order) =
            can_use_fast_field_top_docs(&searcher, &sort_clauses[0]).unwrap();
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
                        let fields_out = build_docvalue_fields_for_doc(
                            Some(&searcher),
                            Some(doc_addr),
                            Some(&parsed_source),
                            runtime,
                            &req.docvalue_fields,
                        );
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
        } else if !req.docvalue_fields.is_empty() {
            if let Some(fmap) = build_docvalue_fields_for_doc(
                Some(&searcher),
                Some(doc_addr),
                None,
                runtime,
                &req.docvalue_fields,
            ) {
                out.extend_from_slice(b",\"fields\":");
                serde_json::to_writer(&mut out, &fmap)
                    .map_err(|e| EngineError::Internal(e.to_string()))?;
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

/// Executes standalone `knn` vector search, pre-filtered `knn`, multi-vector `knn`, or hybrid
/// BM25 + vector search (with either weighted linear fusion or Reciprocal Rank Fusion `rank.rrf`).
fn execute_knn_or_hybrid_search(
    runtime: &IndexRuntime,
    req: &ParsedSearchRequest,
) -> EngineResult<SearchResponse> {
    let start = Instant::now();

    let sort_clauses = parse_sort(req.sort_raw.as_ref(), runtime)?;
    let aggs_rewritten_raw = req.aggs_raw.as_ref().map(rewrite_avg_to_stats);
    let aggs_req = match aggs_rewritten_raw.as_ref() {
        Some(raw) => Some(parse_and_validate_aggs(raw, runtime)?),
        None => None,
    };

    // IMPORTANT: snapshot `uncommitted_docs` BEFORE acquiring `searcher` so a concurrent refresh
    // cannot drop uncommitted documents between the two reads.
    let uncommitted_snap = if runtime.has_searchable_buffer() {
        runtime.uncommitted_snapshot()?
    } else {
        Vec::new()
    };
    let searcher = runtime.searcher();

    let mut uncommitted_parsed: FxHashMap<String, Option<Value>> = FxHashMap::default();
    if !uncommitted_snap.is_empty() {
        uncommitted_parsed.reserve(uncommitted_snap.len());
        for (id, raw_opt) in &uncommitted_snap {
            let parsed = raw_opt
                .as_ref()
                .and_then(|r| crate::simd::parse_json_str(r).ok());
            uncommitted_parsed.insert(id.clone(), parsed);
        }
    }

    // 1. Run each kNN vector search (with optional Tantivy pre-filter via columnar `_id_hash` fast
    //    field — falling back to exact `_id` collection if any 64-bit hash collision exists).
    let mut knn_lists: Vec<(f32, Vec<(String, f32)>)> = Vec::with_capacity(req.knn.len());
    for spec in &req.knn {
        let hits = match &spec.filter {
            Some(filter_node) => {
                let mut filter_q = build_tantivy_query(filter_node, runtime)?;
                if !uncommitted_snap.is_empty() {
                    let shadowed: Vec<Term> = uncommitted_snap
                        .iter()
                        .map(|(id, _)| Term::from_field_text(runtime.handles.id_field, id))
                        .collect();
                    filter_q = Box::new(BooleanQuery::new(vec![
                        (Occur::Must, filter_q),
                        (Occur::MustNot, Box::new(TermSetQuery::new(shadowed))),
                    ]));
                }
                if runtime.handles.id_hash_field.is_some()
                    && !runtime.vectors.has_hash_collisions(&spec.field)
                {
                    let mut allowed_hashes = searcher.search(&filter_q, &FastIdHashCollector)?;
                    for (id, parsed_opt) in &uncommitted_parsed {
                        if let Some(parsed) = parsed_opt {
                            if eval_query_on_doc(filter_node, id, parsed, runtime)?.is_some() {
                                allowed_hashes.push(fxhash::hash64(id.as_bytes()));
                            }
                        }
                    }
                    runtime.vectors.search_with_allowed_hashes(
                        &spec.field,
                        &spec.query_vector,
                        spec.k,
                        spec.num_candidates,
                        &allowed_hashes,
                    )?
                } else {
                    let doc_addrs = searcher.search(&filter_q, &DocSetCollector)?;
                    let mut ids = FxHashSet::default();
                    ids.reserve(doc_addrs.len());
                    for addr in doc_addrs {
                        let retrieved: TantivyDocument = searcher.doc(addr)?;
                        if let Some(id) = retrieved
                            .get_first(runtime.handles.id_field)
                            .and_then(|v| v.as_str())
                        {
                            ids.insert(id.to_string());
                        }
                    }
                    for (id, parsed_opt) in &uncommitted_parsed {
                        if let Some(parsed) = parsed_opt {
                            if eval_query_on_doc(filter_node, id, parsed, runtime)?.is_some() {
                                ids.insert(id.clone());
                            }
                        }
                    }
                    runtime.vectors.search(
                        &spec.field,
                        &spec.query_vector,
                        spec.k,
                        spec.num_candidates,
                        Some(&ids),
                    )?
                }
            }
            None => runtime.vectors.search(
                &spec.field,
                &spec.query_vector,
                spec.k,
                spec.num_candidates,
                None,
            )?,
        };
        knn_lists.push((spec.boost, hits));
    }

    // 2. If an explicit `query` is also present, run BM25 lexical search for hybrid fusion.
    let bm25_list: Option<Vec<(String, f32)>> = if req.has_explicit_query {
        let mut bm25_q = build_tantivy_query(&req.query, runtime)?;
        if !uncommitted_snap.is_empty() {
            let shadowed: Vec<Term> = uncommitted_snap
                .iter()
                .map(|(id, _)| Term::from_field_text(runtime.handles.id_field, id))
                .collect();
            bm25_q = Box::new(BooleanQuery::new(vec![
                (Occur::Must, bm25_q),
                (Occur::MustNot, Box::new(TermSetQuery::new(shadowed))),
            ]));
        }
        let limit = req
            .rrf
            .map(|r| r.window_size)
            .unwrap_or_else(|| req.from.saturating_add(req.size).max(100).min(10_000));
        let top_docs = searcher.search(&bm25_q, &TopDocs::with_limit(limit))?;
        let mut list = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let retrieved: TantivyDocument = searcher.doc(addr)?;
            if let Some(id) = retrieved
                .get_first(runtime.handles.id_field)
                .and_then(|v| v.as_str())
            {
                list.push((id.to_string(), score));
            }
        }
        for (id, parsed_opt) in &uncommitted_parsed {
            if let Some(parsed) = parsed_opt {
                if let Some(sc) = eval_query_on_doc(&req.query, id, parsed, runtime)? {
                    list.push((id.clone(), sc));
                }
            }
        }
        if !uncommitted_parsed.is_empty() {
            list.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            list.truncate(limit);
        }
        Some(list)
    } else {
        None
    };

    // 3. Fuse ranked lists (RRF or ES-standard weighted score sum).
    let mut fused_map: FxHashMap<String, f32> = FxHashMap::default();
    if let Some(rrf) = req.rrf {
        if let Some(ref bm25) = bm25_list {
            for (rank, (doc_id, _)) in bm25.iter().take(rrf.window_size).enumerate() {
                let contrib = 1.0f32 / ((rrf.rank_constant + rank + 1) as f32);
                *fused_map.entry(doc_id.clone()).or_insert(0.0) += contrib;
            }
        }
        for (_, list) in &knn_lists {
            for (rank, (doc_id, _)) in list.iter().take(rrf.window_size).enumerate() {
                let contrib = 1.0f32 / ((rrf.rank_constant + rank + 1) as f32);
                *fused_map.entry(doc_id.clone()).or_insert(0.0) += contrib;
            }
        }
    } else {
        if let Some(bm25) = bm25_list {
            for (doc_id, score) in bm25 {
                *fused_map.entry(doc_id).or_insert(0.0) += score;
            }
        }
        for (boost, list) in knn_lists {
            for (doc_id, score) in list {
                *fused_map.entry(doc_id).or_insert(0.0) += score * boost;
            }
        }
    }

    // Filter out any tombstoned uncommitted docs that may have been returned.
    fused_map.retain(|id, _| !matches!(uncommitted_parsed.get(id), Some(None)));

    let mut ranked: Vec<(String, f32)> = fused_map.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 4. Optional aggregations over the matched kNN/hybrid candidate set (folding uncommitted docs
    //    accurately and excluding shadowed committed versions; runs EmptyQuery when no committed
    //    hits exist so empty aggregation shells remain valid for all agg types).
    let agg_json = if let (Some(raw_aggs), Some(aggs)) = (req.aggs_raw.as_ref(), aggs_req) {
        let mut committed_terms: Vec<Term> = Vec::with_capacity(ranked.len());
        let mut uncomm_vals: Vec<&Value> = Vec::new();
        for (id, _) in &ranked {
            match uncommitted_parsed.get(id) {
                Some(Some(val)) => uncomm_vals.push(val),
                Some(None) => {}
                None => committed_terms.push(Term::from_field_text(runtime.handles.id_field, id)),
            }
        }
        let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
        let agg_res = if committed_terms.is_empty() {
            searcher.search(&EmptyQuery, &agg_collector)?
        } else {
            let set_query = TermSetQuery::new(committed_terms);
            searcher.search(&set_query, &agg_collector)?
        };
        let committed_agg_val = Some(
            serde_json::to_value(&agg_res).map_err(|e| EngineError::Internal(e.to_string()))?,
        );
        merge_aggs_with_buffer(committed_agg_val, raw_aggs, &uncomm_vals, runtime)
    } else {
        None
    };

    // 4b. Apply optional `post_filter` after aggregations — O(k) restricted to ranked candidates.
    if let Some(ref pf) = req.post_filter {
        let mut pf_ids: FxHashSet<String> = FxHashSet::default();
        let mut committed_terms: Vec<Term> = Vec::new();
        for (id, _) in &ranked {
            match uncommitted_parsed.get(id) {
                Some(Some(parsed)) => {
                    if eval_query_on_doc(pf, id, parsed, runtime)?.is_some() {
                        pf_ids.insert(id.clone());
                    }
                }
                Some(None) => {}
                None => committed_terms.push(Term::from_field_text(runtime.handles.id_field, id)),
            }
        }
        if !committed_terms.is_empty() {
            let pf_q = build_tantivy_query(pf, runtime)?;
            let restricted = BooleanQuery::new(vec![
                (Occur::Must, Box::new(TermSetQuery::new(committed_terms))),
                (Occur::Must, pf_q),
            ]);
            let committed_addrs = searcher.search(&restricted, &DocSetCollector)?;
            for addr in committed_addrs {
                let retrieved: TantivyDocument = searcher.doc(addr)?;
                if let Some(id) = retrieved
                    .get_first(runtime.handles.id_field)
                    .and_then(|v| v.as_str())
                {
                    pf_ids.insert(id.to_string());
                }
            }
        }
        ranked.retain(|(id, _)| pf_ids.contains(id));
    }

    // 4c. Apply explicit `sort` clauses if requested on kNN / hybrid results (reads Tantivy fast
    //     fields directly for committed docs so `_source: false` works and avoids double hydration).
    let is_custom_sort = !sort_clauses.is_empty()
        && !(sort_clauses.len() == 1
            && matches!(sort_clauses[0].target, SortTarget::Score)
            && sort_clauses[0].order == SortOrder::Desc);
    let include_score = !is_custom_sort
        || sort_clauses
            .iter()
            .any(|c| matches!(c.target, SortTarget::Score));

    let mut ranked_with_sort: Vec<(String, f32, Option<DocAddress>, Option<Vec<SortValue>>)> =
        if is_custom_sort {
            let mut items = Vec::with_capacity(ranked.len());
            for (idx, (id, sc)) in ranked.into_iter().enumerate() {
                if let Some(parsed_opt) = uncommitted_parsed.get(&id) {
                    let svals = match parsed_opt {
                        Some(doc_val) => {
                            extract_sort_values(doc_val, sc, idx as u64, &sort_clauses, runtime)
                        }
                        None => sort_clauses
                            .iter()
                            .map(|c| match c.target {
                                SortTarget::Score => SortValue::Score(sc),
                                SortTarget::Doc => SortValue::Doc(idx as u64),
                                _ => SortValue::Missing,
                            })
                            .collect(),
                    };
                    items.push((id, sc, None, Some(svals)));
                } else {
                    let doc_addr = lookup_committed_doc_addr(&searcher, runtime.handles.id_field, &id)?;
                    let svals = match doc_addr {
                        Some(addr) => {
                            extract_fast_field_sort_values(&searcher, addr, sc, &sort_clauses)
                        }
                        None => sort_clauses
                            .iter()
                            .map(|c| match c.target {
                                SortTarget::Score => SortValue::Score(sc),
                                SortTarget::Doc => SortValue::Doc(idx as u64),
                                _ => SortValue::Missing,
                            })
                            .collect(),
                    };
                    items.push((id, sc, doc_addr, Some(svals)));
                }
            }
            items.sort_by(|a, b| {
                let sa = a.3.as_deref().unwrap_or(&[]);
                let sb = b.3.as_deref().unwrap_or(&[]);
                for ((va, vb), clause) in sa.iter().zip(sb.iter()).zip(sort_clauses.iter()) {
                    let cmp = va.cmp_with_spec(vb, clause.order, clause.missing);
                    if cmp != std::cmp::Ordering::Equal {
                        return cmp;
                    }
                }
                a.0.cmp(&b.0)
            });
            items
        } else {
            ranked
                .into_iter()
                .map(|(id, sc)| (id, sc, None, None))
                .collect()
        };

    let total_hits = ranked_with_sort.len();

    // 5. Paginate and hydrate hits.
    let slice_start = req.from.min(ranked_with_sort.len());
    let slice_end = req.from.saturating_add(req.size).min(ranked_with_sort.len());
    let page = ranked_with_sort.drain(slice_start..slice_end);

    let mut scores_buf = Vec::with_capacity(slice_end.saturating_sub(slice_start));
    let mut hits_out = Vec::with_capacity(slice_end.saturating_sub(slice_start));

    for (doc_id, score, cached_addr, sort_vals_opt) in page {
        if include_score {
            scores_buf.push(score);
        }

        let need_source = runtime.handles.source_field.is_some()
            && !matches!(req.source_filter, SourceFilter::None);
        let need_fields = !req.docvalue_fields.is_empty();

        let (source_opt, fields_out) = if need_source || need_fields {
            if let Some(parsed_opt) = uncommitted_parsed.get(&doc_id) {
                if let Some(parsed_source) = parsed_opt {
                    let fields = build_docvalue_fields_for_doc(
                        None,
                        None,
                        Some(parsed_source),
                        runtime,
                        &req.docvalue_fields,
                    );
                    let src = if runtime.mapping.source_enabled {
                        req.source_filter.apply(parsed_source.clone())
                    } else {
                        None
                    };
                    (src, fields)
                } else {
                    (None, None)
                }
            } else {
                let doc_addr = match cached_addr {
                    Some(addr) => Some(addr),
                    None => lookup_committed_doc_addr(&searcher, runtime.handles.id_field, &doc_id)?,
                };
                if let Some(addr) = doc_addr {
                    if let Some(sf) = runtime.handles.source_field {
                        let retrieved: TantivyDocument = searcher.doc(addr)?;
                        let parsed_opt = retrieved
                            .get_first(sf)
                            .and_then(|v| v.as_str())
                            .map(crate::simd::parse_json_str)
                            .transpose()?;
                        let fields = build_docvalue_fields_for_doc(
                            Some(&searcher),
                            Some(addr),
                            parsed_opt.as_ref(),
                            runtime,
                            &req.docvalue_fields,
                        );
                        let src = parsed_opt.and_then(|p| req.source_filter.apply(p));
                        (src, fields)
                    } else {
                        let fields = build_docvalue_fields_for_doc(
                            Some(&searcher),
                            Some(addr),
                            None,
                            runtime,
                            &req.docvalue_fields,
                        );
                        (None, fields)
                    }
                } else {
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        let meta = if req.include_version || req.include_seq_no {
            runtime.doc_meta(&doc_id)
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

        let sort_json = sort_vals_opt.map(|sv| sv.iter().map(|v| v.to_json()).collect());

        hits_out.push(SearchHit {
            _index: runtime.name.clone(),
            _type: "_doc".to_string(),
            _id: doc_id,
            _version: version_opt,
            _seq_no: seq_no_opt,
            _primary_term: primary_term_opt,
            _score: if include_score { Some(score) } else { None },
            _source: source_opt,
            fields: fields_out,
            sort: sort_json,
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

/// Zero-decompression Tantivy collector that reads the `_id_hash` `u64` fast field directly from
/// columnar memory for filtered kNN pre-filtering.
struct FastIdHashCollector;

struct FastIdHashSegmentCollector {
    col: Option<tantivy::columnar::Column<u64>>,
    out: Vec<u64>,
}

impl Collector for FastIdHashCollector {
    type Fruit = Vec<u64>;
    type Child = FastIdHashSegmentCollector;

    fn for_segment(
        &self,
        _segment_local_id: SegmentOrdinal,
        reader: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        let col = reader
            .fast_fields()
            .u64(crate::mapping::INTERNAL_ID_HASH_FIELD)
            .ok();
        Ok(FastIdHashSegmentCollector {
            col,
            out: Vec::new(),
        })
    }

    fn requires_scoring(&self) -> bool {
        false
    }

    fn merge_fruits(&self, segment_fruits: Vec<Self::Fruit>) -> tantivy::Result<Self::Fruit> {
        let total: usize = segment_fruits.iter().map(|v| v.len()).sum();
        let mut merged = Vec::with_capacity(total);
        for v in segment_fruits {
            merged.extend_from_slice(&v);
        }
        Ok(merged)
    }
}

impl SegmentCollector for FastIdHashSegmentCollector {
    type Fruit = Vec<u64>;

    #[inline]
    fn collect(&mut self, doc: DocId, _score: Score) {
        if let Some(ref col) = self.col {
            if let Some(h) = col.first(doc) {
                self.out.push(h);
            }
        }
    }

    fn harvest(self) -> Self::Fruit {
        self.out
    }
}

/// Real-time `_count` that overlays uncommitted write-buffer inserts, upserts, and deletes on top
/// of committed Tantivy segments with zero overhead when `dirty == false`.
pub fn count_with_write_buffer(runtime: &IndexRuntime, query: &QueryNode) -> EngineResult<usize> {
    let base_q = build_tantivy_query(query, runtime)?;
    if !runtime.has_searchable_buffer() {
        return Ok(runtime.searcher().search(&base_q, &Count)?);
    }

    let snap = runtime.uncommitted_snapshot()?;
    if snap.is_empty() {
        return Ok(runtime.searcher().search(&base_q, &Count)?);
    }

    let shadowed: Vec<Term> = snap
        .iter()
        .map(|(id, _)| Term::from_field_text(runtime.handles.id_field, id))
        .collect();
    let committed_q: Box<dyn Query> = Box::new(BooleanQuery::new(vec![
        (Occur::Must, base_q),
        (Occur::MustNot, Box::new(TermSetQuery::new(shadowed))),
    ]));
    let committed_count = runtime.searcher().search(&committed_q, &Count)?;

    let mut buffer_matches = 0usize;
    for (id, raw_opt) in &snap {
        if let Some(raw) = raw_opt {
            if let Ok(parsed) = crate::simd::parse_json_str(raw) {
                if eval_query_on_doc(query, id, &parsed, runtime)?.is_some() {
                    buffer_matches += 1;
                }
            }
        }
    }

    Ok(committed_count + buffer_matches)
}

fn lookup_committed_doc_addr(
    searcher: &tantivy::Searcher,
    id_field: tantivy::schema::Field,
    id: &str,
) -> EngineResult<Option<DocAddress>> {
    let term = Term::from_field_text(id_field, id);
    let q = TermQuery::new(term, IndexRecordOption::Basic);
    let hits = searcher.search(&q, &TopDocs::with_limit(1))?;
    Ok(hits.into_iter().next().map(|(_, addr)| addr))
}

fn extract_fast_field_sort_values(
    searcher: &tantivy::Searcher,
    doc_addr: DocAddress,
    score: f32,
    clauses: &[SortClause],
) -> Vec<SortValue> {
    let seg = searcher.segment_reader(doc_addr.segment_ord);
    let ff = seg.fast_fields();
    let doc = doc_addr.doc_id;
    let mut out = Vec::with_capacity(clauses.len());
    for c in clauses {
        let sv = match &c.target {
            SortTarget::Score => SortValue::Score(score),
            SortTarget::Doc => {
                SortValue::Doc(((doc_addr.segment_ord as u64) << 32) | (doc as u64))
            }
            SortTarget::Missing => SortValue::Missing,
            SortTarget::FastField { name, field_type } => match field_type {
                FieldType::Long | FieldType::Integer => ff
                    .i64(name)
                    .ok()
                    .and_then(|col| {
                        col.values_for_doc(doc).reduce(|cur, v| match c.mode {
                            SortMode::Min => cur.min(v),
                            SortMode::Max => cur.max(v),
                        })
                    })
                    .map_or(SortValue::Missing, SortValue::I64),
                FieldType::Float | FieldType::Double => ff
                    .f64(name)
                    .ok()
                    .and_then(|col| {
                        col.values_for_doc(doc).reduce(|cur, v| match c.mode {
                            SortMode::Min => {
                                if v.total_cmp(&cur) == std::cmp::Ordering::Less {
                                    v
                                } else {
                                    cur
                                }
                            }
                            SortMode::Max => {
                                if v.total_cmp(&cur) == std::cmp::Ordering::Greater {
                                    v
                                } else {
                                    cur
                                }
                            }
                        })
                    })
                    .map_or(SortValue::Missing, SortValue::F64),
                FieldType::Boolean => ff
                    .bool(name)
                    .ok()
                    .and_then(|col| {
                        col.values_for_doc(doc).reduce(|cur, v| match c.mode {
                            SortMode::Min => cur & v,
                            SortMode::Max => cur | v,
                        })
                    })
                    .map_or(SortValue::Missing, SortValue::Bool),
                FieldType::Date => ff
                    .date(name)
                    .ok()
                    .and_then(|col| {
                        col.values_for_doc(doc)
                            .map(|dt| dt.into_timestamp_millis())
                            .reduce(|cur, ms| match c.mode {
                                SortMode::Min => cur.min(ms),
                                SortMode::Max => cur.max(ms),
                            })
                    })
                    .map_or(SortValue::Missing, SortValue::DateMs),
                FieldType::Keyword => ff
                    .str(name)
                    .ok()
                    .flatten()
                    .and_then(|col| {
                        let best_ord = col.term_ords(doc).reduce(|cur, ord| match c.mode {
                            SortMode::Min => cur.min(ord),
                            SortMode::Max => cur.max(ord),
                        })?;
                        let mut buf = String::new();
                        col.ord_to_str(best_ord, &mut buf).ok().map(|_| buf)
                    })
                    .map_or(SortValue::Missing, SortValue::Str),
                FieldType::Text => SortValue::Missing,
            },
        };
        out.push(sv);
    }
    out
}

struct MergedCandidate {
    id: String,
    score: Option<Score>,
    sort_values: Vec<SortValue>,
    /// `Some(val)` for uncommitted docs; `None` -> hydrate from `committed_addr`.
    uncommitted_source: Option<Value>,
    committed_addr: Option<DocAddress>,
    committed_doc: Option<TantivyDocument>,
}

/// Real-time `_search` overlay: excludes shadowed/deleted uncommitted `_id`s from committed
/// Tantivy segments via `MustNot(TermSetQuery)`, evaluates `req.query` directly over uncommitted
/// write-buffer docs, merges top-K in exact sort/score order, and folds matching uncommitted docs
/// into aggregations (rewriting `avg` -> `stats` for exact committed value counts).
fn execute_search_with_write_buffer(
    runtime: &IndexRuntime,
    req: &ParsedSearchRequest,
) -> EngineResult<SearchResponse> {
    let start = Instant::now();
    let base_query = build_tantivy_query(&req.query, runtime)?;
    let sort_clauses = parse_sort(req.sort_raw.as_ref(), runtime)?;
    let aggs_rewritten_raw = req.aggs_raw.as_ref().map(rewrite_avg_to_stats);
    let aggs_req = match aggs_rewritten_raw.as_ref() {
        Some(raw) => Some(parse_and_validate_aggs(raw, runtime)?),
        None => None,
    };

    let snap = runtime.uncommitted_snapshot()?;
    let searcher = runtime.searcher();

    // 1. Exclude all uncommitted `_id`s (both upserts and deletes) from committed Tantivy search.
    let committed_query: Box<dyn Query> = if snap.is_empty() {
        base_query
    } else {
        let shadowed: Vec<Term> = snap
            .iter()
            .map(|(id, _)| Term::from_field_text(runtime.handles.id_field, id))
            .collect();
        Box::new(BooleanQuery::new(vec![
            (Occur::Must, base_query),
            (Occur::MustNot, Box::new(TermSetQuery::new(shadowed))),
        ]))
    };

    // When `post_filter` is present, run committed aggs on `committed_query` and hits on `committed_query AND post_filter`.
    let (hits_committed_query, precomputed_committed_aggs): (Box<dyn Query>, Option<Value>) =
        if let Some(ref pf) = req.post_filter {
            let agg_val = if let Some(aggs) = aggs_req.clone() {
                let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
                let agg_res = searcher.search(&committed_query, &agg_collector)?;
                Some(
                    serde_json::to_value(&agg_res)
                        .map_err(|e| EngineError::Internal(e.to_string()))?,
                )
            } else {
                None
            };
            let pf_q = build_tantivy_query(pf, runtime)?;
            let combined: Box<dyn Query> = Box::new(BooleanQuery::new(vec![
                (Occur::Must, committed_query),
                (
                    Occur::Must,
                    Box::new(tantivy::query::ConstScoreQuery::new(pf_q, 0.0)),
                ),
            ]));
            (combined, agg_val)
        } else {
            (committed_query, None)
        };
    let aggs_for_hits = if req.post_filter.is_some() {
        None
    } else {
        aggs_req
    };

    let is_default_score_sort = sort_clauses.is_empty()
        || (sort_clauses.len() == 1
            && matches!(sort_clauses[0].target, SortTarget::Score)
            && sort_clauses[0].order == SortOrder::Desc);
    let include_score = is_default_score_sort
        || sort_clauses
            .iter()
            .any(|c| matches!(c.target, SortTarget::Score));
    let committed_limit = req.from.saturating_add(req.size);

    let (committed_count, mut committed_candidates, committed_aggs): (
        usize,
        Vec<MergedCandidate>,
        Option<Value>,
    ) = if req.size == 0 {
        if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (cnt, agg_res) =
                searcher.search(&hits_committed_query, &(Count, agg_collector))?;
            let val = serde_json::to_value(&agg_res)
                .map_err(|e| EngineError::Internal(e.to_string()))?;
            (cnt, Vec::new(), Some(val))
        } else {
            let cnt = searcher.search(&hits_committed_query, &Count)?;
            (cnt, Vec::new(), precomputed_committed_aggs)
        }
    } else if is_default_score_sort {
        let top_docs = TopDocs::with_limit(committed_limit);
        let (cnt, docs, agg_val) = if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (c, d, a) =
                searcher.search(&hits_committed_query, &(Count, top_docs, agg_collector))?;
            let v = serde_json::to_value(&a).map_err(|e| EngineError::Internal(e.to_string()))?;
            (c, d, Some(v))
        } else {
            let (c, d) = searcher.search(&hits_committed_query, &(Count, top_docs))?;
            (c, d, precomputed_committed_aggs)
        };
        let mut cands = Vec::with_capacity(docs.len());
        for (sc, addr) in docs {
            cands.push(MergedCandidate {
                id: String::new(),
                score: Some(sc),
                sort_values: vec![SortValue::Score(sc)],
                uncommitted_source: None,
                committed_addr: Some(addr),
                committed_doc: None,
            });
        }
        (cnt, cands, agg_val)
    } else {
        let sort_collector = MultiSortCollector::new(sort_clauses.clone(), committed_limit, 0);
        let (cnt, sorted_hits, agg_val) = if let Some(aggs) = aggs_for_hits {
            let agg_collector = AggregationCollector::from_aggs(aggs, Default::default());
            let (c, h, a) =
                searcher.search(&hits_committed_query, &(Count, sort_collector, agg_collector))?;
            let v = serde_json::to_value(&a).map_err(|e| EngineError::Internal(e.to_string()))?;
            (c, h, Some(v))
        } else {
            let (c, h) = searcher.search(&hits_committed_query, &(Count, sort_collector))?;
            (c, h, precomputed_committed_aggs)
        };
        let cands = sorted_hits
            .into_iter()
            .map(|h| MergedCandidate {
                id: String::new(),
                score: if include_score { Some(h.score) } else { None },
                sort_values: h.sort_values,
                uncommitted_source: None,
                committed_addr: Some(h.doc_address),
                committed_doc: None,
            })
            .collect();
        (cnt, cands, agg_val)
    };

    // Hydrate committed candidate `_id`s (caching the loaded `TantivyDocument` so pagination does
    // not fetch/decompress it a second time) for unbiased tie-breaking against uncommitted docs.
    for cand in &mut committed_candidates {
        if let Some(addr) = cand.committed_addr {
            if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                if let Some(id_str) = doc
                    .get_first(runtime.handles.id_field)
                    .and_then(|v| v.as_str())
                {
                    cand.id = id_str.to_string();
                }
                cand.committed_doc = Some(doc);
            }
        }
    }

    // 2. Evaluate `req.query` directly over uncommitted docs in RAM.
    let mut buffer_candidates: Vec<MergedCandidate> = Vec::new();
    let mut buffer_matched_values: Vec<Value> = Vec::new();
    let mut buffer_match_count = 0usize;

    let base_uncomm_ord: u64 = ((searcher.segment_readers().len() as u64) + 1) << 32;
    for (idx, (id, raw_opt)) in snap.into_iter().enumerate() {
        let Some(raw) = raw_opt else {
            continue;
        };
        let parsed = match crate::simd::parse_json_str(&raw) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Some(score) = eval_query_on_doc(&req.query, &id, &parsed, runtime)? else {
            continue;
        };

        if req.aggs_raw.is_some() {
            buffer_matched_values.push(parsed.clone());
        }

        if let Some(ref pf) = req.post_filter {
            if eval_query_on_doc(pf, &id, &parsed, runtime)?.is_none() {
                continue;
            }
        }

        buffer_match_count += 1;

        if req.size > 0 {
            let sort_values = if is_default_score_sort {
                vec![SortValue::Score(score)]
            } else {
                extract_sort_values(
                    &parsed,
                    score,
                    base_uncomm_ord | (idx as u64),
                    &sort_clauses,
                    runtime,
                )
            };
            buffer_candidates.push(MergedCandidate {
                id,
                score: if include_score { Some(score) } else { None },
                sort_values,
                uncommitted_source: Some(parsed),
                committed_addr: None,
                committed_doc: None,
            });
        }
    }

    let total_hits = committed_count + buffer_match_count;

    // 3. Merge aggregations (always finalizing rewritten `avg` -> `stats` even if 0 uncommitted hits).
    let merged_aggs = match req.aggs_raw.as_ref() {
        Some(raw_aggs) => {
            let refs: Vec<&Value> = buffer_matched_values.iter().collect();
            merge_aggs_with_buffer(committed_aggs, raw_aggs, &refs, runtime)
        }
        None => None,
    };

    // 4. Merge committed + uncommitted candidates in exact sort/score order, then paginate.
    let mut all_candidates = committed_candidates;
    all_candidates.extend(buffer_candidates);

    let sort_specs: Vec<(SortOrder, MissingOrder)> = if is_default_score_sort {
        vec![(SortOrder::Desc, MissingOrder::Last)]
    } else {
        sort_clauses
            .iter()
            .map(|c| (c.order, c.missing))
            .collect()
    };

    all_candidates.sort_by(|a, b| {
        for ((va, vb), &(ord, missing)) in a
            .sort_values
            .iter()
            .zip(b.sort_values.iter())
            .zip(sort_specs.iter())
        {
            let cmp = va.cmp_with_spec(vb, ord, missing);
            if cmp != std::cmp::Ordering::Equal {
                return cmp;
            }
        }
        a.id.cmp(&b.id)
    });

    let slice_start = req.from.min(all_candidates.len());
    let slice_end = req.from.saturating_add(req.size).min(all_candidates.len());

    let mut scores_buf = Vec::with_capacity(slice_end.saturating_sub(slice_start));
    let mut hits_out = Vec::with_capacity(slice_end.saturating_sub(slice_start));

    for cand in all_candidates.into_iter().skip(slice_start).take(req.size) {
        if let Some(sc) = cand.score {
            scores_buf.push(sc);
        }

        let (id, source_opt, fields_out) = if let Some(parsed_source) = cand.uncommitted_source {
            let fields = build_docvalue_fields_for_doc(
                None,
                None,
                Some(&parsed_source),
                runtime,
                &req.docvalue_fields,
            );
            let src = if runtime.mapping.source_enabled {
                req.source_filter.apply(parsed_source)
            } else {
                None
            };
            (cand.id, src, fields)
        } else {
            let doc_addr = cand.committed_addr.unwrap();
            let retrieved: TantivyDocument = match cand.committed_doc {
                Some(doc) => doc,
                None => searcher.doc(doc_addr)?,
            };
            let id = if !cand.id.is_empty() {
                cand.id
            } else {
                retrieved
                    .get_first(runtime.handles.id_field)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string()
            };
            let (src, fields) = if let Some(sf) = runtime.handles.source_field {
                if matches!(req.source_filter, SourceFilter::None) && req.docvalue_fields.is_empty()
                {
                    (None, None)
                } else {
                    let raw_source = retrieved
                        .get_first(sf)
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            EngineError::Internal(format!("missing _source for doc [{id}]"))
                        })?;
                    let parsed_source: Value = crate::simd::parse_json_str(raw_source)?;
                    let fields = build_docvalue_fields_for_doc(
                        Some(&searcher),
                        Some(doc_addr),
                        Some(&parsed_source),
                        runtime,
                        &req.docvalue_fields,
                    );
                    let src = req.source_filter.apply(parsed_source);
                    (src, fields)
                }
            } else {
                let fields = build_docvalue_fields_for_doc(
                    Some(&searcher),
                    Some(doc_addr),
                    None,
                    runtime,
                    &req.docvalue_fields,
                );
                (None, fields)
            };
            (id, src, fields)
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

        let sort_json = if is_default_score_sort {
            None
        } else {
            Some(cand.sort_values.iter().map(|v| v.to_json()).collect())
        };

        hits_out.push(SearchHit {
            _index: runtime.name.clone(),
            _type: "_doc".to_string(),
            _id: id,
            _version: version_opt,
            _seq_no: seq_no_opt,
            _primary_term: primary_term_opt,
            _score: cand.score,
            _source: source_opt,
            fields: fields_out,
            sort: sort_json,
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
        aggregations: merged_aggs,
    })
}
