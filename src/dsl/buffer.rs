//! Real-time in-memory Query DSL evaluator, sort-key extractor, and aggregation merger for both
//! the uncommitted write buffer (`uncommitted_docs`) and multi-index aggregation merging.
//!
//! Write-buffer evaluation runs ONLY when an index has uncommitted writes (`dirty == true`) and
//! `searchable_write_buffer` is enabled — adding zero overhead to clean reads while giving 0 ms
//! visibility latency without triggering Tantivy commits or creating extra segments.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use chrono::{DateTime as ChronoDateTime, Utc};
use serde_json::{json, Map, Value};

use crate::dsl::aggs::parse_date_interval_ms;
use crate::dsl::query::{
    expand_query_fields_best_effort, lower_query_string_expr, lowercase_text, MatchOperator,
    QueryNode,
};
use crate::dsl::sort::{SortClause, SortMode, SortTarget, SortValue};
use crate::engine::{wildcard_match, IndexRuntime};
use crate::error::EngineResult;
use crate::mapping::{
    parse_bool_value, parse_date_value, parse_f64_value, parse_i64_value, FieldType,
};

/// Evaluates a parsed `QueryNode` against an uncommitted JSON document in RAM.
/// Returns `Ok(Some(score))` if matched, or `Ok(None)` if not matched.
pub fn eval_query_on_doc(
    node: &QueryNode,
    id: &str,
    doc: &Value,
    runtime: &IndexRuntime,
) -> EngineResult<Option<f32>> {
    match node {
        QueryNode::MatchAll { boost } => Ok(Some(boost.unwrap_or(1.0))),
        QueryNode::MatchNone => Ok(None),

        QueryNode::Match {
            field,
            query,
            operator,
            boost,
        } => {
            if field == "_id" {
                let q = scalar_str(query);
                return Ok((q.as_deref() == Some(id)).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let matched = eval_field_match(runtime, field, ftype, doc, query, *operator)?;
            Ok(matched.map(|s| s * boost.unwrap_or(1.0)))
        }

        QueryNode::MatchPhrase {
            field,
            query,
            boost,
        } => {
            if field == "_id" {
                return Ok((id == query).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            if vals.is_empty() {
                return Ok(None);
            }
            match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let q_tokens = tokenize(runtime, handle, query)?;
                    if q_tokens.is_empty() {
                        return Ok(None);
                    }
                    for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let d_tokens = tokenize(runtime, handle, &s)?;
                            if d_tokens.windows(q_tokens.len()).any(|w| w == q_tokens.as_slice()) {
                                return Ok(Some(boost.unwrap_or(1.0)));
                            }
                        }
                    }
                    Ok(None)
                }
                _ => {
                    let matched = vals
                        .iter()
                        .any(|v| scalar_eq_typed(v, &Value::String(query.clone()), ftype));
                    Ok(matched.then_some(boost.unwrap_or(1.0)))
                }
            }
        }

        QueryNode::MatchPhrasePrefix {
            field,
            query,
            boost,
        } => {
            if field == "_id" {
                return Ok(id.starts_with(query.as_str()).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            if vals.is_empty() {
                return Ok(None);
            }
            match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let q_tokens = tokenize(runtime, handle, query)?;
                    if q_tokens.is_empty() {
                        return Ok(None);
                    }
                    let (last_tok, prefix_toks) = q_tokens.split_last().unwrap();
                    for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let d_tokens = tokenize(runtime, handle, &s)?;
                            if q_tokens.len() == 1 {
                                if d_tokens.iter().any(|t| t.starts_with(last_tok.as_str())) {
                                    return Ok(Some(boost.unwrap_or(1.0)));
                                }
                            } else if d_tokens.len() >= q_tokens.len() {
                                for w in d_tokens.windows(q_tokens.len()) {
                                    if &w[..prefix_toks.len()] == prefix_toks
                                        && w[prefix_toks.len()].starts_with(last_tok.as_str())
                                    {
                                        return Ok(Some(boost.unwrap_or(1.0)));
                                    }
                                }
                            }
                        }
                    }
                    Ok(None)
                }
                FieldType::Keyword => {
                    let hit = vals
                        .iter()
                        .any(|v| scalar_str(v).is_some_and(|s| s.starts_with(query.as_str())));
                    Ok(hit.then_some(boost.unwrap_or(1.0)))
                }
                _ => {
                    let matched = vals
                        .iter()
                        .any(|v| scalar_eq_typed(v, &Value::String(query.clone()), ftype));
                    Ok(matched.then_some(boost.unwrap_or(1.0)))
                }
            }
        }

        QueryNode::MultiMatch {
            query,
            fields,
            operator,
            boost,
        } => {
            let targets = expand_query_fields_best_effort(runtime, fields);
            let qv = Value::String(query.clone());
            let mut best: Option<f32> = None;
            for (fname, ftype, fboost) in targets {
                if let Some(sc) = eval_field_match(runtime, &fname, ftype, doc, &qv, *operator)? {
                    let boosted = sc * fboost.unwrap_or(1.0);
                    best = Some(best.map_or(boosted, |b| b.max(boosted)));
                }
            }
            Ok(best.map(|s| s * boost.unwrap_or(1.0)))
        }

        QueryNode::Term {
            field,
            value,
            boost,
        } => {
            if field == "_id" {
                let q = scalar_str(value);
                return Ok((q.as_deref() == Some(id)).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            let matched = match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let Some(target) = scalar_str(value) else {
                        return Ok(None);
                    };
                    let mut hit = false;
                    for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let toks = tokenize(runtime, handle, &s)?;
                            if toks.iter().any(|t| t == &target) {
                                hit = true;
                                break;
                            }
                        }
                    }
                    hit
                }
                _ => vals.iter().any(|v| scalar_eq_typed(v, value, ftype)),
            };
            Ok(matched.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::Terms {
            field,
            values,
            boost,
        } => {
            if values.is_empty() {
                return Ok(None);
            }
            if field == "_id" {
                let hit = values
                    .iter()
                    .any(|v| scalar_str(v).as_deref() == Some(id));
                return Ok(hit.then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            let hit = match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let targets: Vec<String> = values.iter().filter_map(scalar_str).collect();
                    let mut found = false;
                    'outer: for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let toks = tokenize(runtime, handle, &s)?;
                            if toks.iter().any(|t| targets.iter().any(|q| q == t)) {
                                found = true;
                                break 'outer;
                            }
                        }
                    }
                    found
                }
                _ => vals
                    .iter()
                    .any(|dv| values.iter().any(|qv| scalar_eq_typed(dv, qv, ftype))),
            };
            Ok(hit.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::Ids { values, boost } => {
            let hit = values.iter().any(|v| v == id);
            Ok(hit.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::Prefix {
            field,
            value,
            boost,
        } => {
            if field == "_id" {
                return Ok(id.starts_with(value.as_str()).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            let hit = match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let prefix = lowercase_text(value);
                    let mut found = false;
                    for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let toks = tokenize(runtime, handle, &s)?;
                            if toks.iter().any(|t| t.starts_with(&prefix)) {
                                found = true;
                                break;
                            }
                        }
                    }
                    found
                }
                FieldType::Keyword => vals
                    .iter()
                    .any(|v| scalar_str(v).is_some_and(|s| s.starts_with(value.as_str()))),
                _ => false,
            };
            Ok(hit.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::Wildcard {
            field,
            value,
            boost,
        } => {
            if field == "_id" {
                return Ok(wildcard_match(value, id).then_some(boost.unwrap_or(1.0)));
            }
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            let hit = match ftype {
                FieldType::Text => {
                    let handle = runtime.handles.fields[field];
                    let pat = lowercase_text(value);
                    let mut found = false;
                    for v in vals {
                        if let Some(s) = scalar_str(v) {
                            let toks = tokenize(runtime, handle, &s)?;
                            if toks.iter().any(|t| wildcard_match(&pat, t)) {
                                found = true;
                                break;
                            }
                        }
                    }
                    found
                }
                FieldType::Keyword => vals
                    .iter()
                    .any(|v| scalar_str(v).is_some_and(|s| wildcard_match(value, &s))),
                _ => false,
            };
            Ok(hit.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::QueryString {
            query,
            fields,
            operator,
            boost,
        } => {
            let lowered = lower_query_string_expr(query, fields, *operator, *boost, runtime);
            eval_query_on_doc(&lowered, id, doc, runtime)
        }

        QueryNode::Range {
            field,
            gt,
            gte,
            lt,
            lte,
            boost,
        } => {
            let Some(ftype) = runtime.mapping.field_type(field) else {
                return Ok(None);
            };
            let vals = collect_field_values(doc, field, runtime);
            if vals.is_empty() {
                return Ok(None);
            }
            let hit = vals.iter().any(|v| match ftype {
                FieldType::Long | FieldType::Integer => {
                    let Some(n) = parse_i64_value(v) else {
                        return false;
                    };
                    gt.as_ref().and_then(parse_i64_value).map_or(true, |b| n > b)
                        && gte.as_ref().and_then(parse_i64_value).map_or(true, |b| n >= b)
                        && lt.as_ref().and_then(parse_i64_value).map_or(true, |b| n < b)
                        && lte.as_ref().and_then(parse_i64_value).map_or(true, |b| n <= b)
                }
                FieldType::Float | FieldType::Double => {
                    let Some(n) = parse_f64_value(v) else {
                        return false;
                    };
                    gt.as_ref().and_then(parse_f64_value).map_or(true, |b| n > b)
                        && gte.as_ref().and_then(parse_f64_value).map_or(true, |b| n >= b)
                        && lt.as_ref().and_then(parse_f64_value).map_or(true, |b| n < b)
                        && lte.as_ref().and_then(parse_f64_value).map_or(true, |b| n <= b)
                }
                FieldType::Date => {
                    let Some(dt) = parse_date_value(v) else {
                        return false;
                    };
                    let ms = dt.into_timestamp_millis();
                    gt.as_ref()
                        .and_then(parse_date_value)
                        .map_or(true, |b| ms > b.into_timestamp_millis())
                        && gte
                            .as_ref()
                            .and_then(parse_date_value)
                            .map_or(true, |b| ms >= b.into_timestamp_millis())
                        && lt
                            .as_ref()
                            .and_then(parse_date_value)
                            .map_or(true, |b| ms < b.into_timestamp_millis())
                        && lte
                            .as_ref()
                            .and_then(parse_date_value)
                            .map_or(true, |b| ms <= b.into_timestamp_millis())
                }
                FieldType::Keyword => {
                    let Some(s) = scalar_str(v) else {
                        return false;
                    };
                    gt.as_ref().and_then(scalar_str).map_or(true, |b| s > b)
                        && gte.as_ref().and_then(scalar_str).map_or(true, |b| s >= b)
                        && lt.as_ref().and_then(scalar_str).map_or(true, |b| s < b)
                        && lte.as_ref().and_then(scalar_str).map_or(true, |b| s <= b)
                }
                _ => false,
            });
            Ok(hit.then_some(boost.unwrap_or(1.0)))
        }

        QueryNode::Bool {
            must,
            filter,
            should,
            must_not,
            minimum_should_match,
            boost,
        } => {
            if must.is_empty() && filter.is_empty() && should.is_empty() && must_not.is_empty() {
                return Ok(Some(boost.unwrap_or(1.0)));
            }

            let mut total_score = 0.0f32;
            for q in must {
                match eval_query_on_doc(q, id, doc, runtime)? {
                    Some(s) => total_score += s,
                    None => return Ok(None),
                }
            }
            for q in filter {
                if eval_query_on_doc(q, id, doc, runtime)?.is_none() {
                    return Ok(None);
                }
            }
            for q in must_not {
                if eval_query_on_doc(q, id, doc, runtime)?.is_some() {
                    return Ok(None);
                }
            }

            let effective_msm = match minimum_should_match {
                Some(n) => *n,
                None => {
                    if !should.is_empty() && must.is_empty() && filter.is_empty() {
                        1
                    } else {
                        0
                    }
                }
            };
            if effective_msm > should.len() {
                return Ok(None);
            }

            let mut should_hits = 0usize;
            for q in should {
                if let Some(s) = eval_query_on_doc(q, id, doc, runtime)? {
                    should_hits += 1;
                    total_score += s;
                }
            }
            if should_hits < effective_msm {
                return Ok(None);
            }

            Ok(Some(total_score * boost.unwrap_or(1.0)))
        }

        QueryNode::Nested { query } => eval_query_on_doc(query, id, doc, runtime),

        QueryNode::Exists { field } => {
            let vals = collect_field_values(doc, field, runtime);
            let exists = vals.iter().any(|v| match v {
                Value::Null => false,
                Value::Object(m) => !m.is_empty(),
                Value::Array(a) => !a.is_empty(),
                _ => true,
            });
            Ok(exists.then_some(1.0))
        }
    }
}

/// Extracts typed `SortValue`s from an uncommitted JSON document matching `MultiSortCollector`.
pub fn extract_sort_values(
    doc: &Value,
    score: f32,
    doc_ord: u64,
    clauses: &[SortClause],
    runtime: &IndexRuntime,
) -> Vec<SortValue> {
    let mut out = Vec::with_capacity(clauses.len());
    for c in clauses {
        let sv = match &c.target {
            SortTarget::Score => SortValue::Score(score),
            SortTarget::Doc => SortValue::Doc(doc_ord),
            SortTarget::Missing => SortValue::Missing,
            SortTarget::FastField { name, field_type } => {
                let vals = collect_field_values(doc, name, runtime);
                if vals.is_empty() {
                    SortValue::Missing
                } else {
                    match field_type {
                        FieldType::Long | FieldType::Integer => {
                            let mut best: Option<i64> = None;
                            for v in vals {
                                if let Some(n) = parse_i64_value(v) {
                                    best = Some(match (best, c.mode) {
                                        (None, _) => n,
                                        (Some(cur), SortMode::Min) => cur.min(n),
                                        (Some(cur), SortMode::Max) => cur.max(n),
                                    });
                                }
                            }
                            best.map_or(SortValue::Missing, SortValue::I64)
                        }
                        FieldType::Float | FieldType::Double => {
                            let mut best: Option<f64> = None;
                            for v in vals {
                                if let Some(n) = parse_f64_value(v) {
                                    best = Some(match (best, c.mode) {
                                        (None, _) => n,
                                        (Some(cur), SortMode::Min) => {
                                            if n.total_cmp(&cur) == Ordering::Less {
                                                n
                                            } else {
                                                cur
                                            }
                                        }
                                        (Some(cur), SortMode::Max) => {
                                            if n.total_cmp(&cur) == Ordering::Greater {
                                                n
                                            } else {
                                                cur
                                            }
                                        }
                                    });
                                }
                            }
                            best.map_or(SortValue::Missing, SortValue::F64)
                        }
                        FieldType::Boolean => {
                            let mut best: Option<bool> = None;
                            for v in vals {
                                if let Some(b) = parse_bool_value(v) {
                                    best = Some(match (best, c.mode) {
                                        (None, _) => b,
                                        (Some(cur), SortMode::Min) => cur & b,
                                        (Some(cur), SortMode::Max) => cur | b,
                                    });
                                }
                            }
                            best.map_or(SortValue::Missing, SortValue::Bool)
                        }
                        FieldType::Date => {
                            let mut best: Option<i64> = None;
                            for v in vals {
                                if let Some(dt) = parse_date_value(v) {
                                    let ms = dt.into_timestamp_millis();
                                    best = Some(match (best, c.mode) {
                                        (None, _) => ms,
                                        (Some(cur), SortMode::Min) => cur.min(ms),
                                        (Some(cur), SortMode::Max) => cur.max(ms),
                                    });
                                }
                            }
                            best.map_or(SortValue::Missing, SortValue::DateMs)
                        }
                        FieldType::Keyword => {
                            let mut best: Option<String> = None;
                            for v in vals {
                                if let Some(s) = scalar_str(v) {
                                    best = Some(match (best, c.mode) {
                                        (None, _) => s,
                                        (Some(cur), SortMode::Min) => {
                                            if s < cur {
                                                s
                                            } else {
                                                cur
                                            }
                                        }
                                        (Some(cur), SortMode::Max) => {
                                            if s > cur {
                                                s
                                            } else {
                                                cur
                                            }
                                        }
                                    });
                                }
                            }
                            best.map_or(SortValue::Missing, SortValue::Str)
                        }
                        FieldType::Text => SortValue::Missing,
                    }
                }
            }
        };
        out.push(sv);
    }
    out
}

/// Rewrites every `"avg"` aggregation in an aggs spec tree to `"stats"` (for exact `(count, sum)`
/// weighted averaging) and oversamples `"terms"` `size` (`size * 1.5 + 10`, matching Elasticsearch's
/// default `shard_size`) so per-index / committed truncation does not drop global top-K buckets
/// before `merge_aggs_with_buffer` or `merge_multi_index_aggs` merges and re-truncates them.
pub fn rewrite_avg_to_stats(aggs_spec: &Value) -> Value {
    let Some(map) = aggs_spec.as_object() else {
        return aggs_spec.clone();
    };
    let mut out = Map::new();
    for (agg_name, agg_def) in map {
        let Some(def_obj) = agg_def.as_object() else {
            out.insert(agg_name.clone(), agg_def.clone());
            continue;
        };
        let mut new_def = Map::new();
        for (k, v) in def_obj {
            if k == "avg" {
                new_def.insert("stats".to_string(), v.clone());
            } else if k == "terms" {
                if let Some(t_obj) = v.as_object() {
                    let mut nt = t_obj.clone();
                    let orig_size = nt.get("size").and_then(|s| s.as_u64()).unwrap_or(10);
                    if orig_size > 0 {
                        let shard_size = orig_size
                            .saturating_mul(3)
                            .saturating_div(2)
                            .saturating_add(10)
                            .min(10_000);
                        nt.insert("size".to_string(), json!(shard_size));
                    }
                    new_def.insert(k.clone(), Value::Object(nt));
                } else {
                    new_def.insert(k.clone(), v.clone());
                }
            } else if k == "aggs" || k == "aggregations" {
                new_def.insert(k.clone(), rewrite_avg_to_stats(v));
            } else {
                new_def.insert(k.clone(), v.clone());
            }
        }
        out.insert(agg_name.clone(), Value::Object(new_def));
    }
    Value::Object(out)
}

/// Converts rewritten `stats` entries back into standard Elasticsearch `{"value": avg}` results
/// for any aggregation whose original spec was `"avg"`, enforces original `"terms"` `size` limits
/// after oversampling, and recurses through both array and keyed (`keyed: true`) buckets.
pub fn finalize_rewritten_avgs(aggs_spec: &Value, result: Value) -> Value {
    let (Some(spec_map), Value::Object(mut res_map)) = (aggs_spec.as_object(), result) else {
        return Value::Object(Map::new());
    };
    for (agg_name, agg_def) in spec_map {
        let Some(def_obj) = agg_def.as_object() else {
            continue;
        };
        let Some(res_entry) = res_map.remove(agg_name) else {
            continue;
        };
        let finalized = if def_obj.contains_key("avg") {
            let avg_val = res_entry.get("avg").cloned().unwrap_or(Value::Null);
            json!({ "value": avg_val })
        } else {
            let terms_limit = def_obj
                .get("terms")
                .and_then(|t| t.as_object())
                .map(|t| t.get("size").and_then(|s| s.as_u64()).unwrap_or(10) as usize);
            let sub_spec = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

            if terms_limit.is_some() || sub_spec.is_some() {
                let mut obj = match res_entry {
                    Value::Object(m) => m,
                    other => {
                        res_map.insert(agg_name.clone(), other);
                        continue;
                    }
                };
                if let Some(limit) = terms_limit {
                    if let Some(Value::Array(buckets)) = obj.get_mut("buckets") {
                        buckets.truncate(limit);
                    }
                }
                if let Some(sub_spec) = sub_spec {
                    match obj.get_mut("buckets") {
                        Some(Value::Array(buckets)) => {
                            for b in buckets.iter_mut() {
                                if let Value::Object(bmap) = b {
                                    let sub_val = finalize_rewritten_avgs(
                                        sub_spec,
                                        Value::Object(bmap.clone()),
                                    );
                                    if let Value::Object(sub_final) = sub_val {
                                        for (sk, sv) in sub_final {
                                            bmap.insert(sk, sv);
                                        }
                                    }
                                }
                            }
                        }
                        Some(Value::Object(buckets_map)) => {
                            for b in buckets_map.values_mut() {
                                if let Value::Object(bmap) = b {
                                    let sub_val = finalize_rewritten_avgs(
                                        sub_spec,
                                        Value::Object(bmap.clone()),
                                    );
                                    if let Value::Object(sub_final) = sub_val {
                                        for (sk, sv) in sub_final {
                                            bmap.insert(sk, sv);
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Value::Object(obj)
            } else {
                res_entry
            }
        };
        res_map.insert(agg_name.clone(), finalized);
    }
    Value::Object(res_map)
}

/// Folds matching uncommitted documents into committed Tantivy aggregation JSON results
/// for `avg`, `min`, `max`, `sum`, `stats`, `terms`, `histogram`, and `date_histogram`
/// (including nested sub-aggregations). Expects committed `avg` aggs to have been executed via
/// `rewrite_avg_to_stats` for exact non-null value counts.
pub fn merge_aggs_with_buffer(
    committed_aggs: Option<Value>,
    aggs_spec: &Value,
    uncommitted_docs: &[&Value],
    runtime: &IndexRuntime,
) -> Option<Value> {
    let merged = merge_aggs_with_buffer_raw(committed_aggs, aggs_spec, uncommitted_docs, runtime)?;
    Some(finalize_rewritten_avgs(aggs_spec, merged))
}

fn merge_aggs_with_buffer_raw(
    committed_aggs: Option<Value>,
    aggs_spec: &Value,
    uncommitted_docs: &[&Value],
    runtime: &IndexRuntime,
) -> Option<Value> {
    let spec_obj = aggs_spec.as_object()?;
    let mut base = match committed_aggs {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };
    if uncommitted_docs.is_empty() {
        return Some(Value::Object(base));
    }

    for (agg_name, agg_def) in spec_obj {
        let Some(def_obj) = agg_def.as_object() else {
            continue;
        };
        let existing = base.get(agg_name).cloned();
        if let Some(updated) = merge_single_agg(existing, def_obj, uncommitted_docs, runtime) {
            base.insert(agg_name.clone(), updated);
        }
    }

    Some(Value::Object(base))
}

fn merge_single_agg(
    existing: Option<Value>,
    def_obj: &Map<String, Value>,
    docs: &[&Value],
    runtime: &IndexRuntime,
) -> Option<Value> {
    for (agg_type, params) in def_obj {
        if agg_type == "aggs" || agg_type == "aggregations" || agg_type == "meta" {
            continue;
        }
        let field = params.get("field").and_then(|v| v.as_str())?;
        let ftype = runtime.mapping.field_type(field);
        let missing_fallback = params.get("missing");

        match agg_type.as_str() {
            "min" => {
                let mut cur = existing
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_f64());
                for d in docs {
                    for val in collect_metric_f64(d, field, ftype, missing_fallback, runtime) {
                        cur = Some(cur.map_or(val, |c| c.min(val)));
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "max" => {
                let mut cur = existing
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_f64());
                for d in docs {
                    for val in collect_metric_f64(d, field, ftype, missing_fallback, runtime) {
                        cur = Some(cur.map_or(val, |c| c.max(val)));
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "sum" => {
                let mut cur = existing
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                for d in docs {
                    for val in collect_metric_f64(d, field, ftype, missing_fallback, runtime) {
                        cur += val;
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "avg" | "stats" => {
                // Committed `avg` was rewritten to `stats` so `existing` carries exact `count` + `sum`.
                let mut count = existing
                    .as_ref()
                    .and_then(|v| v.get("count"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let mut sum = existing
                    .as_ref()
                    .and_then(|v| v.get("sum"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let mut min = existing
                    .as_ref()
                    .and_then(|v| v.get("min"))
                    .and_then(|v| v.as_f64());
                let mut max = existing
                    .as_ref()
                    .and_then(|v| v.get("max"))
                    .and_then(|v| v.as_f64());
                for d in docs {
                    for val in collect_metric_f64(d, field, ftype, missing_fallback, runtime) {
                        count += 1;
                        sum += val;
                        min = Some(min.map_or(val, |m| m.min(val)));
                        max = Some(max.map_or(val, |m| m.max(val)));
                    }
                }
                let avg = if count > 0 {
                    Some(sum / count as f64)
                } else {
                    None
                };
                return Some(json!({
                    "count": count,
                    "min": min,
                    "max": max,
                    "avg": avg,
                    "sum": sum
                }));
            }
            "terms" => {
                let size = params
                    .get("size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10) as usize;
                let min_doc_count = params
                    .get("min_doc_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1);
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

                // Keyed by canonical string -> (typed JSON key, total_doc_count, bucket_json, new_docs)
                let mut bucket_map: BTreeMap<String, (Value, u64, Value, Vec<&Value>)> =
                    BTreeMap::new();
                if let Some(arr) = existing
                    .as_ref()
                    .and_then(|v| v.get("buckets"))
                    .and_then(|v| v.as_array())
                {
                    for b in arr {
                        if let Some(key_val) = b.get("key") {
                            if let Some(canon) = canonical_bucket_key(key_val, ftype) {
                                let c = b.get("doc_count").and_then(|v| v.as_u64()).unwrap_or(0);
                                bucket_map.insert(canon, (key_val.clone(), c, b.clone(), Vec::new()));
                            }
                        }
                    }
                }

                for d in docs {
                    let raw_vals = collect_field_values(d, field, runtime);
                    // Deduplicate per document so multi-valued duplicates don't double-count doc_count!
                    let mut seen_in_doc: HashSet<String> = HashSet::new();
                    let mut had_any = false;
                    for v in raw_vals {
                        if let Some((canon, typed_key)) = typed_bucket_key(v, ftype) {
                            had_any = true;
                            if seen_in_doc.insert(canon.clone()) {
                                let entry = bucket_map.entry(canon).or_insert_with(|| {
                                    (
                                        typed_key.clone(),
                                        0,
                                        json!({ "key": typed_key, "doc_count": 0 }),
                                        Vec::new(),
                                    )
                                });
                                entry.1 += 1;
                                entry.3.push(*d);
                            }
                        }
                    }
                    if !had_any {
                        if let Some(mv) = missing_fallback {
                            if let Some((canon, typed_key)) = typed_bucket_key(mv, ftype) {
                                let entry = bucket_map.entry(canon).or_insert_with(|| {
                                    (
                                        typed_key.clone(),
                                        0,
                                        json!({ "key": typed_key, "doc_count": 0 }),
                                        Vec::new(),
                                    )
                                });
                                entry.1 += 1;
                                entry.3.push(*d);
                            }
                        }
                    }
                }

                let mut buckets: Vec<(u64, String, Value)> = bucket_map
                    .into_iter()
                    .filter(|(_, (_, total_cnt, _, _))| *total_cnt >= min_doc_count)
                    .map(|(canon, (_, total_cnt, mut bval, bdocs))| {
                        if let Some(obj) = bval.as_object_mut() {
                            obj.insert("doc_count".to_string(), json!(total_cnt));
                            if let Some(sa) = sub_aggs {
                                if !bdocs.is_empty() {
                                    if let Some(Value::Object(merged_sub)) =
                                        merge_aggs_with_buffer_raw(
                                            Some(Value::Object(obj.clone())),
                                            sa,
                                            &bdocs,
                                            runtime,
                                        )
                                    {
                                        for (sk, sv) in merged_sub {
                                            if sk != "key" && sk != "doc_count" {
                                                obj.insert(sk, sv);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        (total_cnt, canon, bval)
                    })
                    .collect();

                sort_terms_buckets(&mut buckets, params.get("order"));
                buckets.truncate(size);
                let out_buckets: Vec<Value> = buckets.into_iter().map(|(_, _, v)| v).collect();
                return Some(json!({
                    "doc_count_error_upper_bound": 0,
                    "sum_other_doc_count": 0,
                    "buckets": out_buckets
                }));
            }
            "histogram" => {
                let interval = params.get("interval").and_then(|v| v.as_f64())?;
                if !interval.is_finite() || interval <= 0.0 {
                    return existing;
                }
                let offset = params.get("offset").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let min_doc_count = params
                    .get("min_doc_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

                let mut bucket_map: BTreeMap<i64, (f64, u64, Value, Vec<&Value>)> = BTreeMap::new();
                if let Some(arr) = existing
                    .as_ref()
                    .and_then(|v| v.get("buckets"))
                    .and_then(|v| v.as_array())
                {
                    for b in arr {
                        if let Some(k) = b.get("key").and_then(|v| v.as_f64()) {
                            let idx = ((k - offset) / interval).round() as i64;
                            let c = b.get("doc_count").and_then(|v| v.as_u64()).unwrap_or(0);
                            bucket_map.insert(idx, (k, c, b.clone(), Vec::new()));
                        }
                    }
                }

                for d in docs {
                    let mut seen_buckets: HashSet<i64> = HashSet::new();
                    for val in collect_metric_f64(d, field, ftype, None, runtime) {
                        let idx = ((val - offset) / interval).floor() as i64;
                        if seen_buckets.insert(idx) {
                            let key = (idx as f64) * interval + offset;
                            let entry = bucket_map.entry(idx).or_insert_with(|| {
                                (key, 0, json!({ "key": key, "doc_count": 0 }), Vec::new())
                            });
                            entry.1 += 1;
                            entry.3.push(*d);
                        }
                    }
                }

                let mut out_buckets = Vec::new();
                for (_, (_, total_cnt, mut bval, bdocs)) in bucket_map {
                    if total_cnt < min_doc_count {
                        continue;
                    }
                    if let Some(obj) = bval.as_object_mut() {
                        obj.insert("doc_count".to_string(), json!(total_cnt));
                        if let Some(sa) = sub_aggs {
                            if !bdocs.is_empty() {
                                if let Some(Value::Object(merged_sub)) =
                                    merge_aggs_with_buffer_raw(
                                        Some(Value::Object(obj.clone())),
                                        sa,
                                        &bdocs,
                                        runtime,
                                    )
                                {
                                    for (sk, sv) in merged_sub {
                                        if sk != "key" && sk != "doc_count" {
                                            obj.insert(sk, sv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out_buckets.push(bval);
                }
                return Some(json!({ "buckets": out_buckets }));
            }
            "date_histogram" => {
                let interval_raw = params
                    .get("fixed_interval")
                    .or_else(|| params.get("calendar_interval"))
                    .or_else(|| params.get("interval"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("1h");
                let interval_ms = parse_date_interval_ms(interval_raw)?;
                let offset_ms = params
                    .get("offset")
                    .and_then(|v| v.as_str())
                    .and_then(parse_signed_interval_ms)
                    .unwrap_or(0);
                let min_doc_count = params
                    .get("min_doc_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

                let mut bucket_map: BTreeMap<i64, (u64, Value, Vec<&Value>)> = BTreeMap::new();
                if let Some(arr) = existing
                    .as_ref()
                    .and_then(|v| v.get("buckets"))
                    .and_then(|v| v.as_array())
                {
                    for b in arr {
                        if let Some(k) = b.get("key").and_then(|v| v.as_f64()) {
                            let ms = k as i64;
                            let c = b.get("doc_count").and_then(|v| v.as_u64()).unwrap_or(0);
                            bucket_map.insert(ms, (c, b.clone(), Vec::new()));
                        }
                    }
                }

                for d in docs {
                    let mut seen_buckets: HashSet<i64> = HashSet::new();
                    for v in collect_field_values(d, field, runtime) {
                        if let Some(dt) = parse_date_value(v) {
                            let ms = dt.into_timestamp_millis();
                            let bucket_ms =
                                (ms - offset_ms).div_euclid(interval_ms) * interval_ms + offset_ms;
                            if seen_buckets.insert(bucket_ms) {
                                let key_str = format_rfc3339_ms(bucket_ms);
                                let entry = bucket_map.entry(bucket_ms).or_insert_with(|| {
                                    (
                                        0,
                                        json!({
                                            "key": bucket_ms as f64,
                                            "key_as_string": key_str,
                                            "doc_count": 0
                                        }),
                                        Vec::new(),
                                    )
                                });
                                entry.0 += 1;
                                entry.2.push(*d);
                            }
                        }
                    }
                }

                let mut out_buckets = Vec::new();
                for (_, (total_cnt, mut bval, bdocs)) in bucket_map {
                    if total_cnt < min_doc_count {
                        continue;
                    }
                    if let Some(obj) = bval.as_object_mut() {
                        obj.insert("doc_count".to_string(), json!(total_cnt));
                        if let Some(sa) = sub_aggs {
                            if !bdocs.is_empty() {
                                if let Some(Value::Object(merged_sub)) =
                                    merge_aggs_with_buffer_raw(
                                        Some(Value::Object(obj.clone())),
                                        sa,
                                        &bdocs,
                                        runtime,
                                    )
                                {
                                    for (sk, sv) in merged_sub {
                                        if sk != "key" && sk != "key_as_string" && sk != "doc_count" {
                                            obj.insert(sk, sv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out_buckets.push(bval);
                }
                return Some(json!({ "buckets": out_buckets }));
            }
            _ => return existing,
        }
    }
    existing
}

/// Merges multiple per-index aggregation result objects (produced with `rewrite_avg_to_stats`)
/// into a single unified Elasticsearch aggregations result, then finalizes rewritten `avg`s.
pub fn merge_multi_index_aggs(aggs_spec: &Value, per_index_results: &[Value]) -> Option<Value> {
    if per_index_results.is_empty() {
        return None;
    }
    let mut acc = per_index_results[0].clone();
    for next in &per_index_results[1..] {
        acc = merge_two_agg_trees(aggs_spec, &acc, next);
    }
    Some(finalize_rewritten_avgs(aggs_spec, acc))
}

fn merge_two_agg_trees(aggs_spec: &Value, a: &Value, b: &Value) -> Value {
    let Some(spec_obj) = aggs_spec.as_object() else {
        return a.clone();
    };
    let mut out = Map::new();
    for (agg_name, agg_def) in spec_obj {
        let Some(def_obj) = agg_def.as_object() else {
            continue;
        };
        let va = a.get(agg_name);
        let vb = b.get(agg_name);
        match (va, vb) {
            (Some(ea), Some(eb)) => {
                out.insert(agg_name.clone(), merge_two_single_agg(def_obj, ea, eb));
            }
            (Some(ea), None) => {
                out.insert(agg_name.clone(), ea.clone());
            }
            (None, Some(eb)) => {
                out.insert(agg_name.clone(), eb.clone());
            }
            (None, None) => {}
        }
    }
    Value::Object(out)
}

fn merge_two_single_agg(def_obj: &Map<String, Value>, a: &Value, b: &Value) -> Value {
    for (agg_type, params) in def_obj {
        if agg_type == "aggs" || agg_type == "aggregations" || agg_type == "meta" {
            continue;
        }
        match agg_type.as_str() {
            "min" => {
                let va = a.get("value").and_then(|v| v.as_f64());
                let vb = b.get("value").and_then(|v| v.as_f64());
                let m = match (va, vb) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                return json!({ "value": m });
            }
            "max" => {
                let va = a.get("value").and_then(|v| v.as_f64());
                let vb = b.get("value").and_then(|v| v.as_f64());
                let m = match (va, vb) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                return json!({ "value": m });
            }
            "sum" => {
                let va = a.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let vb = b.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
                return json!({ "value": va + vb });
            }
            "avg" | "stats" => {
                let ca = a.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                let cb = b.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                let count = ca + cb;
                let sa = a.get("sum").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sb = b.get("sum").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sum = sa + sb;
                let min = match (
                    a.get("min").and_then(|v| v.as_f64()),
                    b.get("min").and_then(|v| v.as_f64()),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                let max = match (
                    a.get("max").and_then(|v| v.as_f64()),
                    b.get("max").and_then(|v| v.as_f64()),
                ) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                let avg = if count > 0 {
                    Some(sum / count as f64)
                } else {
                    None
                };
                return json!({
                    "count": count,
                    "min": min,
                    "max": max,
                    "avg": avg,
                    "sum": sum
                });
            }
            "terms" | "histogram" | "date_histogram" => {
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));
                let mut bucket_map: BTreeMap<String, Value> = BTreeMap::new();
                for src in [a, b] {
                    if let Some(arr) = src.get("buckets").and_then(|v| v.as_array()) {
                        for bkt in arr {
                            let Some(k_val) = bkt.get("key") else {
                                continue;
                            };
                            let k_str = bucket_merge_key(k_val, agg_type);
                            if let Some(existing) = bucket_map.get_mut(&k_str) {
                                let ca = existing
                                    .get("doc_count")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                let cb = bkt
                                    .get("doc_count")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                if let Some(sa) = sub_aggs {
                                    let merged_sub = merge_two_agg_trees(sa, existing, bkt);
                                    if let (Some(eobj), Value::Object(sub_map)) =
                                        (existing.as_object_mut(), merged_sub)
                                    {
                                        for (sk, sv) in sub_map {
                                            eobj.insert(sk, sv);
                                        }
                                    }
                                }
                                if let Some(eobj) = existing.as_object_mut() {
                                    eobj.insert("doc_count".to_string(), json!(ca + cb));
                                }
                            } else {
                                bucket_map.insert(k_str, bkt.clone());
                            }
                        }
                    }
                }

                if agg_type == "terms" {
                    let size = params
                        .get("size")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(10) as usize;
                    let min_doc_count = params
                        .get("min_doc_count")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1);
                    let mut buckets: Vec<(u64, String, Value)> = bucket_map
                        .into_iter()
                        .filter_map(|(k, v)| {
                            let cnt = v.get("doc_count").and_then(|x| x.as_u64()).unwrap_or(0);
                            if cnt >= min_doc_count {
                                Some((cnt, k, v))
                            } else {
                                None
                            }
                        })
                        .collect();
                    sort_terms_buckets(&mut buckets, params.get("order"));
                    buckets.truncate(size);
                    let out_buckets: Vec<Value> = buckets.into_iter().map(|(_, _, v)| v).collect();
                    return json!({
                        "doc_count_error_upper_bound": 0,
                        "sum_other_doc_count": 0,
                        "buckets": out_buckets
                    });
                } else {
                    let min_doc_count = params
                        .get("min_doc_count")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let mut pairs: Vec<(f64, Value)> = bucket_map
                        .into_values()
                        .filter(|v| {
                            v.get("doc_count").and_then(|x| x.as_u64()).unwrap_or(0)
                                >= min_doc_count
                        })
                        .map(|v| {
                            let k = v.get("key").and_then(|x| x.as_f64()).unwrap_or(0.0);
                            (k, v)
                        })
                        .collect();
                    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let out_buckets: Vec<Value> = pairs.into_iter().map(|(_, v)| v).collect();
                    return json!({ "buckets": out_buckets });
                }
            }
            _ => return a.clone(),
        }
    }
    a.clone()
}

fn bucket_merge_key(k: &Value, agg_type: &str) -> String {
    if agg_type == "date_histogram" {
        if let Some(f) = k.as_f64() {
            return format!("{}", f.round() as i64);
        }
    } else if agg_type == "histogram" {
        if let Some(f) = k.as_f64() {
            let canon = if f == 0.0 { 0.0f64 } else { f };
            return format!("{:016x}", canon.to_bits());
        }
    }
    match k {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn compare_bucket_keys(a: &(u64, String, Value), b: &(u64, String, Value)) -> Ordering {
    match (a.2.get("key"), b.2.get("key")) {
        (Some(Value::Number(na)), Some(Value::Number(nb))) => {
            if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
                ia.cmp(&ib)
            } else {
                na.as_f64()
                    .unwrap_or(0.0)
                    .total_cmp(&nb.as_f64().unwrap_or(0.0))
            }
        }
        (Some(Value::String(sa)), Some(Value::String(sb))) => sa.cmp(sb),
        _ => a.1.cmp(&b.1),
    }
}

fn sort_terms_buckets(buckets: &mut [(u64, String, Value)], order_val: Option<&Value>) {
    if let Some(Value::Object(ord_map)) = order_val {
        if let Some((field, dir_val)) = ord_map.iter().next() {
            let asc = dir_val
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("asc"));
            if field == "_key" {
                buckets.sort_by(|a, b| {
                    let cmp = compare_bucket_keys(a, b);
                    if asc { cmp } else { cmp.reverse() }
                });
                return;
            } else if field == "_count" {
                buckets.sort_by(|a, b| {
                    let cmp = a.0.cmp(&b.0);
                    let ord = if asc { cmp } else { cmp.reverse() };
                    ord.then_with(|| compare_bucket_keys(a, b))
                });
                return;
            }
        }
    }
    buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| compare_bucket_keys(a, b)));
}

fn parse_signed_interval_ms(raw: &str) -> Option<i64> {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix('-') {
        parse_date_interval_ms(rest).map(|v| -v)
    } else if let Some(rest) = t.strip_prefix('+') {
        parse_date_interval_ms(rest)
    } else {
        parse_date_interval_ms(t)
    }
}

fn format_rfc3339_ms(ms: i64) -> String {
    ChronoDateTime::<Utc>::from_timestamp_millis(ms)
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn canonical_bucket_key(v: &Value, ftype: Option<FieldType>) -> Option<String> {
    match ftype {
        Some(FieldType::Long | FieldType::Integer) => {
            parse_i64_value(v).map(|n| n.to_string()).or_else(|| scalar_str(v))
        }
        Some(FieldType::Float | FieldType::Double) => {
            parse_f64_value(v).map(|n| n.to_string()).or_else(|| scalar_str(v))
        }
        Some(FieldType::Date) => parse_date_value(v)
            .map(|dt| dt.into_timestamp_millis().to_string())
            .or_else(|| scalar_str(v)),
        _ => scalar_str(v),
    }
}

fn typed_bucket_key(v: &Value, ftype: Option<FieldType>) -> Option<(String, Value)> {
    match ftype {
        Some(FieldType::Long | FieldType::Integer) => {
            let n = parse_i64_value(v)?;
            Some((n.to_string(), json!(n)))
        }
        Some(FieldType::Float | FieldType::Double) => {
            let n = parse_f64_value(v)?;
            Some((n.to_string(), json!(n)))
        }
        Some(FieldType::Date) => {
            let dt = parse_date_value(v)?;
            let ms = dt.into_timestamp_millis();
            Some((ms.to_string(), json!(ms)))
        }
        _ => {
            let s = scalar_str(v)?;
            Some((s.clone(), Value::String(s)))
        }
    }
}

fn collect_metric_f64(
    doc: &Value,
    field: &str,
    ftype: Option<FieldType>,
    missing_fallback: Option<&Value>,
    runtime: &IndexRuntime,
) -> Vec<f64> {
    let vals = collect_field_values(doc, field, runtime);
    let mut out: Vec<f64> = vals
        .into_iter()
        .filter_map(|v| value_to_metric_f64(v, ftype))
        .collect();
    if out.is_empty() {
        if let Some(mv) = missing_fallback {
            if let Some(f) = value_to_metric_f64(mv, ftype) {
                out.push(f);
            }
        }
    }
    out
}

fn value_to_metric_f64(v: &Value, ftype: Option<FieldType>) -> Option<f64> {
    if ftype == Some(FieldType::Date) {
        parse_date_value(v).map(|dt| dt.into_timestamp_millis() as f64)
    } else {
        parse_f64_value(v)
    }
}

fn eval_field_match(
    runtime: &IndexRuntime,
    field: &str,
    ftype: FieldType,
    doc: &Value,
    query: &Value,
    operator: MatchOperator,
) -> EngineResult<Option<f32>> {
    let vals = collect_field_values(doc, field, runtime);
    if vals.is_empty() {
        return Ok(None);
    }
    match ftype {
        FieldType::Text => {
            let Some(qtext) = scalar_str(query) else {
                return Ok(None);
            };
            let handle = runtime.handles.fields[field];
            let q_tokens = tokenize(runtime, handle, &qtext)?;
            if q_tokens.is_empty() {
                return Ok(None);
            }
            let mut doc_tokens: Vec<String> = Vec::new();
            for v in vals {
                if let Some(s) = scalar_str(v) {
                    doc_tokens.extend(tokenize(runtime, handle, &s)?);
                }
            }
            if doc_tokens.is_empty() {
                return Ok(None);
            }
            let mut matched_terms = 0usize;
            let mut tf_sum = 0.0f32;
            for qt in &q_tokens {
                let freq = doc_tokens.iter().filter(|dt| *dt == qt).count();
                if freq > 0 {
                    matched_terms += 1;
                    // BM25-shaped term saturation score
                    let f = freq as f32;
                    tf_sum += (f * 2.2) / (f + 1.2);
                }
            }
            match operator {
                MatchOperator::And => {
                    if matched_terms == q_tokens.len() {
                        Ok(Some(tf_sum))
                    } else {
                        Ok(None)
                    }
                }
                MatchOperator::Or => {
                    if matched_terms > 0 {
                        Ok(Some(tf_sum))
                    } else {
                        Ok(None)
                    }
                }
            }
        }
        _ => {
            let hit = vals.iter().any(|v| scalar_eq_typed(v, query, ftype));
            Ok(hit.then_some(1.0))
        }
    }
}

fn tokenize(
    runtime: &IndexRuntime,
    handle: tantivy::schema::Field,
    text: &str,
) -> EngineResult<Vec<String>> {
    let mut analyzer = runtime.index.tokenizer_for_field(handle)?;
    let mut stream = analyzer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    Ok(out)
}

/// Resolves a mapped field name (including multi-fields like `title.keyword` -> `title`) to all
/// leaf values present in `doc` (traversing nested objects and arrays).
pub(crate) fn collect_field_values<'a>(
    doc: &'a Value,
    field: &str,
    runtime: &IndexRuntime,
) -> Vec<&'a Value> {
    let mut out = Vec::new();
    let source_path = resolve_source_path(field, runtime);
    let parts: Vec<&str> = source_path.split('.').collect();
    collect_by_parts(doc, &parts, &mut out);
    out
}

fn resolve_source_path<'a>(field: &'a str, runtime: &'a IndexRuntime) -> &'a str {
    if runtime.mapping.primary_fields.contains_key(field) {
        return field;
    }
    // Check if `field` is a multi-field (e.g. `title.keyword` -> primary `title`).
    for (primary_name, fm) in &runtime.mapping.primary_fields {
        if fm.sub_fields.iter().any(|(sf, _)| sf == field) {
            return primary_name.as_str();
        }
    }
    field
}

fn collect_by_parts<'a>(cur: &'a Value, parts: &[&str], out: &mut Vec<&'a Value>) {
    if parts.is_empty() {
        match cur {
            Value::Null => {}
            Value::Array(arr) => {
                for item in arr {
                    if !item.is_null() {
                        out.push(item);
                    }
                }
            }
            other => out.push(other),
        }
        return;
    }
    match cur {
        Value::Object(map) => {
            if let Some(next) = map.get(parts[0]) {
                collect_by_parts(next, &parts[1..], out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_by_parts(item, parts, out);
            }
        }
        _ => {}
    }
}

fn scalar_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(if *b { "true" } else { "false" }.to_string()),
        _ => None,
    }
}

fn scalar_eq_typed(doc_val: &Value, query_val: &Value, ftype: FieldType) -> bool {
    match ftype {
        FieldType::Keyword | FieldType::Text => scalar_str(doc_val) == scalar_str(query_val),
        FieldType::Long | FieldType::Integer => {
            parse_i64_value(doc_val) == parse_i64_value(query_val)
                && parse_i64_value(query_val).is_some()
        }
        FieldType::Float | FieldType::Double => {
            match (parse_f64_value(doc_val), parse_f64_value(query_val)) {
                (Some(a), Some(b)) => (a - b).abs() < 1e-9,
                _ => false,
            }
        }
        FieldType::Boolean => {
            parse_bool_value(doc_val) == parse_bool_value(query_val)
                && parse_bool_value(query_val).is_some()
        }
        FieldType::Date => match (parse_date_value(doc_val), parse_date_value(query_val)) {
            (Some(a), Some(b)) => a.into_timestamp_millis() == b.into_timestamp_millis(),
            _ => false,
        },
    }
}
