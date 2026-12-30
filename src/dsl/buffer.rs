//! Real-time in-memory Query DSL evaluator, sort-key extractor, and aggregation merger for the
//! uncommitted write buffer (`uncommitted_docs`).
//!
//! Runs ONLY when an index has uncommitted writes (`dirty == true`) and `searchable_write_buffer`
//! is enabled — adding zero overhead to clean reads while giving 0 ms visibility latency without
//! triggering Tantivy commits or creating extra segments.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::dsl::query::{MatchOperator, QueryNode};
use crate::dsl::sort::{SortClause, SortTarget, SortValue};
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

        QueryNode::MultiMatch {
            query,
            fields,
            operator,
            boost,
        } => {
            let targets = expand_fields(runtime, fields);
            let qv = Value::String(query.clone());
            let mut best: Option<f32> = None;
            for (fname, ftype) in targets {
                if let Some(sc) = eval_field_match(runtime, &fname, ftype, doc, &qv, *operator)? {
                    best = Some(best.map_or(sc, |b| b.max(sc)));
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
            let hit = vals
                .iter()
                .any(|dv| values.iter().any(|qv| scalar_eq_typed(dv, qv, ftype)));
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
                    let prefix = crate::simd::to_ascii_lowercase(value);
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
                    let pat = crate::simd::to_ascii_lowercase(value);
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
            let trimmed = query.trim();
            if trimmed.is_empty() || trimmed == "*" || trimmed == "*:*" {
                return Ok(Some(boost.unwrap_or(1.0)));
            }
            if let Some((f_part, v_part)) = trimmed.split_once(':') {
                let f_clean = f_part.trim();
                let v_clean = v_part.trim().trim_matches('"');
                if !f_clean.is_empty()
                    && !f_clean.contains(' ')
                    && (f_clean == "_id" || runtime.mapping.field_type(f_clean).is_some())
                {
                    let sub = if v_clean == "*" {
                        QueryNode::Exists {
                            field: f_clean.to_string(),
                        }
                    } else if v_clean.contains('*') || v_clean.contains('?') {
                        QueryNode::Wildcard {
                            field: f_clean.to_string(),
                            value: v_clean.to_string(),
                            boost: *boost,
                        }
                    } else {
                        QueryNode::Match {
                            field: f_clean.to_string(),
                            query: Value::String(v_clean.to_string()),
                            operator: *operator,
                            boost: *boost,
                        }
                    };
                    return eval_query_on_doc(&sub, id, doc, runtime);
                }
            }
            let sub = QueryNode::MultiMatch {
                query: trimmed.to_string(),
                fields: fields.clone(),
                operator: *operator,
                boost: *boost,
            };
            eval_query_on_doc(&sub, id, doc, runtime)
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
    clauses: &[SortClause],
    runtime: &IndexRuntime,
) -> Vec<SortValue> {
    let mut out = Vec::with_capacity(clauses.len());
    for c in clauses {
        let sv = match &c.target {
            SortTarget::Score => SortValue::Score(score),
            SortTarget::Missing => SortValue::Missing,
            SortTarget::FastField { name, field_type } => {
                let vals = collect_field_values(doc, name, runtime);
                match vals.first() {
                    None => SortValue::Missing,
                    Some(v) => match field_type {
                        FieldType::Long | FieldType::Integer => {
                            parse_i64_value(v).map_or(SortValue::Missing, SortValue::I64)
                        }
                        FieldType::Float | FieldType::Double => {
                            parse_f64_value(v).map_or(SortValue::Missing, SortValue::F64)
                        }
                        FieldType::Boolean => {
                            parse_bool_value(v).map_or(SortValue::Missing, SortValue::Bool)
                        }
                        FieldType::Date => parse_date_value(v)
                            .map_or(SortValue::Missing, |dt| {
                                SortValue::DateMs(dt.into_timestamp_millis())
                            }),
                        FieldType::Keyword => {
                            scalar_str(v).map_or(SortValue::Missing, SortValue::Str)
                        }
                        FieldType::Text => SortValue::Missing,
                    },
                }
            }
        };
        out.push(sv);
    }
    out
}

/// Folds matching uncommitted documents into committed Tantivy aggregation JSON results
/// for `avg`, `min`, `max`, `sum`, `stats`, and `terms` (with nested metric sub-aggs).
pub fn merge_aggs_with_buffer(
    committed_aggs: Option<Value>,
    committed_doc_count: u64,
    aggs_spec: &Value,
    uncommitted_docs: &[&Value],
    runtime: &IndexRuntime,
) -> Option<Value> {
    if uncommitted_docs.is_empty() {
        return committed_aggs;
    }
    let spec_obj = aggs_spec.as_object()?;
    let mut base = match committed_aggs {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };

    for (agg_name, agg_def) in spec_obj {
        let Some(def_obj) = agg_def.as_object() else {
            continue;
        };
        let existing = base.get(agg_name).cloned();
        if let Some(updated) =
            merge_single_agg(existing, committed_doc_count, def_obj, uncommitted_docs, runtime)
        {
            base.insert(agg_name.clone(), updated);
        }
    }

    Some(Value::Object(base))
}

fn merge_single_agg(
    existing: Option<Value>,
    committed_doc_count: u64,
    def_obj: &Map<String, Value>,
    docs: &[&Value],
    runtime: &IndexRuntime,
) -> Option<Value> {
    for (agg_type, params) in def_obj {
        if agg_type == "aggs" || agg_type == "aggregations" {
            continue;
        }
        let field = params.get("field").and_then(|v| v.as_str())?;
        match agg_type.as_str() {
            "min" => {
                let mut cur = existing
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_f64());
                for d in docs {
                    for val in collect_numeric_f64(d, field, runtime) {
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
                    for val in collect_numeric_f64(d, field, runtime) {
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
                    for val in collect_numeric_f64(d, field, runtime) {
                        cur += val;
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "avg" => {
                let mut sum = 0.0f64;
                let mut count = 0usize;
                for d in docs {
                    for val in collect_numeric_f64(d, field, runtime) {
                        sum += val;
                        count += 1;
                    }
                }
                if count == 0 {
                    return existing;
                }
                let prev = existing
                    .as_ref()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_f64());
                let merged = match prev {
                    None => sum / count as f64,
                    Some(p) if committed_doc_count > 0 => {
                        let prev_cnt = committed_doc_count as f64;
                        (p * prev_cnt + sum) / (prev_cnt + count as f64)
                    }
                    Some(p) => (p + sum / count as f64) * 0.5,
                };
                return Some(json!({ "value": merged }));
            }
            "stats" => {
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
                    for val in collect_numeric_f64(d, field, runtime) {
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
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

                // (committed_doc_count, total_doc_count, bucket_json, uncommitted_bucket_docs)
                let mut bucket_map: BTreeMap<String, (u64, u64, Value, Vec<&Value>)> =
                    BTreeMap::new();
                if let Some(arr) = existing
                    .as_ref()
                    .and_then(|v| v.get("buckets"))
                    .and_then(|v| v.as_array())
                {
                    for b in arr {
                        if let Some(k) = b.get("key").and_then(scalar_str) {
                            let c = b.get("doc_count").and_then(|v| v.as_u64()).unwrap_or(0);
                            bucket_map.insert(k, (c, c, b.clone(), Vec::new()));
                        }
                    }
                }
                for d in docs {
                    for v in collect_field_values(d, field, runtime) {
                        if let Some(k) = scalar_str(v) {
                            let entry = bucket_map.entry(k.clone()).or_insert_with(|| {
                                (0, 0, json!({ "key": k, "doc_count": 0 }), Vec::new())
                            });
                            entry.1 += 1;
                            entry.3.push(*d);
                        }
                    }
                }

                let mut buckets: Vec<(u64, String, Value)> = bucket_map
                    .into_iter()
                    .map(|(k, (committed_cnt, total_cnt, mut bval, bdocs))| {
                        if let Some(obj) = bval.as_object_mut() {
                            obj.insert("doc_count".to_string(), json!(total_cnt));
                            if let Some(sa) = sub_aggs {
                                if !bdocs.is_empty() {
                                    if let Some(Value::Object(merged_sub)) =
                                        merge_aggs_with_buffer(
                                            Some(Value::Object(obj.clone())),
                                            committed_cnt,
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
                        (total_cnt, k, bval)
                    })
                    .collect();

                buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                buckets.truncate(size);
                let out_buckets: Vec<Value> = buckets.into_iter().map(|(_, _, v)| v).collect();
                return Some(json!({
                    "doc_count_error_upper_bound": 0,
                    "sum_other_doc_count": 0,
                    "buckets": out_buckets
                }));
            }
            _ => return existing,
        }
    }
    existing
}

fn collect_numeric_f64(doc: &Value, field: &str, runtime: &IndexRuntime) -> Vec<f64> {
    collect_field_values(doc, field, runtime)
        .into_iter()
        .filter_map(parse_f64_value)
        .collect()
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

fn expand_fields(runtime: &IndexRuntime, specs: &[String]) -> Vec<(String, FieldType)> {
    if specs.is_empty() || specs.iter().any(|s| s == "*") {
        return runtime
            .mapping
            .fields
            .iter()
            .filter(|(_, ft)| matches!(ft, FieldType::Text | FieldType::Keyword))
            .map(|(k, ft)| (k.clone(), *ft))
            .collect();
    }
    let mut out = Vec::new();
    for raw in specs {
        let name = raw.split('^').next().unwrap_or(raw);
        if name.contains('*') || name.contains('?') {
            for (k, ft) in &runtime.mapping.fields {
                if wildcard_match(name, k) {
                    out.push((k.clone(), *ft));
                }
            }
        } else if let Some(ft) = runtime.mapping.field_type(name) {
            out.push((name.to_string(), ft));
        }
    }
    out
}

/// Resolves a mapped field name (including multi-fields like `title.keyword` -> `title`) to all
/// leaf values present in `doc` (traversing nested objects and arrays).
fn collect_field_values<'a>(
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
