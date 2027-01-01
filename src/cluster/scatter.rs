//! Distributed scatter-gather search & aggregation merging across shards.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::dsl::sort::SortOrder;
use crate::dsl::ParsedSearchRequest;
use crate::models::{HitsEnvelope, SearchHit, SearchResponse, ShardsInfo, TotalHits};

/// Merges per-shard `SearchResponse`s into a single globally sorted, paginated, and aggregated
/// Elasticsearch-compatible `SearchResponse`.
pub fn merge_shard_search_responses(
    shard_responses: Vec<SearchResponse>,
    total_shards: u32,
    failed_shards: u32,
    req: &ParsedSearchRequest,
    start: Instant,
) -> SearchResponse {
    let successful = shard_responses.len() as u32;
    let mut total_hits: u64 = 0;
    let mut max_score: Option<f32> = None;
    let mut all_hits: Vec<SearchHit> = Vec::new();
    let mut shard_aggs: Vec<(Value, u64)> = Vec::new();

    for resp in shard_responses {
        let shard_count = resp.hits.total.value;
        total_hits = total_hits.saturating_add(shard_count);
        if let Some(ms) = resp.hits.max_score {
            max_score = Some(max_score.map_or(ms, |cur| cur.max(ms)));
        }
        all_hits.extend(resp.hits.hits);
        if let Some(aggs) = resp.aggregations {
            shard_aggs.push((aggs, shard_count));
        }
    }

    let sort_orders = extract_sort_orders(req.sort_raw.as_ref());
    if sort_orders.is_empty() {
        all_hits.sort_by(|a, b| {
            b._score
                .unwrap_or(0.0)
                .total_cmp(&a._score.unwrap_or(0.0))
                .then_with(|| a._id.cmp(&b._id))
        });
    } else {
        all_hits.sort_by(|a, b| {
            let sa = a.sort.as_deref().unwrap_or(&[]);
            let sb = b.sort.as_deref().unwrap_or(&[]);
            for (idx, &ord) in sort_orders.iter().enumerate() {
                let va = sa.get(idx);
                let vb = sb.get(idx);
                let cmp = cmp_sort_json(va, vb, ord);
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            b._score
                .unwrap_or(0.0)
                .total_cmp(&a._score.unwrap_or(0.0))
                .then_with(|| a._id.cmp(&b._id))
        });
    }

    let sliced = if req.from >= all_hits.len() || req.size == 0 {
        Vec::new()
    } else {
        let end = req.from.saturating_add(req.size).min(all_hits.len());
        all_hits.drain(req.from..end).collect()
    };

    let merged_aggs = match (req.aggs_raw.as_ref(), shard_aggs.is_empty()) {
        (Some(spec), false) => merge_aggs_across_shards(&shard_aggs, spec),
        (None, false) => shard_aggs.into_iter().next().map(|(v, _)| v),
        _ => None,
    };

    SearchResponse {
        took: start.elapsed().as_millis() as u64,
        timed_out: false,
        _shards: ShardsInfo {
            total: total_shards,
            successful,
            skipped: 0,
            failed: failed_shards,
        },
        hits: HitsEnvelope {
            total: TotalHits {
                value: total_hits,
                relation: "eq".to_string(),
            },
            max_score,
            hits: sliced,
        },
        aggregations: merged_aggs,
    }
}

fn extract_sort_orders(sort_raw: Option<&Value>) -> Vec<SortOrder> {
    let Some(val) = sort_raw else {
        return Vec::new();
    };
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        other => vec![other],
    };
    let mut orders = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(s) => {
                if s == "_score" {
                    orders.push(SortOrder::Desc);
                } else {
                    orders.push(SortOrder::Asc);
                }
            }
            Value::Object(map) => {
                if let Some((field, spec)) = map.iter().next() {
                    let ord = match spec {
                        Value::String(dir) => {
                            if dir.eq_ignore_ascii_case("desc") {
                                SortOrder::Desc
                            } else {
                                SortOrder::Asc
                            }
                        }
                        Value::Object(inner) => match inner.get("order").and_then(|v| v.as_str()) {
                            Some(dir) if dir.eq_ignore_ascii_case("desc") => SortOrder::Desc,
                            Some(_) => SortOrder::Asc,
                            None => {
                                if field == "_score" {
                                    SortOrder::Desc
                                } else {
                                    SortOrder::Asc
                                }
                            }
                        },
                        _ => {
                            if field == "_score" {
                                SortOrder::Desc
                            } else {
                                SortOrder::Asc
                            }
                        }
                    };
                    orders.push(ord);
                }
            }
            _ => {}
        }
    }
    orders
}

fn cmp_sort_json(a: Option<&Value>, b: Option<&Value>, order: SortOrder) -> Ordering {
    let a_null = matches!(a, None | Some(Value::Null));
    let b_null = matches!(b, None | Some(Value::Null));
    match (a_null, b_null) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater, // missing/null always sorts last
        (false, true) => return Ordering::Less,
        (false, false) => {}
    }

    let va = a.unwrap();
    let vb = b.unwrap();
    let raw = match (va, vb) {
        (Value::Number(na), Value::Number(nb)) => na
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&nb.as_f64().unwrap_or(0.0)),
        (Value::String(sa), Value::String(sb)) => sa.cmp(sb),
        (Value::Bool(ba), Value::Bool(bb)) => ba.cmp(bb),
        _ => va.to_string().cmp(&vb.to_string()),
    };

    match order {
        SortOrder::Asc => raw,
        SortOrder::Desc => raw.reverse(),
    }
}

/// Merges per-shard aggregation JSON objects across all responding shards.
pub fn merge_aggs_across_shards(shard_aggs: &[(Value, u64)], aggs_spec: &Value) -> Option<Value> {
    let spec_obj = aggs_spec.as_object()?;
    let mut out = Map::new();

    for (agg_name, agg_def) in spec_obj {
        let Some(def_obj) = agg_def.as_object() else {
            continue;
        };
        let parts: Vec<(&Value, u64)> = shard_aggs
            .iter()
            .filter_map(|(root, doc_cnt)| root.get(agg_name).map(|v| (v, *doc_cnt)))
            .collect();
        if parts.is_empty() {
            continue;
        }
        if let Some(merged) = merge_single_agg_across_shards(&parts, def_obj) {
            out.insert(agg_name.clone(), merged);
        }
    }

    Some(Value::Object(out))
}

fn merge_single_agg_across_shards(
    parts: &[(&Value, u64)],
    def_obj: &Map<String, Value>,
) -> Option<Value> {
    for (agg_type, params) in def_obj {
        if agg_type == "aggs" || agg_type == "aggregations" {
            continue;
        }
        match agg_type.as_str() {
            "min" => {
                let mut cur: Option<f64> = None;
                for (v, _) in parts {
                    if let Some(x) = v.get("value").and_then(|n| n.as_f64()) {
                        cur = Some(cur.map_or(x, |c| c.min(x)));
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "max" => {
                let mut cur: Option<f64> = None;
                for (v, _) in parts {
                    if let Some(x) = v.get("value").and_then(|n| n.as_f64()) {
                        cur = Some(cur.map_or(x, |c| c.max(x)));
                    }
                }
                return Some(json!({ "value": cur }));
            }
            "sum" => {
                let mut total = 0.0f64;
                for (v, _) in parts {
                    if let Some(x) = v.get("value").and_then(|n| n.as_f64()) {
                        total += x;
                    }
                }
                return Some(json!({ "value": total }));
            }
            "avg" => {
                let mut weighted_sum = 0.0f64;
                let mut total_weight = 0u64;
                let mut fallback_sum = 0.0f64;
                let mut fallback_n = 0u64;
                for (v, weight) in parts {
                    if let Some(avg_val) = v.get("value").and_then(|n| n.as_f64()) {
                        if *weight > 0 {
                            weighted_sum += avg_val * (*weight as f64);
                            total_weight += *weight;
                        }
                        fallback_sum += avg_val;
                        fallback_n += 1;
                    }
                }
                let merged = if total_weight > 0 {
                    Some(weighted_sum / total_weight as f64)
                } else if fallback_n > 0 {
                    Some(fallback_sum / fallback_n as f64)
                } else {
                    None
                };
                return Some(json!({ "value": merged }));
            }
            "stats" => {
                let mut count = 0u64;
                let mut sum = 0.0f64;
                let mut min: Option<f64> = None;
                let mut max: Option<f64> = None;
                for (v, _) in parts {
                    count += v.get("count").and_then(|n| n.as_u64()).unwrap_or(0);
                    sum += v.get("sum").and_then(|n| n.as_f64()).unwrap_or(0.0);
                    if let Some(mn) = v.get("min").and_then(|n| n.as_f64()) {
                        min = Some(min.map_or(mn, |c| c.min(mn)));
                    }
                    if let Some(mx) = v.get("max").and_then(|n| n.as_f64()) {
                        max = Some(max.map_or(mx, |c| c.max(mx)));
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
            "terms" | "histogram" | "date_histogram" => {
                let is_terms = agg_type == "terms";
                let size = params
                    .get("size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10) as usize;
                let sub_aggs = def_obj.get("aggs").or_else(|| def_obj.get("aggregations"));

                // key_str -> (raw_key_json, key_as_string, total_doc_count, vec of (bucket_json, shard_bucket_doc_count))
                let mut bucket_map: BTreeMap<String, (Value, Option<Value>, u64, Vec<(Value, u64)>)> =
                    BTreeMap::new();

                for (v, _) in parts {
                    if let Some(arr) = v.get("buckets").and_then(|b| b.as_array()) {
                        for b in arr {
                            let Some(key_val) = b.get("key") else {
                                continue;
                            };
                            let key_str = match key_val {
                                Value::String(s) => s.clone(),
                                Value::Number(n) => n.to_string(),
                                Value::Bool(bl) => bl.to_string(),
                                other => other.to_string(),
                            };
                            let dc = b.get("doc_count").and_then(|n| n.as_u64()).unwrap_or(0);
                            let kas = b.get("key_as_string").cloned();
                            let entry = bucket_map.entry(key_str).or_insert_with(|| {
                                (key_val.clone(), kas.clone(), 0, Vec::new())
                            });
                            if entry.1.is_none() && kas.is_some() {
                                entry.1 = kas;
                            }
                            entry.2 += dc;
                            entry.3.push((b.clone(), dc));
                        }
                    }
                }

                let mut merged_buckets: Vec<(u64, String, Value)> = bucket_map
                    .into_iter()
                    .map(|(k_str, (raw_key, kas, total_dc, shard_buckets))| {
                        let mut bobj = Map::new();
                        bobj.insert("key".to_string(), raw_key);
                        if let Some(kas_v) = kas {
                            bobj.insert("key_as_string".to_string(), kas_v);
                        }
                        bobj.insert("doc_count".to_string(), json!(total_dc));
                        if let Some(sa) = sub_aggs {
                            if let Some(Value::Object(merged_sub)) =
                                merge_aggs_across_shards(&shard_buckets, sa)
                            {
                                for (sk, sv) in merged_sub {
                                    bobj.insert(sk, sv);
                                }
                            }
                        }
                        (total_dc, k_str, Value::Object(bobj))
                    })
                    .collect();

                if is_terms {
                    merged_buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    merged_buckets.truncate(size);
                    let out: Vec<Value> = merged_buckets.into_iter().map(|(_, _, v)| v).collect();
                    return Some(json!({
                        "doc_count_error_upper_bound": 0,
                        "sum_other_doc_count": 0,
                        "buckets": out
                    }));
                } else {
                    // histogram / date_histogram sorted by numeric key ascending
                    merged_buckets.sort_by(|a, b| {
                        let ka = a.2.get("key").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let kb = b.2.get("key").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        ka.total_cmp(&kb)
                    });
                    let out: Vec<Value> = merged_buckets.into_iter().map(|(_, _, v)| v).collect();
                    return Some(json!({ "buckets": out }));
                }
            }
            _ => return parts.first().map(|(v, _)| (*v).clone()),
        }
    }
    parts.first().map(|(v, _)| (*v).clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merge_shard_aggs_exact_weighted_avg_and_terms() {
        let spec = json!({
            "max_p": { "max": { "field": "price" } },
            "sum_p": { "sum": { "field": "price" } },
            "avg_p": { "avg": { "field": "price" } },
            "by_cat": {
                "terms": { "field": "category", "size": 5 },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            }
        });

        // Shard 0: 3 docs, avg=100 (sum=300), books=2 (avg 120), hw=1 (avg 60)
        let s0 = json!({
            "max_p": { "value": 150.0 },
            "sum_p": { "value": 300.0 },
            "avg_p": { "value": 100.0 },
            "by_cat": {
                "buckets": [
                    { "key": "books", "doc_count": 2, "avg_price": { "value": 120.0 } },
                    { "key": "hw", "doc_count": 1, "avg_price": { "value": 60.0 } }
                ]
            }
        });
        // Shard 1: 1 doc, avg=20 (sum=20), books=1 (avg 20)
        let s1 = json!({
            "max_p": { "value": 20.0 },
            "sum_p": { "value": 20.0 },
            "avg_p": { "value": 20.0 },
            "by_cat": {
                "buckets": [
                    { "key": "books", "doc_count": 1, "avg_price": { "value": 20.0 } }
                ]
            }
        });

        let merged = merge_aggs_across_shards(&[(s0, 3), (s1, 1)], &spec).unwrap();
        assert_eq!(merged["max_p"]["value"], 150.0);
        assert_eq!(merged["sum_p"]["value"], 320.0);
        // Weighted avg: (3*100 + 1*20) / 4 = 80.0
        assert!((merged["avg_p"]["value"].as_f64().unwrap() - 80.0).abs() < 1e-9);
        let books = &merged["by_cat"]["buckets"][0];
        assert_eq!(books["key"], "books");
        assert_eq!(books["doc_count"], 3);
        // Weighted books avg: (2*120 + 1*20) / 3 = 86.666666...
        assert!((books["avg_price"]["value"].as_f64().unwrap() - (260.0 / 3.0)).abs() < 1e-9);
    }
}
