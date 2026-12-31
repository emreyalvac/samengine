use serde_json::{Map, Value};
use tantivy::aggregation::agg_req::Aggregations;

use crate::engine::IndexRuntime;
use crate::error::{EngineError, EngineResult};
use crate::mapping::FieldType;

/// Validates Elasticsearch-compatible `aggs` / `aggregations` JSON and converts it into Tantivy's
/// `Aggregations` request structure.
///
/// Supported aggregations:
/// - Bucket: `terms`, `date_histogram`, `histogram` (including nested `aggs`)
/// - Metrics: `avg`, `min`, `max`, `sum`, `stats`
pub fn parse_and_validate_aggs(
    aggs_val: &Value,
    runtime: &IndexRuntime,
) -> EngineResult<Aggregations> {
    let normalized = validate_agg_map(aggs_val, runtime)?;
    serde_json::from_value(Value::Object(normalized)).map_err(|e| {
        EngineError::QueryParsing(format!("failed to parse aggregations request: {e}"))
    })
}

fn validate_agg_map(aggs_val: &Value, runtime: &IndexRuntime) -> EngineResult<Map<String, Value>> {
    let map = aggs_val
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("aggregations must be a JSON object".to_string()))?;

    let mut out = Map::new();
    for (agg_name, def) in map {
        let def_obj = def.as_object().ok_or_else(|| {
            EngineError::QueryParsing(format!("aggregation [{agg_name}] must be a JSON object"))
        })?;

        let mut agg_type_entry: Option<(String, &Value)> = None;
        let mut sub_aggs_val: Option<&Value> = None;

        for (k, v) in def_obj {
            if k == "aggs" || k == "aggregations" {
                if sub_aggs_val.is_some() {
                    return Err(EngineError::QueryParsing(format!(
                        "aggregation [{agg_name}] cannot specify both [aggs] and [aggregations]"
                    )));
                }
                sub_aggs_val = Some(v);
            } else if k == "meta" {
                // Kibana attaches optional metadata to aggregations; ignore safely.
            } else {
                if agg_type_entry.is_some() {
                    return Err(EngineError::QueryParsing(format!(
                        "aggregation [{agg_name}] must specify exactly one aggregation type"
                    )));
                }
                agg_type_entry = Some((k.clone(), v));
            }
        }

        let (agg_type, agg_body) = agg_type_entry.ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "aggregation [{agg_name}] is missing an aggregation type"
            ))
        })?;

        let body_obj = agg_body.as_object().ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "aggregation [{agg_name}.{agg_type}] body must be a JSON object"
            ))
        })?;

        let field = body_obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "aggregation [{agg_name}.{agg_type}] requires string parameter [field]"
                ))
            })?;

        let ftype = runtime.mapping.field_type(field).ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "aggregation [{agg_name}] references unknown field [{field}] in index [{}]",
                runtime.name
            ))
        })?;

        if !ftype.is_fast() {
            return Err(EngineError::IllegalArgument(format!(
                "aggregation [{agg_name}] cannot run on field [{field}] of type [{}]; fast field required (use keyword, numeric, or date)",
                ftype.as_str()
            )));
        }

        let mut normalized_def = Map::new();
        match agg_type.as_str() {
            "terms" => {
                let mut clean_body = Map::new();
                for (k, v) in body_obj {
                    match k.as_str() {
                        "field" | "size" | "min_doc_count" | "order" | "missing" => {
                            clean_body.insert(k.clone(), v.clone());
                        }
                        "shard_size" | "show_term_doc_count_error" | "collect_mode" => {}
                        other => {
                            return Err(EngineError::QueryParsing(format!(
                                "[terms] aggregation [{agg_name}] does not support parameter [{other}]"
                            )));
                        }
                    }
                }
                if ftype == FieldType::Boolean {
                    return Err(EngineError::IllegalArgument(format!(
                        "[terms] aggregation on boolean field [{field}] is not supported by Tantivy aggregation collector; use keyword or integer"
                    )));
                }
                normalized_def.insert("terms".to_string(), Value::Object(clean_body));
                if let Some(sub) = sub_aggs_val {
                    let validated_sub = validate_agg_map(sub, runtime)?;
                    normalized_def.insert("aggs".to_string(), Value::Object(validated_sub));
                }
            }
            "date_histogram" => {
                if ftype != FieldType::Date {
                    return Err(EngineError::IllegalArgument(format!(
                        "[date_histogram] aggregation requires a date field, but [{field}] has type [{}]",
                        ftype.as_str()
                    )));
                }
                let mut clean_body = Map::new();
                clean_body.insert("field".to_string(), Value::String(field.to_string()));

                // Normalize `fixed_interval`, `calendar_interval`, or legacy `interval` into Tantivy `fixed_interval`.
                let interval_raw = body_obj
                    .get("fixed_interval")
                    .or_else(|| body_obj.get("calendar_interval"))
                    .or_else(|| body_obj.get("interval"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("1h");
                let normalized_interval = normalize_date_interval(interval_raw);
                clean_body.insert(
                    "fixed_interval".to_string(),
                    Value::String(normalized_interval),
                );

                if let Some(mdc) = body_obj.get("min_doc_count") {
                    clean_body.insert("min_doc_count".to_string(), mdc.clone());
                }
                if let Some(eb) = body_obj.get("extended_bounds") {
                    clean_body.insert("extended_bounds".to_string(), eb.clone());
                }
                if let Some(hb) = body_obj.get("hard_bounds") {
                    clean_body.insert("hard_bounds".to_string(), hb.clone());
                }
                if let Some(off) = body_obj.get("offset") {
                    clean_body.insert("offset".to_string(), off.clone());
                }

                normalized_def.insert("date_histogram".to_string(), Value::Object(clean_body));
                if let Some(sub) = sub_aggs_val {
                    let validated_sub = validate_agg_map(sub, runtime)?;
                    normalized_def.insert("aggs".to_string(), Value::Object(validated_sub));
                }
            }
            "histogram" => {
                if !ftype.is_numeric() {
                    return Err(EngineError::IllegalArgument(format!(
                        "[histogram] aggregation requires a numeric field, but [{field}] has type [{}]",
                        ftype.as_str()
                    )));
                }
                normalized_def.insert("histogram".to_string(), agg_body.clone());
                if let Some(sub) = sub_aggs_val {
                    let validated_sub = validate_agg_map(sub, runtime)?;
                    normalized_def.insert("aggs".to_string(), Value::Object(validated_sub));
                }
            }
            "avg" | "min" | "max" | "sum" | "stats" => {
                if sub_aggs_val.is_some() {
                    return Err(EngineError::QueryParsing(format!(
                        "metric aggregation [{agg_name}] of type [{agg_type}] cannot have sub-aggregations"
                    )));
                }
                for k in body_obj.keys() {
                    if !matches!(k.as_str(), "field" | "missing") {
                        return Err(EngineError::QueryParsing(format!(
                            "[{agg_type}] aggregation [{agg_name}] does not support parameter [{k}]"
                        )));
                    }
                }
                if !ftype.is_numeric() && ftype != FieldType::Date {
                    return Err(EngineError::IllegalArgument(format!(
                        "[{agg_type}] aggregation requires a numeric or date field, but [{field}] has type [{}]",
                        ftype.as_str()
                    )));
                }
                normalized_def.insert(agg_type, agg_body.clone());
            }
            other => {
                return Err(EngineError::QueryParsing(format!(
                    "unsupported aggregation type [{other}]; supported types are: terms, date_histogram, histogram, avg, min, max, sum, stats"
                )));
            }
        }

        out.insert(agg_name.clone(), Value::Object(normalized_def));
    }

    Ok(out)
}

/// Converts Elasticsearch calendar interval shorthands (`1M`, `1w`, `1y`, `day`, `hour`, etc.)
/// into Tantivy's supported `fixed_interval` units (`ms`, `s`, `m`, `h`, `d`).
pub(crate) fn normalize_date_interval(raw: &str) -> String {
    match raw.trim() {
        "second" => "1s".to_string(),
        "minute" => "1m".to_string(),
        "hour" => "1h".to_string(),
        "day" => "1d".to_string(),
        "week" | "1w" => "7d".to_string(),
        "month" | "1M" => "30d".to_string(),
        "quarter" | "1q" => "90d".to_string(),
        "year" | "1y" => "365d".to_string(),
        other => {
            if let Some(num) = other.strip_suffix('w') {
                if let Ok(n) = num.parse::<u64>() {
                    return format!("{}d", n.saturating_mul(7));
                }
            }
            if let Some(num) = other.strip_suffix('M') {
                if let Ok(n) = num.parse::<u64>() {
                    return format!("{}d", n.saturating_mul(30));
                }
            }
            if let Some(num) = other.strip_suffix('y') {
                if let Ok(n) = num.parse::<u64>() {
                    return format!("{}d", n.saturating_mul(365));
                }
            }
            other.to_string()
        }
    }
}

/// Parses an Elasticsearch/Tantivy fixed date interval string into milliseconds.
pub(crate) fn parse_date_interval_ms(raw: &str) -> Option<i64> {
    let norm = normalize_date_interval(raw);
    let s = norm.trim();
    if let Some(n) = s.strip_suffix("ms") {
        return n.parse::<i64>().ok().filter(|&v| v > 0);
    }
    let unit_pos = s.find(|c: char| !c.is_ascii_digit())?;
    let amount: i64 = s[..unit_pos].parse().ok().filter(|&v| v > 0)?;
    let unit_ms: i64 = match &s[unit_pos..] {
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => return None,
    };
    amount.checked_mul(unit_ms)
}
