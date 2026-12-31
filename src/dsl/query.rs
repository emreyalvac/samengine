use std::ops::Bound;

use serde_json::{Map, Value};
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, ConstScoreQuery, EmptyQuery, EnableScoring, Explanation,
    Occur, PhrasePrefixQuery, PhraseQuery, Query, RangeQuery, RegexQuery, Scorer, TermQuery,
    TermSetQuery, Weight,
};
use tantivy::schema::{IndexRecordOption, Type};
use tantivy::{DocId, DocSet, Score, SegmentReader, Term, TERMINATED};

use crate::engine::IndexRuntime;
use crate::error::{EngineError, EngineResult};
use crate::mapping::{
    parse_bool_value, parse_date_value, parse_f64_value, parse_i64_value, FieldType,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchOperator {
    Or,
    And,
}

#[derive(Debug, Clone)]
pub enum QueryNode {
    MatchAll {
        boost: Option<f32>,
    },
    MatchNone,
    Match {
        field: String,
        query: Value,
        operator: MatchOperator,
        boost: Option<f32>,
    },
    MatchPhrase {
        field: String,
        query: String,
        boost: Option<f32>,
    },
    MatchPhrasePrefix {
        field: String,
        query: String,
        boost: Option<f32>,
    },
    MultiMatch {
        query: String,
        fields: Vec<String>,
        operator: MatchOperator,
        boost: Option<f32>,
    },
    Term {
        field: String,
        value: Value,
        boost: Option<f32>,
    },
    Terms {
        field: String,
        values: Vec<Value>,
        boost: Option<f32>,
    },
    Ids {
        values: Vec<String>,
        boost: Option<f32>,
    },
    Prefix {
        field: String,
        value: String,
        boost: Option<f32>,
    },
    Wildcard {
        field: String,
        value: String,
        boost: Option<f32>,
    },
    QueryString {
        query: String,
        fields: Vec<String>,
        operator: MatchOperator,
        boost: Option<f32>,
    },
    Range {
        field: String,
        gt: Option<Value>,
        gte: Option<Value>,
        lt: Option<Value>,
        lte: Option<Value>,
        boost: Option<f32>,
    },
    Bool {
        must: Vec<QueryNode>,
        filter: Vec<QueryNode>,
        should: Vec<QueryNode>,
        must_not: Vec<QueryNode>,
        minimum_should_match: Option<usize>,
        boost: Option<f32>,
    },
    Nested {
        query: Box<QueryNode>,
    },
    Exists {
        field: String,
    },
}

pub fn parse_query(value: &Value) -> EngineResult<QueryNode> {
    let obj = value
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("query must be a JSON object".to_string()))?;
    if obj.is_empty() {
        return Err(EngineError::QueryParsing(
            "query object must not be empty".to_string(),
        ));
    }
    if obj.len() > 1 {
        return Err(EngineError::QueryParsing(
            "query object must contain exactly one query type".to_string(),
        ));
    }

    let (query_type, body) = obj.iter().next().unwrap();
    match query_type.as_str() {
        "match_all" => parse_match_all(body),
        "match_none" => Ok(QueryNode::MatchNone),
        "match" => parse_match(body),
        "match_phrase" => parse_match_phrase(body, false),
        "match_phrase_prefix" => parse_match_phrase(body, true),
        "multi_match" => parse_multi_match(body),
        "term" => parse_term(body),
        "terms" => parse_terms(body),
        "ids" => parse_ids(body),
        "prefix" => parse_prefix(body),
        "wildcard" => parse_wildcard(body),
        "query_string" | "simple_query_string" => parse_query_string(body),
        "range" => parse_range(body),
        "bool" => parse_bool(body),
        "nested" => parse_nested(body),
        "exists" => parse_exists(body),
        other => Err(EngineError::QueryParsing(format!(
            "unsupported query type [{other}]; supported types are: match_all, match_none, match, match_phrase, multi_match, term, terms, ids, prefix, wildcard, query_string, simple_query_string, range, bool, nested, exists"
        ))),
    }
}

fn parse_boost(map: &Map<String, Value>) -> EngineResult<Option<f32>> {
    match map.get("boost") {
        None => Ok(None),
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| EngineError::QueryParsing("boost must be a number".to_string()))?;
            if f < 0.0 {
                return Err(EngineError::QueryParsing(
                    "boost must be non-negative".to_string(),
                ));
            }
            Ok(Some(f as f32))
        }
    }
}

fn parse_match_all(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("match_all body must be a JSON object".to_string()))?;
    for k in obj.keys() {
        if k != "boost" {
            return Err(EngineError::QueryParsing(format!(
                "[match_all] query does not support parameter [{k}]"
            )));
        }
    }
    Ok(QueryNode::MatchAll {
        boost: parse_boost(obj)?,
    })
}

fn parse_operator(v: &Value, ctx: &str) -> EngineResult<MatchOperator> {
    let op_str = v.as_str().ok_or_else(|| {
        EngineError::QueryParsing(format!("[{ctx}] operator must be \"or\" or \"and\""))
    })?;
    match op_str.to_ascii_lowercase().as_str() {
        "or" => Ok(MatchOperator::Or),
        "and" => Ok(MatchOperator::And),
        other => Err(EngineError::QueryParsing(format!(
            "[{ctx}] unsupported operator [{other}]; expected \"or\" or \"and\""
        ))),
    }
}

fn parse_match(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("match query body must be a JSON object".to_string()))?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "match query must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    match spec {
        Value::Object(spec_map) => {
            let mut query_val = None;
            let mut operator = MatchOperator::Or;
            let mut boost = None;
            for (k, v) in spec_map {
                match k.as_str() {
                    "query" => query_val = Some(v.clone()),
                    "operator" => operator = parse_operator(v, "match")?,
                    "boost" => boost = parse_boost(spec_map)?,
                    "type" | "lenient" | "zero_terms_query" | "analyzer" => {}
                    other => {
                        return Err(EngineError::QueryParsing(format!(
                            "[match] query does not support parameter [{other}]"
                        )));
                    }
                }
            }
            let query = query_val.ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "[match] query on field [{field}] is missing required parameter [query]"
                ))
            })?;
            Ok(QueryNode::Match {
                field: field.clone(),
                query,
                operator,
                boost,
            })
        }
        Value::String(_) | Value::Number(_) | Value::Bool(_) => Ok(QueryNode::Match {
            field: field.clone(),
            query: spec.clone(),
            operator: MatchOperator::Or,
            boost: None,
        }),
        _ => Err(EngineError::QueryParsing(format!(
            "[match] query on field [{field}] expects a scalar value or object"
        ))),
    }
}

fn parse_match_phrase(body: &Value, is_prefix: bool) -> EngineResult<QueryNode> {
    let ctx = if is_prefix {
        "match_phrase_prefix"
    } else {
        "match_phrase"
    };
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing(format!("{ctx} body must be a JSON object"))
    })?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(format!(
            "{ctx} must target exactly one field"
        )));
    }
    let (field, spec) = obj.iter().next().unwrap();
    let (query, boost) = match spec {
        Value::String(s) => (s.clone(), None),
        Value::Object(map) => {
            let q = map
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "[{ctx}] on [{field}] requires string [query]"
                    ))
                })?
                .to_string();
            (q, parse_boost(map)?)
        }
        _ => {
            return Err(EngineError::QueryParsing(format!(
                "[{ctx}] on [{field}] expects a string or object"
            )));
        }
    };
    if is_prefix {
        Ok(QueryNode::MatchPhrasePrefix {
            field: field.clone(),
            query,
            boost,
        })
    } else {
        Ok(QueryNode::MatchPhrase {
            field: field.clone(),
            query,
            boost,
        })
    }
}

fn parse_multi_match(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("multi_match body must be a JSON object".to_string())
    })?;
    let query = obj
        .get("query")
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .ok_or_else(|| {
            EngineError::QueryParsing("[multi_match] requires parameter [query]".to_string())
        })?;
    let fields = obj
        .get("fields")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let operator = match obj.get("operator") {
        Some(v) => parse_operator(v, "multi_match")?,
        None => MatchOperator::Or,
    };
    Ok(QueryNode::MultiMatch {
        query,
        fields,
        operator,
        boost: parse_boost(obj)?,
    })
}

fn parse_term(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("term query body must be a JSON object".to_string()))?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "term query must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    match spec {
        Value::Object(spec_map) => {
            let mut val = None;
            let mut boost = None;
            for (k, v) in spec_map {
                match k.as_str() {
                    "value" => val = Some(v.clone()),
                    "boost" => boost = parse_boost(spec_map)?,
                    "case_insensitive" => {}
                    other => {
                        return Err(EngineError::QueryParsing(format!(
                            "[term] query does not support parameter [{other}]"
                        )));
                    }
                }
            }
            let value = val.ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "[term] query on field [{field}] is missing required parameter [value]"
                ))
            })?;
            Ok(QueryNode::Term {
                field: field.clone(),
                value,
                boost,
            })
        }
        Value::String(_) | Value::Number(_) | Value::Bool(_) => Ok(QueryNode::Term {
            field: field.clone(),
            value: spec.clone(),
            boost: None,
        }),
        _ => Err(EngineError::QueryParsing(format!(
            "[term] query on field [{field}] expects a scalar value or object"
        ))),
    }
}

fn parse_terms(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("terms query body must be a JSON object".to_string()))?;
    let mut target_field: Option<(String, Vec<Value>)> = None;
    let mut boost = None;

    for (k, v) in obj {
        if k == "boost" {
            boost = parse_boost(obj)?;
            continue;
        }
        if target_field.is_some() {
            return Err(EngineError::QueryParsing(
                "terms query must target exactly one field".to_string(),
            ));
        }
        let arr = v.as_array().ok_or_else(|| {
            EngineError::QueryParsing(format!(
                "[terms] query on field [{k}] expects an array of values"
            ))
        })?;
        target_field = Some((k.clone(), arr.clone()));
    }

    let (field, values) = target_field.ok_or_else(|| {
        EngineError::QueryParsing("terms query must specify a target field".to_string())
    })?;

    Ok(QueryNode::Terms {
        field,
        values,
        boost,
    })
}

fn parse_ids(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("ids query body must be a JSON object".to_string()))?;
    let values = obj
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| EngineError::QueryParsing("[ids] requires array [values]".to_string()))?
        .iter()
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .collect();
    Ok(QueryNode::Ids {
        values,
        boost: parse_boost(obj)?,
    })
}

fn parse_prefix(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("prefix query body must be a JSON object".to_string())
    })?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "prefix query must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    match spec {
        Value::String(s) => Ok(QueryNode::Prefix {
            field: field.clone(),
            value: s.clone(),
            boost: None,
        }),
        Value::Object(map) => {
            let val = map
                .get("value")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "[prefix] query on [{field}] requires string [value]"
                    ))
                })?
                .to_string();
            Ok(QueryNode::Prefix {
                field: field.clone(),
                value: val,
                boost: parse_boost(map)?,
            })
        }
        _ => Err(EngineError::QueryParsing(format!(
            "[prefix] query on [{field}] expects a string or object"
        ))),
    }
}

fn parse_wildcard(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("wildcard query body must be a JSON object".to_string())
    })?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "wildcard query must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    match spec {
        Value::String(s) => Ok(QueryNode::Wildcard {
            field: field.clone(),
            value: s.clone(),
            boost: None,
        }),
        Value::Object(map) => {
            let val = map
                .get("value")
                .or_else(|| map.get("wildcard"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "[wildcard] query on [{field}] requires string [value]"
                    ))
                })?
                .to_string();
            Ok(QueryNode::Wildcard {
                field: field.clone(),
                value: val,
                boost: parse_boost(map)?,
            })
        }
        _ => Err(EngineError::QueryParsing(format!(
            "[wildcard] query on [{field}] expects a string or object"
        ))),
    }
}

fn parse_query_string(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("query_string body must be a JSON object".to_string())
    })?;
    let query = obj
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("*")
        .to_string();
    let mut fields = obj
        .get("fields")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if fields.is_empty() {
        if let Some(df) = obj.get("default_field").and_then(|v| v.as_str()) {
            fields.push(df.to_string());
        }
    }
    let operator = match obj.get("default_operator") {
        Some(v) => parse_operator(v, "query_string")?,
        None => MatchOperator::Or,
    };
    Ok(QueryNode::QueryString {
        query,
        fields,
        operator,
        boost: parse_boost(obj)?,
    })
}

fn parse_range(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("range query body must be a JSON object".to_string()))?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "range query must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    let spec_map = spec.as_object().ok_or_else(|| {
        EngineError::QueryParsing(format!(
            "[range] query on field [{field}] must be a JSON object"
        ))
    })?;

    let mut gt = None;
    let mut gte = None;
    let mut lt = None;
    let mut lte = None;
    let mut boost = None;

    for (k, v) in spec_map {
        match k.as_str() {
            "gt" => gt = Some(v.clone()),
            "gte" => gte = Some(v.clone()),
            "lt" => lt = Some(v.clone()),
            "lte" => lte = Some(v.clone()),
            "boost" => boost = parse_boost(spec_map)?,
            "format" | "time_zone" | "relation" => {}
            other => {
                return Err(EngineError::QueryParsing(format!(
                    "[range] query does not support parameter [{other}]"
                )));
            }
        }
    }

    if gt.is_some() && gte.is_some() {
        return Err(EngineError::QueryParsing(
            "[range] query cannot specify both [gt] and [gte]".to_string(),
        ));
    }
    if lt.is_some() && lte.is_some() {
        return Err(EngineError::QueryParsing(
            "[range] query cannot specify both [lt] and [lte]".to_string(),
        ));
    }
    if gt.is_none() && gte.is_none() && lt.is_none() && lte.is_none() {
        return Err(EngineError::QueryParsing(format!(
            "[range] query on field [{field}] must specify at least one of gt, gte, lt, lte"
        )));
    }

    Ok(QueryNode::Range {
        field: field.clone(),
        gt,
        gte,
        lt,
        lte,
        boost,
    })
}

fn parse_clause_list(v: &Value, clause_name: &str) -> EngineResult<Vec<QueryNode>> {
    match v {
        Value::Array(arr) => arr.iter().map(parse_query).collect(),
        Value::Object(_) => Ok(vec![parse_query(v)?]),
        _ => Err(EngineError::QueryParsing(format!(
            "[bool.{clause_name}] must be a query object or array of query objects"
        ))),
    }
}

fn parse_bool(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("bool query body must be a JSON object".to_string()))?;

    let mut must = Vec::new();
    let mut filter = Vec::new();
    let mut should = Vec::new();
    let mut must_not = Vec::new();
    let mut minimum_should_match = None;
    let mut boost = None;

    for (k, v) in obj {
        match k.as_str() {
            "must" => must = parse_clause_list(v, "must")?,
            "filter" => filter = parse_clause_list(v, "filter")?,
            "should" => should = parse_clause_list(v, "should")?,
            "must_not" => must_not = parse_clause_list(v, "must_not")?,
            "minimum_should_match" => {
                let n = match v {
                    Value::Number(num) => num.as_u64().ok_or_else(|| {
                        EngineError::QueryParsing(
                            "[bool.minimum_should_match] must be a non-negative integer"
                                .to_string(),
                        )
                    })? as usize,
                    Value::String(s) => s.trim().parse::<usize>().map_err(|_| {
                        EngineError::QueryParsing(format!(
                            "[bool.minimum_should_match] unsupported value [{s}]; expected a non-negative integer"
                        ))
                    })?,
                    _ => {
                        return Err(EngineError::QueryParsing(
                            "[bool.minimum_should_match] must be a non-negative integer"
                                .to_string(),
                        ));
                    }
                };
                minimum_should_match = Some(n);
            }
            "boost" => boost = parse_boost(obj)?,
            "adjust_pure_negative" | "_name" => {}
            other => {
                return Err(EngineError::QueryParsing(format!(
                    "[bool] query does not support parameter [{other}]"
                )));
            }
        }
    }

    Ok(QueryNode::Bool {
        must,
        filter,
        should,
        must_not,
        minimum_should_match,
        boost,
    })
}

fn parse_nested(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("nested query body must be a JSON object".to_string())
    })?;
    let inner = obj.get("query").ok_or_else(|| {
        EngineError::QueryParsing("[nested] query requires parameter [query]".to_string())
    })?;
    Ok(QueryNode::Nested {
        query: Box::new(parse_query(inner)?),
    })
}

fn parse_exists(body: &Value) -> EngineResult<QueryNode> {
    let obj = body
        .as_object()
        .ok_or_else(|| EngineError::QueryParsing("exists query body must be a JSON object".to_string()))?;
    for k in obj.keys() {
        if k != "field" && k != "boost" {
            return Err(EngineError::QueryParsing(format!(
                "[exists] query does not support parameter [{k}]"
            )));
        }
    }
    let field = obj
        .get("field")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            EngineError::QueryParsing("[exists] query requires string parameter [field]".to_string())
        })?;
    Ok(QueryNode::Exists {
        field: field.to_string(),
    })
}

pub fn build_tantivy_query(
    node: &QueryNode,
    runtime: &IndexRuntime,
) -> EngineResult<Box<dyn Query>> {
    match node {
        QueryNode::MatchAll { boost } => Ok(apply_boost(Box::new(AllQuery), *boost)),
        QueryNode::MatchNone => Ok(Box::new(EmptyQuery)),

        QueryNode::Match {
            field,
            query,
            operator,
            boost,
        } => {
            if field == "_id" {
                let s = scalar_to_string(query)?;
                let term = Term::from_field_text(runtime.handles.id_field, &s);
                return Ok(apply_boost(
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                    *boost,
                ));
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];
            let built = build_field_match_query(runtime, handle, field, ftype, query, *operator)?;
            Ok(apply_boost(built, *boost))
        }

        QueryNode::MatchPhrase {
            field,
            query,
            boost,
        } => {
            if field == "_id" {
                let term = Term::from_field_text(runtime.handles.id_field, query);
                return Ok(apply_boost(
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                    *boost,
                ));
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];
            let built: Box<dyn Query> = match ftype {
                FieldType::Text => {
                    let tokens = tokenize_text(runtime, handle, query)?;
                    if tokens.is_empty() {
                        Box::new(EmptyQuery)
                    } else if tokens.len() == 1 {
                        Box::new(TermQuery::new(
                            Term::from_field_text(handle, &tokens[0]),
                            IndexRecordOption::WithFreqs,
                        ))
                    } else {
                        let terms: Vec<Term> = tokens
                            .iter()
                            .map(|t| Term::from_field_text(handle, t))
                            .collect();
                        Box::new(PhraseQuery::new(terms))
                    }
                }
                _ => {
                    let term = value_to_term(handle, field, ftype, &Value::String(query.clone()))?;
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                }
            };
            Ok(apply_boost(built, *boost))
        }

        QueryNode::MatchPhrasePrefix {
            field,
            query,
            boost,
        } => {
            if field == "_id" {
                let pattern = format!("{}.*", escape_regex(query));
                let rq = RegexQuery::from_pattern(&pattern, runtime.handles.id_field)
                    .map_err(|e| EngineError::QueryParsing(format!("invalid prefix pattern: {e}")))?;
                return Ok(apply_boost(Box::new(rq), *boost));
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];
            let built: Box<dyn Query> = match ftype {
                FieldType::Text => {
                    let tokens = tokenize_text(runtime, handle, query)?;
                    if tokens.is_empty() {
                        Box::new(EmptyQuery)
                    } else {
                        let terms: Vec<Term> = tokens
                            .iter()
                            .map(|t| Term::from_field_text(handle, t))
                            .collect();
                        Box::new(PhrasePrefixQuery::new(terms))
                    }
                }
                FieldType::Keyword => {
                    let pattern = format!("{}.*", escape_regex(query));
                    let rq = RegexQuery::from_pattern(&pattern, handle).map_err(|e| {
                        EngineError::QueryParsing(format!("invalid prefix pattern: {e}"))
                    })?;
                    Box::new(rq)
                }
                _ => {
                    let term = value_to_term(handle, field, ftype, &Value::String(query.clone()))?;
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                }
            };
            Ok(apply_boost(built, *boost))
        }

        QueryNode::MultiMatch {
            query,
            fields,
            operator,
            boost,
        } => {
            let target_fields = expand_query_fields_best_effort(runtime, fields);
            if target_fields.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            let qval = Value::String(query.clone());
            for (fname, ftype, fboost) in target_fields {
                if let Some(&handle) = runtime.handles.fields.get(&fname) {
                    if let Ok(q) =
                        build_field_match_query(runtime, handle, &fname, ftype, &qval, *operator)
                    {
                        clauses.push((Occur::Should, apply_boost(q, fboost)));
                    }
                }
            }
            if clauses.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            Ok(apply_boost(Box::new(BooleanQuery::new(clauses)), *boost))
        }

        QueryNode::Term {
            field,
            value,
            boost,
        } => {
            if field == "_id" {
                let s = scalar_to_string(value)?;
                let term = Term::from_field_text(runtime.handles.id_field, &s);
                return Ok(apply_boost(
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                    *boost,
                ));
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];
            let term = value_to_term(handle, field, ftype, value)?;
            let tq: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
            Ok(apply_boost(tq, *boost))
        }

        QueryNode::Terms {
            field,
            values,
            boost,
        } => {
            if values.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            if field == "_id" {
                let mut terms = Vec::with_capacity(values.len());
                for v in values {
                    let s = scalar_to_string(v)?;
                    terms.push(Term::from_field_text(runtime.handles.id_field, &s));
                }
                return Ok(apply_boost(Box::new(TermSetQuery::new(terms)), *boost));
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];
            let mut terms = Vec::with_capacity(values.len());
            for v in values {
                terms.push(value_to_term(handle, field, ftype, v)?);
            }
            let q: Box<dyn Query> = Box::new(TermSetQuery::new(terms));
            Ok(apply_boost(q, *boost))
        }

        QueryNode::Ids { values, boost } => {
            if values.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            let terms: Vec<Term> = values
                .iter()
                .map(|id| Term::from_field_text(runtime.handles.id_field, id))
                .collect();
            Ok(apply_boost(Box::new(TermSetQuery::new(terms)), *boost))
        }

        QueryNode::Prefix {
            field,
            value,
            boost,
        } => {
            let (handle, is_text) = if field == "_id" {
                (runtime.handles.id_field, false)
            } else {
                let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                    return Ok(Box::new(EmptyQuery));
                };
                if !matches!(ftype, FieldType::Text | FieldType::Keyword) {
                    return Err(EngineError::IllegalArgument(format!(
                        "[prefix] query requires a text or keyword field, got [{}]",
                        ftype.as_str()
                    )));
                }
                (runtime.handles.fields[field], ftype == FieldType::Text)
            };
            let needle = if is_text {
                lowercase_text(value)
            } else {
                value.clone()
            };
            let pattern = format!("{}.*", escape_regex(&needle));
            let rq = RegexQuery::from_pattern(&pattern, handle)
                .map_err(|e| EngineError::QueryParsing(format!("invalid prefix pattern: {e}")))?;
            Ok(apply_boost(Box::new(rq), *boost))
        }

        QueryNode::Wildcard {
            field,
            value,
            boost,
        } => {
            let (handle, is_text) = if field == "_id" {
                (runtime.handles.id_field, false)
            } else {
                let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                    return Ok(Box::new(EmptyQuery));
                };
                if !matches!(ftype, FieldType::Text | FieldType::Keyword) {
                    return Err(EngineError::IllegalArgument(format!(
                        "[wildcard] query requires a text or keyword field, got [{}]",
                        ftype.as_str()
                    )));
                }
                (runtime.handles.fields[field], ftype == FieldType::Text)
            };
            let raw = if is_text {
                lowercase_text(value)
            } else {
                value.clone()
            };
            let pattern = glob_to_regex(&raw);
            let rq = RegexQuery::from_pattern(&pattern, handle)
                .map_err(|e| EngineError::QueryParsing(format!("invalid wildcard pattern: {e}")))?;
            Ok(apply_boost(Box::new(rq), *boost))
        }

        QueryNode::QueryString {
            query,
            fields,
            operator,
            boost,
        } => {
            let lowered = lower_query_string_expr(query, fields, *operator, *boost, runtime);
            build_tantivy_query(&lowered, runtime)
        }

        QueryNode::Range {
            field,
            gt,
            gte,
            lt,
            lte,
            boost,
        } => {
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                return Ok(Box::new(EmptyQuery));
            };
            let handle = runtime.handles.fields[field];

            let lower_val = match (gte, gt) {
                (Some(v), None) => Some((v, true)),
                (None, Some(v)) => Some((v, false)),
                _ => None,
            };
            let upper_val = match (lte, lt) {
                (Some(v), None) => Some((v, true)),
                (None, Some(v)) => Some((v, false)),
                _ => None,
            };

            // Fast lazy columnar range query for numeric & date fast fields: avoids Tantivy's
            // eager full-segment BitSet allocation and lets Intersection leapfrog inverted-index
            // terms first, checking only surviving candidates in O(1)!
            match ftype {
                FieldType::Float | FieldType::Double => {
                    let lower = match lower_val {
                        Some((v, inc)) => {
                            let n = parse_f64_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid float value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                        }
                        None => Bound::Unbounded,
                    };
                    let upper = match upper_val {
                        Some((v, inc)) => {
                            let n = parse_f64_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid float value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                        }
                        None => Bound::Unbounded,
                    };
                    let fq = FastRangeQuery::new(
                        field.clone(),
                        FastRangeSpec::F64 { lower, upper },
                        boost.unwrap_or(1.0),
                    );
                    return Ok(Box::new(fq));
                }
                FieldType::Long | FieldType::Integer => {
                    let lower = match lower_val {
                        Some((v, inc)) => {
                            let n = parse_i64_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid integer value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                        }
                        None => Bound::Unbounded,
                    };
                    let upper = match upper_val {
                        Some((v, inc)) => {
                            let n = parse_i64_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid integer value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                        }
                        None => Bound::Unbounded,
                    };
                    let fq = FastRangeQuery::new(
                        field.clone(),
                        FastRangeSpec::I64 { lower, upper },
                        boost.unwrap_or(1.0),
                    );
                    return Ok(Box::new(fq));
                }
                FieldType::Date => {
                    let lower = match lower_val {
                        Some((v, inc)) => {
                            let dt = parse_date_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid date value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(dt) } else { Bound::Excluded(dt) }
                        }
                        None => Bound::Unbounded,
                    };
                    let upper = match upper_val {
                        Some((v, inc)) => {
                            let dt = parse_date_value(v).ok_or_else(|| {
                                EngineError::QueryParsing(format!(
                                    "invalid date value [{v}] for field [{field}]"
                                ))
                            })?;
                            if inc { Bound::Included(dt) } else { Bound::Excluded(dt) }
                        }
                        None => Bound::Unbounded,
                    };
                    let fq = FastRangeQuery::new(
                        field.clone(),
                        FastRangeSpec::Date { lower, upper },
                        boost.unwrap_or(1.0),
                    );
                    return Ok(Box::new(fq));
                }
                FieldType::Keyword => {
                    let lower_bound = match lower_val {
                        Some((v, inc)) => {
                            let t = value_to_term(handle, field, ftype, v)?;
                            if inc { Bound::Included(t) } else { Bound::Excluded(t) }
                        }
                        None => Bound::Unbounded,
                    };
                    let upper_bound = match upper_val {
                        Some((v, inc)) => {
                            let t = value_to_term(handle, field, ftype, v)?;
                            if inc { Bound::Included(t) } else { Bound::Excluded(t) }
                        }
                        None => Bound::Unbounded,
                    };
                    let rq: Box<dyn Query> = Box::new(RangeQuery::new_term_bounds(
                        field.clone(),
                        Type::Str,
                        &lower_bound,
                        &upper_bound,
                    ));
                    return Ok(apply_boost(rq, *boost));
                }
                FieldType::Text | FieldType::Boolean => {
                    return Err(EngineError::IllegalArgument(format!(
                        "[range] query is not supported on field [{field}] of type [{}]",
                        ftype.as_str()
                    )));
                }
            }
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
                return Ok(apply_boost(Box::new(AllQuery), *boost));
            }

            let effective_min_should = match minimum_should_match {
                Some(n) => *n,
                None => {
                    if !should.is_empty() && must.is_empty() && filter.is_empty() {
                        1
                    } else {
                        0
                    }
                }
            };

            if effective_min_should > should.len() {
                return Ok(Box::new(EmptyQuery));
            }

            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            let mut fast_range_filters: Vec<(String, FastRangeSpec)> = Vec::new();

            for q in must {
                push_flattened_must(q, runtime, false, &mut clauses, &mut fast_range_filters)?;
            }

            if !filter.is_empty() {
                if runtime.filter_cache.is_enabled() {
                    if let Some(cache_key) = canonical_filter_key(filter) {
                        let filter_q = build_filter_conjunction(filter, runtime)?;
                        clauses.push((
                            Occur::Must,
                            Box::new(CachedSegmentFilterQuery::new(
                                cache_key,
                                filter_q,
                                std::sync::Arc::clone(&runtime.filter_cache),
                            )),
                        ));
                    } else {
                        for q in filter {
                            push_flattened_must(
                                q,
                                runtime,
                                true,
                                &mut clauses,
                                &mut fast_range_filters,
                            )?;
                        }
                    }
                } else {
                    for q in filter {
                        push_flattened_must(
                            q,
                            runtime,
                            true,
                            &mut clauses,
                            &mut fast_range_filters,
                        )?;
                    }
                }
            }

            for q in must_not {
                clauses.push((Occur::MustNot, build_tantivy_query(q, runtime)?));
            }

            // Handle `should` clauses with exact `minimum_should_match` semantics.
            if !should.is_empty() {
                let mut built_should = Vec::with_capacity(should.len());
                for q in should {
                    built_should.push(build_tantivy_query(q, runtime)?);
                }

                if effective_min_should == 0 {
                    for sq in built_should {
                        clauses.push((Occur::Should, sq));
                    }
                } else if effective_min_should == 1 {
                    if must.is_empty() && filter.is_empty() {
                        for sq in built_should {
                            clauses.push((Occur::Should, sq));
                        }
                    } else {
                        let sub: Vec<(Occur, Box<dyn Query>)> = built_should
                            .into_iter()
                            .map(|sq| (Occur::Should, sq))
                            .collect();
                        clauses.push((Occur::Must, Box::new(BooleanQuery::new(sub))));
                    }
                } else if effective_min_should == built_should.len() {
                    for sq in built_should {
                        clauses.push((Occur::Must, sq));
                    }
                } else {
                    clauses.push((
                        Occur::Must,
                        Box::new(MinShouldMatchQuery::new(built_should, effective_min_should)),
                    ));
                }
            }

            // In ES, a bool query with no positive `Occur::Must` clause in `clauses` and
            // `minimum_should_match == 0` (including pure `must_not`, `should` with msm=0, or
            // `must`/`filter` clauses that all lowered to `fast_range_filters`) starts from
            // `AllQuery` before applying optional `should` boosts, `must_not`, and fast filters.
            let has_positive_must = clauses.iter().any(|(o, _)| *o == Occur::Must);
            if clauses.is_empty() && !fast_range_filters.is_empty() {
                let inner: Box<dyn Query> = Box::new(ConstScoreQuery::new(Box::new(AllQuery), 0.0));
                let fq: Box<dyn Query> = Box::new(FastFilterQuery::new(inner, fast_range_filters));
                return Ok(apply_boost(fq, *boost));
            }

            if !has_positive_must && effective_min_should == 0 {
                clauses.push((
                    Occur::Must,
                    Box::new(ConstScoreQuery::new(Box::new(AllQuery), 0.0)),
                ));
            }

            let inner: Box<dyn Query> = if clauses.len() == 1 && clauses[0].0 == Occur::Must {
                clauses.into_iter().next().unwrap().1
            } else {
                Box::new(BooleanQuery::new(clauses))
            };

            let wrapped = if fast_range_filters.is_empty() {
                inner
            } else {
                Box::new(FastFilterQuery::new(inner, fast_range_filters))
            };
            Ok(apply_boost(wrapped, *boost))
        }

        QueryNode::Nested { query } => build_tantivy_query(query, runtime),

        QueryNode::Exists { field } => {
            // Allow `exists` on mapped fields, dense_vector fields, ancestor object prefixes, or system index fields.
            let is_known_prefix = runtime.mapping.vector_fields.contains_key(field)
                || runtime
                    .mapping
                    .fields
                    .keys()
                    .any(|k| k == field || k.starts_with(&format!("{field}.")));
            if !is_known_prefix
                && !runtime.is_system_index()
                && !runtime.mapping.is_under_flexible_prefix(field)
            {
                return Err(EngineError::QueryParsing(format!(
                    "unknown field [{field}] in index [{}]",
                    runtime.name
                )));
            }
            let term = Term::from_field_text(runtime.handles.field_names_field, field);
            Ok(Box::new(TermQuery::new(term, IndexRecordOption::Basic)))
        }
    }
}

fn build_field_match_query(
    runtime: &IndexRuntime,
    handle: tantivy::schema::Field,
    field: &str,
    ftype: FieldType,
    query: &Value,
    operator: MatchOperator,
) -> EngineResult<Box<dyn Query>> {
    match ftype {
        FieldType::Text => {
            let query_text = scalar_to_string(query)?;
            let tokens = tokenize_text(runtime, handle, &query_text)?;
            if tokens.is_empty() {
                Ok(Box::new(EmptyQuery))
            } else if tokens.len() == 1 {
                let term = Term::from_field_text(handle, &tokens[0]);
                Ok(Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)))
            } else {
                let occur = match operator {
                    MatchOperator::Or => Occur::Should,
                    MatchOperator::And => Occur::Must,
                };
                let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
                    .into_iter()
                    .map(|tok| {
                        let term = Term::from_field_text(handle, &tok);
                        let tq: Box<dyn Query> =
                            Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
                        (occur, tq)
                    })
                    .collect();
                Ok(Box::new(BooleanQuery::new(clauses)))
            }
        }
        _ => {
            let term = value_to_term(handle, field, ftype, query)?;
            Ok(Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)))
        }
    }
}

fn tokenize_text(
    runtime: &IndexRuntime,
    handle: tantivy::schema::Field,
    text: &str,
) -> EngineResult<Vec<String>> {
    let mut analyzer = runtime.index.tokenizer_for_field(handle)?;
    let mut stream = analyzer.token_stream(text);
    let mut tokens = Vec::new();
    while stream.advance() {
        tokens.push(stream.token().text.clone());
    }
    Ok(tokens)
}

#[inline]
pub(crate) fn lowercase_text(s: &str) -> String {
    if s.is_ascii() {
        crate::simd::to_ascii_lowercase(s)
    } else {
        s.to_lowercase()
    }
}

/// Lowers an Elasticsearch `query_string` / `simple_query_string` expression into standard
/// `QueryNode`s using a recursive-descent boolean parser (supporting `OR`, `AND`, `NOT`, `-`/`+`,
/// parenthesized groups `(...)`, `field:(...)`, quoted phrases `"..."`, and `field:value`/`wild*`)
/// so committed Tantivy execution and write-buffer evaluation share identical semantics.
pub(crate) fn lower_query_string_expr(
    query: &str,
    fields: &[String],
    operator: MatchOperator,
    boost: Option<f32>,
    runtime: &IndexRuntime,
) -> QueryNode {
    let trimmed = query.trim();
    if trimmed.is_empty() || trimmed == "*" || trimmed == "*:*" {
        return QueryNode::MatchAll { boost };
    }

    let tokens = tokenize_qs(trimmed);
    if tokens.is_empty() {
        return QueryNode::MatchAll { boost };
    }

    let mut parser = QsParser {
        tokens: &tokens,
        pos: 0,
        fields,
        operator,
        runtime,
    };
    match parser.parse_or(None, 0) {
        Some(node) => apply_node_boost(node, boost),
        None => QueryNode::MatchNone,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QsToken {
    LParen,
    RParen,
    And,
    Or,
    Not,
    FieldGroup(String),
    Word(String),
}

fn push_qs_word(out: &mut Vec<QsToken>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    let w = std::mem::take(cur);
    match w.as_str() {
        "AND" | "&&" => out.push(QsToken::And),
        "OR" | "||" => out.push(QsToken::Or),
        "NOT" => out.push(QsToken::Not),
        _ => out.push(QsToken::Word(w)),
    }
}

fn tokenize_qs(input: &str) -> Vec<QsToken> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '\\' {
                if let Some(&next) = chars.peek() {
                    if next == '"' || next == '\\' {
                        cur.push(chars.next().unwrap());
                        continue;
                    }
                }
            }
            if ch == '"' {
                in_quotes = false;
            }
            cur.push(ch);
            continue;
        }
        match ch {
            '"' => {
                in_quotes = true;
                cur.push(ch);
            }
            '(' => {
                if let Some(field) = cur.strip_suffix(':') {
                    let f = field.trim();
                    if !f.is_empty() {
                        out.push(QsToken::FieldGroup(f.to_string()));
                        cur.clear();
                    } else {
                        push_qs_word(&mut out, &mut cur);
                    }
                } else {
                    push_qs_word(&mut out, &mut cur);
                }
                out.push(QsToken::LParen);
            }
            ')' => {
                push_qs_word(&mut out, &mut cur);
                out.push(QsToken::RParen);
            }
            c if c.is_whitespace() => {
                push_qs_word(&mut out, &mut cur);
            }
            _ => cur.push(ch),
        }
    }
    push_qs_word(&mut out, &mut cur);
    out
}

struct QsParser<'a> {
    tokens: &'a [QsToken],
    pos: usize,
    fields: &'a [String],
    operator: MatchOperator,
    runtime: &'a IndexRuntime,
}

impl<'a> QsParser<'a> {
    fn peek(&self) -> Option<&'a QsToken> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&'a QsToken> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn is_implicit_and_prefix(&self) -> bool {
        match self.peek() {
            Some(QsToken::Not) => true,
            Some(QsToken::Word(w)) => {
                (w.starts_with('-') || w.starts_with('+')) && w.len() > 1
            }
            _ => false,
        }
    }

    fn parse_or(&mut self, default_field: Option<&str>, depth: usize) -> Option<QueryNode> {
        let mut branches = Vec::new();
        while let Some(tok) = self.peek() {
            if matches!(tok, QsToken::RParen) {
                break;
            }
            if matches!(tok, QsToken::Or | QsToken::And) {
                self.next();
                continue;
            }
            if let Some(node) = self.parse_and(default_field, depth) {
                branches.push(node);
            } else {
                break;
            }
            if matches!(self.peek(), Some(QsToken::Or)) {
                self.next();
            }
        }
        match branches.len() {
            0 => None,
            1 => branches.pop(),
            _ => Some(QueryNode::Bool {
                must: Vec::new(),
                filter: Vec::new(),
                should: branches,
                must_not: Vec::new(),
                minimum_should_match: Some(1),
                boost: None,
            }),
        }
    }

    fn parse_and(&mut self, default_field: Option<&str>, depth: usize) -> Option<QueryNode> {
        let mut must = Vec::new();
        let mut must_not = Vec::new();

        let (neg0, node0) = self.parse_factor(default_field, depth)?;
        if neg0 {
            must_not.push(node0);
        } else {
            must.push(node0);
        }

        loop {
            match self.peek() {
                None | Some(QsToken::RParen) | Some(QsToken::Or) => break,
                Some(QsToken::And) => {
                    self.next();
                    if let Some((neg, node)) = self.parse_factor(default_field, depth) {
                        if neg {
                            must_not.push(node);
                        } else {
                            must.push(node);
                        }
                    } else {
                        break;
                    }
                }
                _ if self.operator == MatchOperator::And || self.is_implicit_and_prefix() => {
                    if let Some((neg, node)) = self.parse_factor(default_field, depth) {
                        if neg {
                            must_not.push(node);
                        } else {
                            must.push(node);
                        }
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        if must.len() == 1 && must_not.is_empty() {
            must.pop()
        } else {
            Some(QueryNode::Bool {
                must,
                filter: Vec::new(),
                should: Vec::new(),
                must_not,
                minimum_should_match: None,
                boost: None,
            })
        }
    }

    fn parse_factor(
        &mut self,
        default_field: Option<&str>,
        depth: usize,
    ) -> Option<(bool, QueryNode)> {
        let mut neg = false;
        while matches!(self.peek(), Some(QsToken::Not)) {
            self.next();
            neg = !neg;
        }
        match self.peek()? {
            QsToken::And | QsToken::Or | QsToken::RParen => None,
            QsToken::FieldGroup(field_name) => {
                let f = field_name.as_str();
                self.next();
                if matches!(self.peek(), Some(QsToken::LParen)) {
                    self.next();
                }
                if depth >= 32 {
                    return None;
                }
                let inner = self.parse_or(Some(f), depth + 1);
                if matches!(self.peek(), Some(QsToken::RParen)) {
                    self.next();
                }
                inner.map(|n| (neg, n))
            }
            QsToken::LParen => {
                self.next();
                if depth >= 32 {
                    return None;
                }
                let inner = self.parse_or(default_field, depth + 1);
                if matches!(self.peek(), Some(QsToken::RParen)) {
                    self.next();
                }
                inner.map(|n| (neg, n))
            }
            QsToken::Word(w) => {
                let raw = w.as_str();
                self.next();
                let (word_neg, body) = if let Some(rest) = raw.strip_prefix('-') {
                    if !rest.is_empty() {
                        (true, rest)
                    } else {
                        (false, raw)
                    }
                } else if let Some(rest) = raw.strip_prefix('+') {
                    if !rest.is_empty() {
                        (false, rest)
                    } else {
                        (false, raw)
                    }
                } else {
                    (false, raw)
                };
                let atom = lower_qs_atom(body, default_field, self.fields, self.operator, self.runtime);
                Some((neg ^ word_neg, atom))
            }
            QsToken::Not => unreachable!(),
        }
    }
}

fn lower_qs_atom(
    atom: &str,
    default_field: Option<&str>,
    fields: &[String],
    operator: MatchOperator,
    runtime: &IndexRuntime,
) -> QueryNode {
    if let Some((f_part, v_part)) = atom.split_once(':') {
        let f_clean = f_part.trim();
        let raw_v = v_part.trim();
        let is_quoted = raw_v.len() >= 2 && raw_v.starts_with('"') && raw_v.ends_with('"');
        let v_clean = if is_quoted {
            &raw_v[1..raw_v.len() - 1]
        } else {
            raw_v
        };
        if !f_clean.is_empty()
            && !f_clean.contains(' ')
            && (f_clean == "_id"
                || runtime.mapping.field_type(f_clean).is_some()
                || runtime.mapping.vector_fields.contains_key(f_clean))
        {
            return build_qs_field_node(f_clean, v_clean, is_quoted, operator);
        }
    }

    let is_quoted = atom.len() >= 2 && atom.starts_with('"') && atom.ends_with('"');
    let unquoted = if is_quoted {
        &atom[1..atom.len() - 1]
    } else {
        atom
    };

    if let Some(df) = default_field {
        if df == "_id"
            || runtime.mapping.field_type(df).is_some()
            || runtime.mapping.vector_fields.contains_key(df)
        {
            return build_qs_field_node(df, unquoted, is_quoted, operator);
        }
    }

    if is_quoted {
        let target_fields = expand_query_fields_best_effort(runtime, fields);
        if target_fields.len() == 1 {
            return QueryNode::MatchPhrase {
                field: target_fields[0].0.clone(),
                query: unquoted.to_string(),
                boost: target_fields[0].2,
            };
        }
        let should = target_fields
            .into_iter()
            .map(|(fname, _, fboost)| QueryNode::MatchPhrase {
                field: fname,
                query: unquoted.to_string(),
                boost: fboost,
            })
            .collect();
        return QueryNode::Bool {
            must: Vec::new(),
            filter: Vec::new(),
            should,
            must_not: Vec::new(),
            minimum_should_match: Some(1),
            boost: None,
        };
    }

    QueryNode::MultiMatch {
        query: atom.to_string(),
        fields: fields.to_vec(),
        operator,
        boost: None,
    }
}

fn build_qs_field_node(
    field: &str,
    v_clean: &str,
    is_quoted: bool,
    operator: MatchOperator,
) -> QueryNode {
    if !is_quoted && v_clean == "*" {
        return QueryNode::Exists {
            field: field.to_string(),
        };
    }
    if !is_quoted && (v_clean.contains('*') || v_clean.contains('?')) {
        return QueryNode::Wildcard {
            field: field.to_string(),
            value: v_clean.to_string(),
            boost: None,
        };
    }
    if is_quoted {
        return QueryNode::MatchPhrase {
            field: field.to_string(),
            query: v_clean.to_string(),
            boost: None,
        };
    }
    QueryNode::Match {
        field: field.to_string(),
        query: Value::String(v_clean.to_string()),
        operator,
        boost: None,
    }
}

fn apply_node_boost(mut node: QueryNode, boost: Option<f32>) -> QueryNode {
    let Some(b) = boost else {
        return node;
    };
    match &mut node {
        QueryNode::MatchAll { boost: nb }
        | QueryNode::Match { boost: nb, .. }
        | QueryNode::MatchPhrase { boost: nb, .. }
        | QueryNode::MatchPhrasePrefix { boost: nb, .. }
        | QueryNode::MultiMatch { boost: nb, .. }
        | QueryNode::Term { boost: nb, .. }
        | QueryNode::Terms { boost: nb, .. }
        | QueryNode::Ids { boost: nb, .. }
        | QueryNode::Prefix { boost: nb, .. }
        | QueryNode::Wildcard { boost: nb, .. }
        | QueryNode::QueryString { boost: nb, .. }
        | QueryNode::Range { boost: nb, .. }
        | QueryNode::Bool { boost: nb, .. } => {
            *nb = Some(nb.map_or(b, |old| old * b));
        }
        QueryNode::MatchNone | QueryNode::Nested { .. } | QueryNode::Exists { .. } => {}
    }
    node
}

pub(crate) fn expand_query_fields_best_effort(
    runtime: &IndexRuntime,
    specs: &[String],
) -> Vec<(String, FieldType, Option<f32>)> {
    if specs.is_empty() || specs.iter().any(|s| s == "*") {
        return runtime
            .mapping
            .fields
            .iter()
            .filter(|(_, ft)| matches!(ft, FieldType::Text | FieldType::Keyword))
            .map(|(k, ft)| (k.clone(), *ft, None))
            .collect();
    }
    let mut out = Vec::new();
    for raw in specs {
        let (name, boost) = parse_field_boost(raw);
        if name.contains('*') || name.contains('?') {
            for (k, ft) in &runtime.mapping.fields {
                if crate::engine::wildcard_match(name, k) {
                    out.push((k.clone(), *ft, boost));
                }
            }
        } else if let Some(ft) = runtime.mapping.field_type(name) {
            out.push((name.to_string(), ft, boost));
        }
    }
    out
}

pub(crate) fn parse_field_boost(spec: &str) -> (&str, Option<f32>) {
    if let Some((name, boost_str)) = spec.split_once('^') {
        let b = boost_str
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0);
        (name, b)
    } else {
        (spec, None)
    }
}

fn scalar_to_string(v: &Value) -> EngineResult<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(if *b { "true" } else { "false" }.to_string()),
        _ => Err(EngineError::QueryParsing(format!(
            "expected scalar query value, got [{v}]"
        ))),
    }
}

fn escape_regex(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if matches!(
            c,
            '.' | '+' | '*' | '?' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn glob_to_regex(glob: &str) -> String {
    let mut out = String::with_capacity(glob.len() * 2);
    for c in glob.chars() {
        match c {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '.' | '+' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            other => out.push(other),
        }
    }
    out
}

fn apply_boost(query: Box<dyn Query>, boost: Option<f32>) -> Box<dyn Query> {
    match boost {
        Some(b) => Box::new(BoostQuery::new(query, b)),
        None => query,
    }
}

/// Looks up a field in `runtime.mapping`.
/// For dot-prefixed system indices (like `.kibana_1`) or fields inside explicit flexible subtrees,
/// missing fields gracefully return `Ok(None)` (-> `EmptyQuery`) to preserve Kibana compatibility.
/// For normal user indices, unknown fields explicitly return `400 parsing_exception`.
fn lookup_field_type_opt(runtime: &IndexRuntime, field: &str) -> EngineResult<Option<FieldType>> {
    if let Some(ft) = runtime.mapping.field_type(field) {
        return Ok(Some(ft));
    }
    if runtime.is_system_index() || runtime.mapping.is_under_flexible_prefix(field) {
        return Ok(None);
    }
    Err(EngineError::QueryParsing(format!(
        "unknown field [{field}] in index [{}]",
        runtime.name
    )))
}

fn value_to_term(
    handle: tantivy::schema::Field,
    field_name: &str,
    field_type: FieldType,
    value: &Value,
) -> EngineResult<Term> {
    match field_type {
        FieldType::Text | FieldType::Keyword => match value {
            Value::String(s) => Ok(Term::from_field_text(handle, s)),
            Value::Number(n) => Ok(Term::from_field_text(handle, &n.to_string())),
            Value::Bool(b) => Ok(Term::from_field_text(
                handle,
                if *b { "true" } else { "false" },
            )),
            _ => Err(EngineError::QueryParsing(format!(
                "invalid string value [{value}] for field [{field_name}]"
            ))),
        },
        FieldType::Long | FieldType::Integer => {
            let n = parse_i64_value(value).ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "invalid integer value [{value}] for field [{field_name}]"
                ))
            })?;
            Ok(Term::from_field_i64(handle, n))
        }
        FieldType::Float | FieldType::Double => {
            let n = parse_f64_value(value).ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "invalid float value [{value}] for field [{field_name}]"
                ))
            })?;
            Ok(Term::from_field_f64(handle, n))
        }
        FieldType::Boolean => {
            let b = parse_bool_value(value).ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "invalid boolean value [{value}] for field [{field_name}]"
                ))
            })?;
            Ok(Term::from_field_bool(handle, b))
        }
        FieldType::Date => {
            let dt = parse_date_value(value).ok_or_else(|| {
                EngineError::QueryParsing(format!(
                    "invalid date value [{value}] for field [{field_name}]"
                ))
            })?;
            Ok(Term::from_field_date(handle, dt))
        }
    }
}

/// Custom Tantivy `Query` enforcing exact `minimum_should_match` across an arbitrary number of
/// `should` sub-queries, summing BM25 scores of matching sub-clauses.
#[derive(Debug)]
struct MinShouldMatchQuery {
    subqueries: Vec<Box<dyn Query>>,
    min_match: usize,
}

impl MinShouldMatchQuery {
    fn new(subqueries: Vec<Box<dyn Query>>, min_match: usize) -> Self {
        Self {
            subqueries,
            min_match,
        }
    }
}

impl Clone for MinShouldMatchQuery {
    fn clone(&self) -> Self {
        Self {
            subqueries: self.subqueries.iter().map(|q| q.box_clone()).collect(),
            min_match: self.min_match,
        }
    }
}

impl Query for MinShouldMatchQuery {
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        let mut subweights = Vec::with_capacity(self.subqueries.len());
        for sq in &self.subqueries {
            subweights.push(sq.weight(enable_scoring)?);
        }
        Ok(Box::new(MinShouldMatchWeight {
            subweights,
            min_match: self.min_match,
        }))
    }

    fn query_terms<'a>(&'a self, visitor: &mut dyn FnMut(&'a Term, bool)) {
        for sq in &self.subqueries {
            sq.query_terms(visitor);
        }
    }
}

struct MinShouldMatchWeight {
    subweights: Vec<Box<dyn Weight>>,
    min_match: usize,
}

impl Weight for MinShouldMatchWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let mut scorers = Vec::with_capacity(self.subweights.len());
        for w in &self.subweights {
            let s = w.scorer(reader, boost)?;
            if s.doc() != TERMINATED {
                scorers.push(s);
            }
        }
        Ok(Box::new(MinShouldMatchScorer::new(scorers, self.min_match)))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> tantivy::Result<Explanation> {
        let mut total_score = 0.0f32;
        let mut matched = 0usize;
        for w in &self.subweights {
            if let Ok(exp) = w.explain(reader, doc) {
                total_score += exp.value();
                matched += 1;
            }
        }
        if matched >= self.min_match {
            Ok(Explanation::new("MinShouldMatch", total_score))
        } else {
            Err(tantivy::TantivyError::InvalidArgument(format!(
                "Document {doc} did not meet minimum_should_match ({matched} < {})",
                self.min_match
            )))
        }
    }
}

struct MinShouldMatchScorer {
    scorers: Vec<Box<dyn Scorer>>,
    min_match: usize,
    current_doc: DocId,
    current_score: Score,
}

impl MinShouldMatchScorer {
    fn new(scorers: Vec<Box<dyn Scorer>>, min_match: usize) -> Self {
        let mut scorer = Self {
            scorers,
            min_match,
            current_doc: 0,
            current_score: 0.0,
        };
        scorer.find_next_match(0);
        scorer
    }

    fn find_next_match(&mut self, min_target: DocId) -> DocId {
        for s in &mut self.scorers {
            let d = s.doc();
            if d < min_target {
                s.seek(min_target);
            }
        }

        loop {
            let mut active = 0usize;
            let mut min_doc = TERMINATED;
            for s in &self.scorers {
                let d = s.doc();
                if d != TERMINATED {
                    active += 1;
                    if d < min_doc {
                        min_doc = d;
                    }
                }
            }

            if active < self.min_match || min_doc == TERMINATED {
                self.current_doc = TERMINATED;
                self.current_score = 0.0;
                return TERMINATED;
            }

            let mut count = 0usize;
            let mut score_sum = 0.0f32;
            for s in &mut self.scorers {
                if s.doc() == min_doc {
                    count += 1;
                    score_sum += s.score();
                }
            }

            if count >= self.min_match {
                self.current_doc = min_doc;
                self.current_score = score_sum;
                return min_doc;
            }

            for s in &mut self.scorers {
                if s.doc() == min_doc {
                    s.advance();
                }
            }
        }
    }
}

impl DocSet for MinShouldMatchScorer {
    fn advance(&mut self) -> DocId {
        if self.current_doc == TERMINATED {
            return TERMINATED;
        }
        let next_target = self.current_doc.saturating_add(1);
        self.find_next_match(next_target)
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.current_doc == TERMINATED || target <= self.current_doc {
            return self.current_doc;
        }
        self.find_next_match(target)
    }

    fn doc(&self) -> DocId {
        self.current_doc
    }

    fn size_hint(&self) -> u32 {
        self.scorers.iter().map(|s| s.size_hint()).max().unwrap_or(0)
    }
}

impl Scorer for MinShouldMatchScorer {
    fn score(&mut self) -> Score {
        self.current_score
    }
}

/// Flattens conjunction clauses (`match` with `operator: and`, filter `term` with `Basic`
/// postings, and post-intersection columnar `FastRangeSpec` predicates) so Tantivy's inverted-index
/// `Intersection` runs ONLY on posting lists and probes columnar range fields ONLY for surviving
/// candidate docs!
fn push_flattened_must(
    node: &QueryNode,
    runtime: &IndexRuntime,
    is_filter: bool,
    clauses: &mut Vec<(Occur, Box<dyn Query>)>,
    fast_range_filters: &mut Vec<(String, FastRangeSpec)>,
) -> EngineResult<()> {
    match node {
        QueryNode::Match {
            field,
            query,
            operator: MatchOperator::And,
            boost: None,
        } if field != "_id" => {
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                clauses.push((Occur::Must, Box::new(EmptyQuery)));
                return Ok(());
            };
            if ftype == FieldType::Text {
                let handle = runtime.handles.fields[field];
                let query_text = scalar_to_string(query)?;
                let tokens = tokenize_text(runtime, handle, &query_text)?;
                if tokens.is_empty() {
                    clauses.push((Occur::Must, Box::new(EmptyQuery)));
                    return Ok(());
                }
                let rec_opt = if is_filter {
                    IndexRecordOption::Basic
                } else {
                    IndexRecordOption::WithFreqs
                };
                for tok in tokens {
                    let tq: Box<dyn Query> =
                        Box::new(TermQuery::new(Term::from_field_text(handle, &tok), rec_opt));
                    if is_filter {
                        clauses.push((Occur::Must, Box::new(ConstScoreQuery::new(tq, 0.0))));
                    } else {
                        clauses.push((Occur::Must, tq));
                    }
                }
                return Ok(());
            }
        }
        QueryNode::Term { field, value, .. } if is_filter => {
            if field == "_id" {
                let s = scalar_to_string(value)?;
                let term = Term::from_field_text(runtime.handles.id_field, &s);
                let tq: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                clauses.push((Occur::Must, Box::new(ConstScoreQuery::new(tq, 0.0))));
                return Ok(());
            }
            let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
                clauses.push((Occur::Must, Box::new(EmptyQuery)));
                return Ok(());
            };
            let handle = runtime.handles.fields[field];
            let term = value_to_term(handle, field, ftype, value)?;
            let tq: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::Basic));
            clauses.push((Occur::Must, Box::new(ConstScoreQuery::new(tq, 0.0))));
            return Ok(());
        }
        QueryNode::Range {
            field,
            gt,
            gte,
            lt,
            lte,
            ..
        } if is_filter => {
            if let Some(spec) = try_build_fast_range_spec(runtime, field, gt, gte, lt, lte)? {
                fast_range_filters.push((field.clone(), spec));
                return Ok(());
            }
        }
        _ => {}
    }

    let inner = build_tantivy_query(node, runtime)?;
    if is_filter {
        clauses.push((Occur::Must, Box::new(ConstScoreQuery::new(inner, 0.0))));
    } else {
        clauses.push((Occur::Must, inner));
    }
    Ok(())
}

fn try_build_fast_range_spec(
    runtime: &IndexRuntime,
    field: &str,
    gt: &Option<Value>,
    gte: &Option<Value>,
    lt: &Option<Value>,
    lte: &Option<Value>,
) -> EngineResult<Option<FastRangeSpec>> {
    let Some(ftype) = lookup_field_type_opt(runtime, field)? else {
        return Ok(None);
    };
    let lower_val = match (gte, gt) {
        (Some(v), None) => Some((v, true)),
        (None, Some(v)) => Some((v, false)),
        _ => None,
    };
    let upper_val = match (lte, lt) {
        (Some(v), None) => Some((v, true)),
        (None, Some(v)) => Some((v, false)),
        _ => None,
    };
    match ftype {
        FieldType::Float | FieldType::Double => {
            let lower = match lower_val {
                Some((v, inc)) => {
                    let n = parse_f64_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid float value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                }
                None => Bound::Unbounded,
            };
            let upper = match upper_val {
                Some((v, inc)) => {
                    let n = parse_f64_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid float value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                }
                None => Bound::Unbounded,
            };
            Ok(Some(FastRangeSpec::F64 { lower, upper }))
        }
        FieldType::Long | FieldType::Integer => {
            let lower = match lower_val {
                Some((v, inc)) => {
                    let n = parse_i64_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid integer value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                }
                None => Bound::Unbounded,
            };
            let upper = match upper_val {
                Some((v, inc)) => {
                    let n = parse_i64_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid integer value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(n) } else { Bound::Excluded(n) }
                }
                None => Bound::Unbounded,
            };
            Ok(Some(FastRangeSpec::I64 { lower, upper }))
        }
        FieldType::Date => {
            let lower = match lower_val {
                Some((v, inc)) => {
                    let dt = parse_date_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid date value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(dt) } else { Bound::Excluded(dt) }
                }
                None => Bound::Unbounded,
            };
            let upper = match upper_val {
                Some((v, inc)) => {
                    let dt = parse_date_value(v).ok_or_else(|| {
                        EngineError::QueryParsing(format!(
                            "invalid date value [{v}] for field [{field}]"
                        ))
                    })?;
                    if inc { Bound::Included(dt) } else { Bound::Excluded(dt) }
                }
                None => Bound::Unbounded,
            };
            Ok(Some(FastRangeSpec::Date { lower, upper }))
        }
        _ => Ok(None),
    }
}

/// Post-intersection columnar range filter query: drives iteration strictly from `inner`
/// (inverted-index posting lists) and evaluates columnar range predicates in O(1) ONLY on docs
/// that already matched `inner` (zero BitSet allocation, zero gap scanning!).
#[derive(Debug)]
struct FastFilterQuery {
    inner: Box<dyn Query>,
    filters: Vec<(String, FastRangeSpec)>,
}

impl FastFilterQuery {
    fn new(inner: Box<dyn Query>, filters: Vec<(String, FastRangeSpec)>) -> Self {
        Self { inner, filters }
    }
}

impl Clone for FastFilterQuery {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.box_clone(),
            filters: self.filters.clone(),
        }
    }
}

impl Query for FastFilterQuery {
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        let inner_weight = self.inner.weight(enable_scoring)?;
        Ok(Box::new(FastFilterWeight {
            inner: inner_weight,
            filters: self.filters.clone(),
        }))
    }

    fn query_terms<'a>(&'a self, visitor: &mut dyn FnMut(&'a Term, bool)) {
        self.inner.query_terms(visitor);
    }
}

struct FastFilterWeight {
    inner: Box<dyn Weight>,
    filters: Vec<(String, FastRangeSpec)>,
}

enum BoundPredicate {
    F64 {
        col: tantivy::columnar::Column<f64>,
        single: bool,
        lower: Bound<f64>,
        upper: Bound<f64>,
    },
    I64 {
        col: tantivy::columnar::Column<i64>,
        single: bool,
        lower: Bound<i64>,
        upper: Bound<i64>,
    },
    Date {
        col: tantivy::columnar::Column<tantivy::DateTime>,
        single: bool,
        lower: Bound<tantivy::DateTime>,
        upper: Bound<tantivy::DateTime>,
    },
}

impl BoundPredicate {
    #[inline]
    fn matches(&self, doc: DocId) -> bool {
        match self {
            BoundPredicate::F64 {
                col,
                single,
                lower,
                upper,
            } => {
                if *single {
                    col.first(doc)
                        .is_some_and(|v| val_in_bounds(v, lower, upper))
                } else {
                    col.values_for_doc(doc)
                        .any(|v| val_in_bounds(v, lower, upper))
                }
            }
            BoundPredicate::I64 {
                col,
                single,
                lower,
                upper,
            } => {
                if *single {
                    col.first(doc)
                        .is_some_and(|v| val_in_bounds(v, lower, upper))
                } else {
                    col.values_for_doc(doc)
                        .any(|v| val_in_bounds(v, lower, upper))
                }
            }
            BoundPredicate::Date {
                col,
                single,
                lower,
                upper,
            } => {
                if *single {
                    col.first(doc)
                        .is_some_and(|v| val_in_bounds(v, lower, upper))
                } else {
                    col.values_for_doc(doc)
                        .any(|v| val_in_bounds(v, lower, upper))
                }
            }
        }
    }
}

impl Weight for FastFilterWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let mut predicates = Vec::with_capacity(self.filters.len());
        for (field, spec) in &self.filters {
            match spec {
                FastRangeSpec::F64 { lower, upper } => {
                    let Some(col) = reader.fast_fields().f64(field).ok() else {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    };
                    if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    }
                    let single = matches!(
                        col.index.get_cardinality(),
                        tantivy::columnar::Cardinality::Full
                            | tantivy::columnar::Cardinality::Optional
                    );
                    predicates.push(BoundPredicate::F64 {
                        col,
                        single,
                        lower: *lower,
                        upper: *upper,
                    });
                }
                FastRangeSpec::I64 { lower, upper } => {
                    let Some(col) = reader.fast_fields().i64(field).ok() else {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    };
                    if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    }
                    let single = matches!(
                        col.index.get_cardinality(),
                        tantivy::columnar::Cardinality::Full
                            | tantivy::columnar::Cardinality::Optional
                    );
                    predicates.push(BoundPredicate::I64 {
                        col,
                        single,
                        lower: *lower,
                        upper: *upper,
                    });
                }
                FastRangeSpec::Date { lower, upper } => {
                    let Some(col) = reader.fast_fields().date(field).ok() else {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    };
                    if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                        return Ok(Box::new(tantivy::query::EmptyScorer));
                    }
                    let single = matches!(
                        col.index.get_cardinality(),
                        tantivy::columnar::Cardinality::Full
                            | tantivy::columnar::Cardinality::Optional
                    );
                    predicates.push(BoundPredicate::Date {
                        col,
                        single,
                        lower: *lower,
                        upper: *upper,
                    });
                }
            }
        }

        let inner_scorer = self.inner.scorer(reader, boost)?;
        if inner_scorer.doc() == TERMINATED {
            return Ok(Box::new(tantivy::query::EmptyScorer));
        }
        Ok(Box::new(FastFilterScorer::new(inner_scorer, predicates)))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> tantivy::Result<Explanation> {
        self.inner.explain(reader, doc)
    }
}

struct FastFilterScorer {
    inner: Box<dyn Scorer>,
    predicates: Vec<BoundPredicate>,
}

impl FastFilterScorer {
    fn new(mut inner: Box<dyn Scorer>, predicates: Vec<BoundPredicate>) -> Self {
        let mut d = inner.doc();
        while d != TERMINATED && !predicates.iter().all(|p| p.matches(d)) {
            d = inner.advance();
        }
        Self { inner, predicates }
    }
}

impl DocSet for FastFilterScorer {
    #[inline]
    fn advance(&mut self) -> DocId {
        loop {
            let d = self.inner.advance();
            if d == TERMINATED || self.predicates.iter().all(|p| p.matches(d)) {
                return d;
            }
        }
    }

    #[inline]
    fn seek(&mut self, target: DocId) -> DocId {
        let mut d = self.inner.seek(target);
        while d != TERMINATED && !self.predicates.iter().all(|p| p.matches(d)) {
            d = self.inner.advance();
        }
        d
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.inner.doc()
    }

    #[inline]
    fn size_hint(&self) -> u32 {
        self.inner.size_hint()
    }
}

impl Scorer for FastFilterScorer {
    #[inline]
    fn score(&mut self) -> Score {
        self.inner.score()
    }
}

/// Builds a combined zero-score Tantivy query representing a `bool.filter` conjunction
/// (using `FastFilterQuery` for numeric/date ranges so initial cache materialization is fast).
fn build_filter_conjunction(
    filters: &[QueryNode],
    runtime: &IndexRuntime,
) -> EngineResult<Box<dyn Query>> {
    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    let mut fast_ranges: Vec<(String, FastRangeSpec)> = Vec::new();
    for q in filters {
        push_flattened_must(q, runtime, true, &mut clauses, &mut fast_ranges)?;
    }

    if clauses.is_empty() && !fast_ranges.is_empty() {
        let inner: Box<dyn Query> = Box::new(ConstScoreQuery::new(Box::new(AllQuery), 0.0));
        return Ok(Box::new(FastFilterQuery::new(inner, fast_ranges)));
    }
    if clauses.is_empty() {
        return Ok(Box::new(ConstScoreQuery::new(Box::new(AllQuery), 0.0)));
    }

    let inner: Box<dyn Query> = if clauses.len() == 1 && clauses[0].0 == Occur::Must {
        clauses.into_iter().next().unwrap().1
    } else {
        Box::new(BooleanQuery::new(clauses))
    };

    if fast_ranges.is_empty() {
        Ok(inner)
    } else {
        Ok(Box::new(FastFilterQuery::new(inner, fast_ranges)))
    }
}

/// Builds a deterministic cache key for a `bool.filter` clause list.
/// Returns `None` if any clause contains relative `"now"` date-math so time-dependent filters are
/// never cached across wall-clock time.
fn canonical_filter_key(filters: &[QueryNode]) -> Option<String> {
    let mut out = String::with_capacity(96);
    for (i, node) in filters.iter().enumerate() {
        if i > 0 {
            out.push('&');
        }
        write_canonical_node(node, &mut out)?;
    }
    Some(out)
}

fn value_contains_now(v: &Value) -> bool {
    match v {
        Value::String(s) => {
            let t = s.trim();
            t.len() >= 3 && t.as_bytes()[..3].eq_ignore_ascii_case(b"now")
        }
        _ => false,
    }
}

#[inline]
fn write_len_str(out: &mut String, s: &str) {
    use std::fmt::Write;
    let _ = write!(out, "{}:{}", s.len(), s);
}

fn write_canonical_node(node: &QueryNode, out: &mut String) -> Option<()> {
    use std::fmt::Write;
    match node {
        QueryNode::MatchAll { .. } => out.push_str("all;"),
        QueryNode::MatchNone => out.push_str("none;"),
        QueryNode::Term { field, value, .. } => {
            if value_contains_now(value) {
                return None;
            }
            out.push_str("term(");
            write_len_str(out, field);
            out.push('=');
            let vs = value.to_string();
            write_len_str(out, &vs);
            out.push_str(");");
        }
        QueryNode::Terms { field, values, .. } => {
            out.push_str("terms(");
            write_len_str(out, field);
            out.push_str("=[");
            for v in values {
                if value_contains_now(v) {
                    return None;
                }
                let vs = v.to_string();
                write_len_str(out, &vs);
                out.push(',');
            }
            out.push_str("]);");
        }
        QueryNode::Ids { values, .. } => {
            out.push_str("ids([");
            for v in values {
                write_len_str(out, v);
                out.push(',');
            }
            out.push_str("]);");
        }
        QueryNode::Range {
            field,
            gt,
            gte,
            lt,
            lte,
            ..
        } => {
            for bound in [gt, gte, lt, lte].into_iter().flatten() {
                if value_contains_now(bound) {
                    return None;
                }
            }
            out.push_str("range(");
            write_len_str(out, field);
            for (tag, b) in [("gt", gt), ("gte", gte), ("lt", lt), ("lte", lte)] {
                let _ = write!(out, ",{tag}=");
                if let Some(v) = b {
                    let vs = v.to_string();
                    write_len_str(out, &vs);
                } else {
                    out.push('-');
                }
            }
            out.push_str(");");
        }
        QueryNode::Exists { field } => {
            out.push_str("exists(");
            write_len_str(out, field);
            out.push_str(");");
        }
        QueryNode::Prefix { field, value, .. } => {
            out.push_str("prefix(");
            write_len_str(out, field);
            out.push('=');
            write_len_str(out, value);
            out.push_str(");");
        }
        QueryNode::Wildcard { field, value, .. } => {
            out.push_str("wildcard(");
            write_len_str(out, field);
            out.push('=');
            write_len_str(out, value);
            out.push_str(");");
        }
        QueryNode::Match {
            field,
            query,
            operator,
            ..
        } => {
            if value_contains_now(query) {
                return None;
            }
            out.push_str("match(");
            write_len_str(out, field);
            out.push('=');
            let qs = query.to_string();
            write_len_str(out, &qs);
            let _ = write!(out, ",{operator:?});");
        }
        QueryNode::MatchPhrase { field, query, .. } => {
            out.push_str("phrase(");
            write_len_str(out, field);
            out.push('=');
            write_len_str(out, query);
            out.push_str(");");
        }
        QueryNode::MatchPhrasePrefix { field, query, .. } => {
            out.push_str("phrase_prefix(");
            write_len_str(out, field);
            out.push('=');
            write_len_str(out, query);
            out.push_str(");");
        }
        QueryNode::Bool {
            must,
            filter,
            should,
            must_not,
            minimum_should_match,
            ..
        } => {
            out.push_str("bool(m=[");
            for c in must {
                write_canonical_node(c, out)?;
            }
            out.push_str("],f=[");
            for c in filter {
                write_canonical_node(c, out)?;
            }
            out.push_str("],s=[");
            for c in should {
                write_canonical_node(c, out)?;
            }
            out.push_str("],n=[");
            for c in must_not {
                write_canonical_node(c, out)?;
            }
            let _ = write!(out, "],msm={minimum_should_match:?});");
        }
        QueryNode::Nested { query } => {
            out.push_str("nested(");
            write_canonical_node(query, out)?;
            out.push_str(");");
        }
        QueryNode::MultiMatch { .. } | QueryNode::QueryString { .. } => return None,
    }
    Some(())
}

/// Segment-cached filter query backed by `SegmentFilterCache` (Sparse `Vec<u32>` or Dense bitset).
struct CachedSegmentFilterQuery {
    key: String,
    key_hash: u64,
    inner: Box<dyn Query>,
    cache: std::sync::Arc<crate::engine::SegmentFilterCache>,
}

impl std::fmt::Debug for CachedSegmentFilterQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedSegmentFilterQuery")
            .field("key", &self.key)
            .finish()
    }
}

impl CachedSegmentFilterQuery {
    fn new(
        key: String,
        inner: Box<dyn Query>,
        cache: std::sync::Arc<crate::engine::SegmentFilterCache>,
    ) -> Self {
        let key_hash = fxhash::hash64(key.as_bytes());
        Self {
            key,
            key_hash,
            inner,
            cache,
        }
    }
}

impl Clone for CachedSegmentFilterQuery {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            key_hash: self.key_hash,
            inner: self.inner.box_clone(),
            cache: std::sync::Arc::clone(&self.cache),
        }
    }
}

impl Query for CachedSegmentFilterQuery {
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        // Filter queries never need BM25 scoring; preserve real schema for sub-weights.
        let inner_weight = self
            .inner
            .weight(EnableScoring::disabled_from_schema(enable_scoring.schema()))?;
        Ok(Box::new(CachedSegmentFilterWeight {
            key: self.key.clone(),
            key_hash: self.key_hash,
            inner: inner_weight,
            cache: std::sync::Arc::clone(&self.cache),
        }))
    }
}

struct CachedSegmentFilterWeight {
    key: String,
    key_hash: u64,
    inner: Box<dyn Weight>,
    cache: std::sync::Arc<crate::engine::SegmentFilterCache>,
}

impl Weight for CachedSegmentFilterWeight {
    fn scorer(&self, reader: &SegmentReader, _boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let seg_id = reader.segment_id();
        if let Some(docset) = self.cache.get(seg_id, self.key_hash, &self.key) {
            if docset.is_empty() {
                return Ok(Box::new(tantivy::query::EmptyScorer));
            }
            return Ok(Box::new(crate::engine::CachedDocSetScorer::new(docset, 0.0)));
        }

        let inner_scorer = self.inner.scorer(reader, 0.0)?;
        let docset = std::sync::Arc::new(crate::engine::CachedDocSet::from_scorer(
            inner_scorer,
            reader.max_doc(),
        ));
        self.cache.insert(
            seg_id,
            self.key_hash,
            self.key.clone(),
            std::sync::Arc::clone(&docset),
        );
        if docset.is_empty() {
            return Ok(Box::new(tantivy::query::EmptyScorer));
        }
        Ok(Box::new(crate::engine::CachedDocSetScorer::new(docset, 0.0)))
    }

    fn explain(&self, _reader: &SegmentReader, _doc: DocId) -> tantivy::Result<Explanation> {
        Ok(Explanation::new("CachedSegmentFilterQuery", 0.0))
    }
}

#[derive(Debug, Clone)]
enum FastRangeSpec {
    F64 {
        lower: Bound<f64>,
        upper: Bound<f64>,
    },
    I64 {
        lower: Bound<i64>,
        upper: Bound<i64>,
    },
    Date {
        lower: Bound<tantivy::DateTime>,
        upper: Bound<tantivy::DateTime>,
    },
}

/// Lazy columnar fast-field range query with segment min/max O(1) pruning and O(1) `seek(target)`.
///
/// Unlike Tantivy's default `RangeQuery::new_term_bounds` (which scans every document in the
/// segment and allocates a BitSet eagerly), `FastRangeQuery` reports `size_hint() = max_doc` so
/// `Intersection` places it last and only probes the columnar array for docs surviving selective
/// inverted-index clauses.
#[derive(Debug, Clone)]
struct FastRangeQuery {
    field: String,
    spec: FastRangeSpec,
    score: Score,
}

impl FastRangeQuery {
    fn new(field: String, spec: FastRangeSpec, score: Score) -> Self {
        Self { field, spec, score }
    }
}

impl Query for FastRangeQuery {
    fn weight(&self, _enable_scoring: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        Ok(Box::new(FastRangeWeight {
            field: self.field.clone(),
            spec: self.spec.clone(),
            score: self.score,
        }))
    }
}

struct FastRangeWeight {
    field: String,
    spec: FastRangeSpec,
    score: Score,
}

#[inline]
fn val_in_bounds<T: PartialOrd>(val: T, lower: &Bound<T>, upper: &Bound<T>) -> bool {
    let lo_ok = match lower {
        Bound::Included(lo) => val >= *lo,
        Bound::Excluded(lo) => val > *lo,
        Bound::Unbounded => true,
    };
    if !lo_ok {
        return false;
    }
    match upper {
        Bound::Included(hi) => val <= *hi,
        Bound::Excluded(hi) => val < *hi,
        Bound::Unbounded => true,
    }
}

#[inline]
fn segment_disjoint<T: PartialOrd>(min_v: T, max_v: T, lower: &Bound<T>, upper: &Bound<T>) -> bool {
    let below_lower = match lower {
        Bound::Included(lo) => max_v < *lo,
        Bound::Excluded(lo) => max_v <= *lo,
        Bound::Unbounded => false,
    };
    if below_lower {
        return true;
    }
    match upper {
        Bound::Included(hi) => min_v > *hi,
        Bound::Excluded(hi) => min_v >= *hi,
        Bound::Unbounded => false,
    }
}

impl Weight for FastRangeWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let max_doc = reader.max_doc();
        if max_doc == 0 {
            return Ok(Box::new(tantivy::query::EmptyScorer));
        }
        let eff_score = self.score * boost;
        match &self.spec {
            FastRangeSpec::F64 { lower, upper } => {
                let Some(col) = reader.fast_fields().f64(&self.field).ok() else {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                };
                if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                }
                Ok(Box::new(FastRangeScorer::new(
                    col, max_doc, *lower, *upper, eff_score,
                )))
            }
            FastRangeSpec::I64 { lower, upper } => {
                let Some(col) = reader.fast_fields().i64(&self.field).ok() else {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                };
                if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                }
                Ok(Box::new(FastRangeScorer::new(
                    col, max_doc, *lower, *upper, eff_score,
                )))
            }
            FastRangeSpec::Date { lower, upper } => {
                let Some(col) = reader.fast_fields().date(&self.field).ok() else {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                };
                if segment_disjoint(col.min_value(), col.max_value(), lower, upper) {
                    return Ok(Box::new(tantivy::query::EmptyScorer));
                }
                Ok(Box::new(FastRangeScorer::new(
                    col, max_doc, *lower, *upper, eff_score,
                )))
            }
        }
    }

    fn explain(&self, _reader: &SegmentReader, _doc: DocId) -> tantivy::Result<Explanation> {
        Ok(Explanation::new("FastRangeQuery", self.score))
    }
}

struct FastRangeScorer<T: tantivy::columnar::MonotonicallyMappableToU64 + PartialOrd + Copy + Send + Sync + 'static> {
    col: tantivy::columnar::Column<T>,
    single_valued: bool,
    max_doc: DocId,
    current: DocId,
    lower: Bound<T>,
    upper: Bound<T>,
    score: Score,
}

impl<T: tantivy::columnar::MonotonicallyMappableToU64 + PartialOrd + Copy + Send + Sync + 'static>
    FastRangeScorer<T>
{
    fn new(
        col: tantivy::columnar::Column<T>,
        max_doc: DocId,
        lower: Bound<T>,
        upper: Bound<T>,
        score: Score,
    ) -> Self {
        let single_valued = matches!(
            col.index.get_cardinality(),
            tantivy::columnar::Cardinality::Full | tantivy::columnar::Cardinality::Optional
        );
        let mut s = Self {
            col,
            single_valued,
            max_doc,
            current: 0,
            lower,
            upper,
            score,
        };
        s.find_first_from(0);
        s
    }

    #[inline]
    fn doc_matches(&self, doc: DocId) -> bool {
        if self.single_valued {
            self.col
                .first(doc)
                .is_some_and(|v| val_in_bounds(v, &self.lower, &self.upper))
        } else {
            self.col
                .values_for_doc(doc)
                .any(|v| val_in_bounds(v, &self.lower, &self.upper))
        }
    }

    #[inline]
    fn find_first_from(&mut self, start: DocId) -> DocId {
        let mut d = start;
        while d < self.max_doc {
            if self.doc_matches(d) {
                self.current = d;
                return d;
            }
            d += 1;
        }
        self.current = TERMINATED;
        TERMINATED
    }
}

impl<T: tantivy::columnar::MonotonicallyMappableToU64 + PartialOrd + Copy + Send + Sync + 'static>
    DocSet for FastRangeScorer<T>
{
    #[inline]
    fn advance(&mut self) -> DocId {
        if self.current == TERMINATED {
            return TERMINATED;
        }
        self.find_first_from(self.current.saturating_add(1))
    }

    #[inline]
    fn seek(&mut self, target: DocId) -> DocId {
        if self.current == TERMINATED || target <= self.current {
            return self.current;
        }
        if target >= self.max_doc {
            self.current = TERMINATED;
            return TERMINATED;
        }
        self.find_first_from(target)
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.current
    }

    #[inline]
    fn size_hint(&self) -> u32 {
        self.max_doc
    }
}

impl<T: tantivy::columnar::MonotonicallyMappableToU64 + PartialOrd + Copy + Send + Sync + 'static>
    Scorer for FastRangeScorer<T>
{
    #[inline]
    fn score(&mut self) -> Score {
        self.score
    }
}
