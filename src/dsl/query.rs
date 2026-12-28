use std::ops::Bound;

use serde_json::{Map, Value};
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, ConstScoreQuery, EmptyQuery, EnableScoring, Explanation,
    Occur, PhraseQuery, Query, RangeQuery, RegexQuery, Scorer, TermQuery, TermSetQuery, Weight,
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
        "match_phrase" | "match_phrase_prefix" => parse_match_phrase(body),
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

fn parse_match_phrase(body: &Value) -> EngineResult<QueryNode> {
    let obj = body.as_object().ok_or_else(|| {
        EngineError::QueryParsing("match_phrase body must be a JSON object".to_string())
    })?;
    if obj.len() != 1 {
        return Err(EngineError::QueryParsing(
            "match_phrase must target exactly one field".to_string(),
        ));
    }
    let (field, spec) = obj.iter().next().unwrap();
    match spec {
        Value::String(s) => Ok(QueryNode::MatchPhrase {
            field: field.clone(),
            query: s.clone(),
            boost: None,
        }),
        Value::Object(map) => {
            let q = map
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    EngineError::QueryParsing(format!(
                        "[match_phrase] on [{field}] requires string [query]"
                    ))
                })?
                .to_string();
            Ok(QueryNode::MatchPhrase {
                field: field.clone(),
                query: q,
                boost: parse_boost(map)?,
            })
        }
        _ => Err(EngineError::QueryParsing(format!(
            "[match_phrase] on [{field}] expects a string or object"
        ))),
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

        QueryNode::MultiMatch {
            query,
            fields,
            operator,
            boost,
        } => {
            let target_fields = expand_query_fields(runtime, fields);
            if target_fields.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            let qval = Value::String(query.clone());
            for (fname, ftype) in target_fields {
                if let Some(&handle) = runtime.handles.fields.get(&fname) {
                    if let Ok(q) =
                        build_field_match_query(runtime, handle, &fname, ftype, &qval, *operator)
                    {
                        clauses.push((Occur::Should, q));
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
                crate::simd::to_ascii_lowercase(value)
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
                crate::simd::to_ascii_lowercase(value)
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
            let trimmed = query.trim();
            if trimmed.is_empty() || trimmed == "*" || trimmed == "*:*" {
                return Ok(apply_boost(Box::new(AllQuery), *boost));
            }
            // Support simple `field:value` syntax from Kibana search bar.
            if let Some((f_part, v_part)) = trimmed.split_once(':') {
                let f_clean = f_part.trim();
                let v_clean = v_part.trim().trim_matches('"');
                if !f_clean.is_empty()
                    && !f_clean.contains(' ')
                    && (f_clean == "_id" || runtime.mapping.field_type(f_clean).is_some())
                {
                    if v_clean == "*" {
                        return build_tantivy_query(
                            &QueryNode::Exists {
                                field: f_clean.to_string(),
                            },
                            runtime,
                        );
                    }
                    if v_clean.contains('*') || v_clean.contains('?') {
                        return build_tantivy_query(
                            &QueryNode::Wildcard {
                                field: f_clean.to_string(),
                                value: v_clean.to_string(),
                                boost: *boost,
                            },
                            runtime,
                        );
                    }
                    return build_tantivy_query(
                        &QueryNode::Match {
                            field: f_clean.to_string(),
                            query: Value::String(v_clean.to_string()),
                            operator: *operator,
                            boost: *boost,
                        },
                        runtime,
                    );
                }
            }

            // Fallback: search across specified (or all text/keyword) fields.
            let target_fields = expand_query_fields(runtime, fields);
            if target_fields.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            let qval = Value::String(trimmed.to_string());
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for (fname, ftype) in target_fields {
                if let Some(&handle) = runtime.handles.fields.get(&fname) {
                    if let Ok(q) =
                        build_field_match_query(runtime, handle, &fname, ftype, &qval, *operator)
                    {
                        clauses.push((Occur::Should, q));
                    }
                }
            }
            if clauses.is_empty() {
                return Ok(Box::new(EmptyQuery));
            }
            Ok(apply_boost(Box::new(BooleanQuery::new(clauses)), *boost))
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

            let (lower_val, lower_inc) = match (gte, gt) {
                (Some(v), None) => (Some(v), true),
                (None, Some(v)) => (Some(v), false),
                _ => (None, false),
            };
            let (upper_val, upper_inc) = match (lte, lt) {
                (Some(v), None) => (Some(v), true),
                (None, Some(v)) => (Some(v), false),
                _ => (None, false),
            };

            let value_type = match ftype {
                FieldType::Long | FieldType::Integer => Type::I64,
                FieldType::Float | FieldType::Double => Type::F64,
                FieldType::Date => Type::Date,
                FieldType::Keyword => Type::Str,
                FieldType::Text | FieldType::Boolean => {
                    return Err(EngineError::IllegalArgument(format!(
                        "[range] query is not supported on field [{field}] of type [{}]",
                        ftype.as_str()
                    )));
                }
            };

            let lower_bound = match lower_val {
                Some(v) => {
                    let t = value_to_term(handle, field, ftype, v)?;
                    if lower_inc {
                        Bound::Included(t)
                    } else {
                        Bound::Excluded(t)
                    }
                }
                None => Bound::Unbounded,
            };

            let upper_bound = match upper_val {
                Some(v) => {
                    let t = value_to_term(handle, field, ftype, v)?;
                    if upper_inc {
                        Bound::Included(t)
                    } else {
                        Bound::Excluded(t)
                    }
                }
                None => Bound::Unbounded,
            };

            let rq: Box<dyn Query> = Box::new(RangeQuery::new_term_bounds(
                field.clone(),
                value_type,
                &lower_bound,
                &upper_bound,
            ));
            Ok(apply_boost(rq, *boost))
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

            for q in must {
                clauses.push((Occur::Must, build_tantivy_query(q, runtime)?));
            }
            for q in filter {
                let inner = build_tantivy_query(q, runtime)?;
                clauses.push((Occur::Must, Box::new(ConstScoreQuery::new(inner, 0.0))));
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

            // In ES, a bool query containing only `must_not` matches all docs that don't match must_not.
            if must.is_empty() && filter.is_empty() && should.is_empty() && !must_not.is_empty() {
                clauses.push((
                    Occur::Must,
                    Box::new(ConstScoreQuery::new(Box::new(AllQuery), 0.0)),
                ));
            }

            let bq = BooleanQuery::new(clauses);
            Ok(apply_boost(Box::new(bq), *boost))
        }

        QueryNode::Nested { query } => build_tantivy_query(query, runtime),

        QueryNode::Exists { field } => {
            // Allow `exists` on mapped fields, ancestor object prefixes, or system index fields.
            let is_known_prefix = runtime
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

fn expand_query_fields(runtime: &IndexRuntime, specs: &[String]) -> Vec<(String, FieldType)> {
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
                if crate::engine::wildcard_match(name, k) {
                    out.push((k.clone(), *ft));
                }
            }
        } else if let Some(ft) = runtime.mapping.field_type(name) {
            out.push((name.to_string(), ft));
        }
    }
    out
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
