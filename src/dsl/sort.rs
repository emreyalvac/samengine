use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use serde_json::Value;
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::columnar::{Column, StrColumn};
use tantivy::{DateTime, DocAddress, DocId, Score, SegmentOrdinal, SegmentReader};

use crate::engine::IndexRuntime;
use crate::error::{EngineError, EngineResult};
use crate::mapping::FieldType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    Asc,
    Desc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingOrder {
    First,
    #[default]
    Last,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortMode {
    Min,
    Max,
}

#[derive(Debug, Clone)]
pub enum SortTarget {
    Score,
    Doc,
    FastField { name: String, field_type: FieldType },
    Missing,
}

#[derive(Debug, Clone)]
pub struct SortClause {
    pub target: SortTarget,
    pub order: SortOrder,
    pub missing: MissingOrder,
    pub mode: SortMode,
}

pub fn parse_sort(
    sort_val: Option<&Value>,
    runtime: &IndexRuntime,
) -> EngineResult<Vec<SortClause>> {
    let Some(val) = sort_val else {
        return Ok(Vec::new());
    };

    let entries: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::String(_) | Value::Object(_) => vec![val],
        _ => {
            return Err(EngineError::QueryParsing(
                "sort must be a field name, object, or array of sort clauses".to_string(),
            ));
        }
    };

    let mut clauses = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            Value::String(field_name) => {
                let default_order = if field_name == "_score" {
                    SortOrder::Desc
                } else {
                    SortOrder::Asc
                };
                let default_mode = match default_order {
                    SortOrder::Asc => SortMode::Min,
                    SortOrder::Desc => SortMode::Max,
                };
                clauses.push(build_sort_clause(
                    field_name,
                    default_order,
                    MissingOrder::Last,
                    default_mode,
                    false,
                    runtime,
                )?);
            }
            Value::Object(map) => {
                if map.len() != 1 {
                    return Err(EngineError::QueryParsing(
                        "each sort object must contain exactly one field".to_string(),
                    ));
                }
                let (field_name, spec) = map.iter().next().unwrap();
                let (order, missing, mode_opt, ignore_unmapped) = match spec {
                    Value::String(dir) => (parse_order_str(dir)?, MissingOrder::Last, None, false),
                    Value::Object(spec_obj) => {
                        let mut ord = if field_name == "_score" {
                            SortOrder::Desc
                        } else {
                            SortOrder::Asc
                        };
                        let mut missing = MissingOrder::Last;
                        let mut mode_opt: Option<SortMode> = None;
                        let mut unmapped = false;
                        for (k, v) in spec_obj {
                            match k.as_str() {
                                "order" => {
                                    let s = v.as_str().ok_or_else(|| {
                                        EngineError::QueryParsing(
                                            "sort order must be \"asc\" or \"desc\"".to_string(),
                                        )
                                    })?;
                                    ord = parse_order_str(s)?;
                                }
                                "missing" => {
                                    if let Some(s) = v.as_str() {
                                        match s {
                                            "_first" => missing = MissingOrder::First,
                                            "_last" => missing = MissingOrder::Last,
                                            other => {
                                                return Err(EngineError::QueryParsing(format!(
                                                    "unsupported sort missing value [{other}]; expected \"_first\" or \"_last\""
                                                )));
                                            }
                                        }
                                    }
                                }
                                "mode" => {
                                    if let Some(s) = v.as_str() {
                                        match s.to_ascii_lowercase().as_str() {
                                            "min" => mode_opt = Some(SortMode::Min),
                                            "max" => mode_opt = Some(SortMode::Max),
                                            _ => {}
                                        }
                                    }
                                }
                                "unmapped_type" => {
                                    unmapped = true;
                                }
                                "nested" | "numeric_type" => {}
                                other => {
                                    return Err(EngineError::QueryParsing(format!(
                                        "unsupported sort parameter [{other}] on field [{field_name}]"
                                    )));
                                }
                            }
                        }
                        (ord, missing, mode_opt, unmapped)
                    }
                    _ => {
                        return Err(EngineError::QueryParsing(format!(
                            "invalid sort specification for field [{field_name}]"
                        )));
                    }
                };
                let mode = mode_opt.unwrap_or(match order {
                    SortOrder::Asc => SortMode::Min,
                    SortOrder::Desc => SortMode::Max,
                });
                clauses.push(build_sort_clause(
                    field_name,
                    order,
                    missing,
                    mode,
                    ignore_unmapped,
                    runtime,
                )?);
            }
            _ => {
                return Err(EngineError::QueryParsing(
                    "each sort entry must be a string or object".to_string(),
                ));
            }
        }
    }

    Ok(clauses)
}

/// Parses just `(order, missing)` tuples from a raw JSON `sort` spec for multi-index merge sorting
/// without requiring a single index's schema.
pub fn parse_sort_orders_only(sort_val: &Value) -> Vec<(SortOrder, MissingOrder)> {
    let entries: Vec<&Value> = match sort_val {
        Value::Array(arr) => arr.iter().collect(),
        Value::String(_) | Value::Object(_) => vec![sort_val],
        _ => return Vec::new(),
    };
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            Value::String(field_name) => {
                let ord = if field_name == "_score" {
                    SortOrder::Desc
                } else {
                    SortOrder::Asc
                };
                out.push((ord, MissingOrder::Last));
            }
            Value::Object(map) => {
                if let Some((field_name, spec)) = map.iter().next() {
                    let mut ord = if field_name == "_score" {
                        SortOrder::Desc
                    } else {
                        SortOrder::Asc
                    };
                    let mut missing = MissingOrder::Last;
                    match spec {
                        Value::String(dir) => {
                            if let Ok(o) = parse_order_str(dir) {
                                ord = o;
                            }
                        }
                        Value::Object(spec_obj) => {
                            if let Some(s) = spec_obj.get("order").and_then(|v| v.as_str()) {
                                if let Ok(o) = parse_order_str(s) {
                                    ord = o;
                                }
                            }
                            if spec_obj.get("missing").and_then(|v| v.as_str()) == Some("_first") {
                                missing = MissingOrder::First;
                            }
                        }
                        _ => {}
                    }
                    out.push((ord, missing));
                }
            }
            _ => {}
        }
    }
    out
}

/// Compares two serialized Elasticsearch `hit.sort` JSON values under `(order, missing)`.
pub fn compare_sort_json_values(
    a: Option<&Value>,
    b: Option<&Value>,
    order: SortOrder,
    missing: MissingOrder,
) -> Ordering {
    let a_missing = a.is_none() || a == Some(&Value::Null);
    let b_missing = b.is_none() || b == Some(&Value::Null);
    match (a_missing, b_missing) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return match missing {
                MissingOrder::First => Ordering::Less,
                MissingOrder::Last => Ordering::Greater,
            };
        }
        (false, true) => {
            return match missing {
                MissingOrder::First => Ordering::Greater,
                MissingOrder::Last => Ordering::Less,
            };
        }
        (false, false) => {}
    }

    let raw = match (a.unwrap(), b.unwrap()) {
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
                ia.cmp(&ib)
            } else {
                na.as_f64()
                    .unwrap_or(0.0)
                    .total_cmp(&nb.as_f64().unwrap_or(0.0))
            }
        }
        (Value::Bool(ba), Value::Bool(bb)) => ba.cmp(bb),
        (Value::String(sa), Value::String(sb)) => sa.cmp(sb),
        (va, vb) => va.to_string().cmp(&vb.to_string()),
    };
    match order {
        SortOrder::Asc => raw,
        SortOrder::Desc => raw.reverse(),
    }
}

fn parse_order_str(s: &str) -> EngineResult<SortOrder> {
    match s.to_ascii_lowercase().as_str() {
        "asc" => Ok(SortOrder::Asc),
        "desc" => Ok(SortOrder::Desc),
        other => Err(EngineError::QueryParsing(format!(
            "invalid sort order [{other}]; expected \"asc\" or \"desc\""
        ))),
    }
}

fn build_sort_clause(
    field_name: &str,
    order: SortOrder,
    missing: MissingOrder,
    mode: SortMode,
    ignore_unmapped: bool,
    runtime: &IndexRuntime,
) -> EngineResult<SortClause> {
    if field_name == "_score" {
        return Ok(SortClause {
            target: SortTarget::Score,
            order,
            missing,
            mode,
        });
    }
    if field_name == "_doc" {
        return Ok(SortClause {
            target: SortTarget::Doc,
            order,
            missing,
            mode,
        });
    }
    let Some(ftype) = runtime.mapping.field_type(field_name) else {
        if ignore_unmapped || runtime.is_system_index() {
            return Ok(SortClause {
                target: SortTarget::Missing,
                order,
                missing,
                mode,
            });
        }
        return Err(EngineError::IllegalArgument(format!(
            "cannot sort on unknown field [{field_name}] in index [{}]",
            runtime.name
        )));
    };
    if !ftype.is_fast() {
        return Err(EngineError::IllegalArgument(format!(
            "cannot sort on field [{field_name}] of type [{}]; sorting requires a fast field (keyword, numeric, boolean, or date)",
            ftype.as_str()
        )));
    }
    Ok(SortClause {
        target: SortTarget::FastField {
            name: field_name.to_string(),
            field_type: ftype,
        },
        order,
        missing,
        mode,
    })
}

#[derive(Debug, Clone)]
pub enum SortValue {
    Score(f32),
    Doc(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    DateMs(i64),
    Str(String),
    Missing,
}

impl SortValue {
    pub fn to_json(&self) -> Value {
        match self {
            SortValue::Score(s) => serde_json::json!(s),
            SortValue::Doc(d) => serde_json::json!(d),
            SortValue::I64(v) => serde_json::json!(v),
            SortValue::F64(v) => serde_json::json!(v),
            SortValue::Bool(b) => serde_json::json!(b),
            SortValue::DateMs(ms) => serde_json::json!(ms),
            SortValue::Str(s) => Value::String(s.clone()),
            SortValue::Missing => Value::Null,
        }
    }

    pub fn cmp_with_order(&self, other: &Self, order: SortOrder) -> Ordering {
        self.cmp_with_spec(other, order, MissingOrder::Last)
    }

    pub fn cmp_with_spec(
        &self,
        other: &Self,
        order: SortOrder,
        missing: MissingOrder,
    ) -> Ordering {
        match (self, other) {
            (SortValue::Missing, SortValue::Missing) => Ordering::Equal,
            (SortValue::Missing, _) => match missing {
                MissingOrder::First => Ordering::Less,
                MissingOrder::Last => Ordering::Greater,
            },
            (_, SortValue::Missing) => match missing {
                MissingOrder::First => Ordering::Greater,
                MissingOrder::Last => Ordering::Less,
            },
            (a, b) => {
                let raw = match (a, b) {
                    (SortValue::Score(x), SortValue::Score(y)) => x.total_cmp(y),
                    (SortValue::Doc(x), SortValue::Doc(y)) => x.cmp(y),
                    (SortValue::I64(x), SortValue::I64(y)) => x.cmp(y),
                    (SortValue::F64(x), SortValue::F64(y)) => x.total_cmp(y),
                    (SortValue::Bool(x), SortValue::Bool(y)) => x.cmp(y),
                    (SortValue::DateMs(x), SortValue::DateMs(y)) => x.cmp(y),
                    (SortValue::Str(x), SortValue::Str(y)) => x.cmp(y),
                    _ => Ordering::Equal,
                };
                match order {
                    SortOrder::Asc => raw,
                    SortOrder::Desc => raw.reverse(),
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SortedHit {
    pub doc_address: DocAddress,
    pub score: Score,
    pub sort_values: Vec<SortValue>,
    specs: Arc<[(SortOrder, MissingOrder)]>,
}

impl PartialEq for SortedHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for SortedHit {}

impl PartialOrd for SortedHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SortedHit {
    fn cmp(&self, other: &Self) -> Ordering {
        for ((a, b), &(order, missing)) in self
            .sort_values
            .iter()
            .zip(other.sort_values.iter())
            .zip(self.specs.iter())
        {
            let ord = a.cmp_with_spec(b, order, missing);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        (self.doc_address.segment_ord, self.doc_address.doc_id)
            .cmp(&(other.doc_address.segment_ord, other.doc_address.doc_id))
    }
}

pub struct MultiSortCollector {
    clauses: Vec<SortClause>,
    limit: usize,
    offset: usize,
}

impl MultiSortCollector {
    pub fn new(clauses: Vec<SortClause>, limit: usize, offset: usize) -> Self {
        Self {
            clauses,
            limit,
            offset,
        }
    }

    fn cap(&self) -> usize {
        self.limit.saturating_add(self.offset)
    }
}

enum SegmentColumnReader {
    Score,
    Doc,
    Missing,
    I64(Option<Column<i64>>, SortMode),
    F64(Option<Column<f64>>, SortMode),
    Bool(Option<Column<bool>>, SortMode),
    Date(Option<Column<DateTime>>, SortMode),
    Str(Option<StrColumn>, SortMode),
}

pub struct MultiSortSegmentCollector {
    segment_ord: SegmentOrdinal,
    readers: Vec<SegmentColumnReader>,
    specs: Arc<[(SortOrder, MissingOrder)]>,
    cap: usize,
    heap: BinaryHeap<SortedHit>,
}

impl Collector for MultiSortCollector {
    type Fruit = Vec<SortedHit>;
    type Child = MultiSortSegmentCollector;

    fn for_segment(
        &self,
        segment_local_id: SegmentOrdinal,
        segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        let ff = segment.fast_fields();
        let mut readers = Vec::with_capacity(self.clauses.len());
        let mut specs = Vec::with_capacity(self.clauses.len());

        for clause in &self.clauses {
            specs.push((clause.order, clause.missing));
            let reader = match &clause.target {
                SortTarget::Score => SegmentColumnReader::Score,
                SortTarget::Doc => SegmentColumnReader::Doc,
                SortTarget::Missing => SegmentColumnReader::Missing,
                SortTarget::FastField { name, field_type } => match field_type {
                    FieldType::Long | FieldType::Integer => {
                        SegmentColumnReader::I64(ff.i64(name).ok(), clause.mode)
                    }
                    FieldType::Float | FieldType::Double => {
                        SegmentColumnReader::F64(ff.f64(name).ok(), clause.mode)
                    }
                    FieldType::Boolean => {
                        SegmentColumnReader::Bool(ff.bool(name).ok(), clause.mode)
                    }
                    FieldType::Date => SegmentColumnReader::Date(ff.date(name).ok(), clause.mode),
                    FieldType::Keyword => SegmentColumnReader::Str(ff.str(name)?, clause.mode),
                    FieldType::Text => SegmentColumnReader::Missing,
                },
            };
            readers.push(reader);
        }

        Ok(MultiSortSegmentCollector {
            segment_ord: segment_local_id,
            readers,
            specs: Arc::from(specs),
            cap: self.cap(),
            heap: BinaryHeap::with_capacity(self.cap().min(1024) + 1),
        })
    }

    fn requires_scoring(&self) -> bool {
        self.clauses
            .iter()
            .any(|c| matches!(c.target, SortTarget::Score))
    }

    fn merge_fruits(&self, segment_fruits: Vec<Self::Fruit>) -> tantivy::Result<Self::Fruit> {
        let cap = self.cap();
        if cap == 0 {
            return Ok(Vec::new());
        }
        let mut all: Vec<SortedHit> = segment_fruits.into_iter().flatten().collect();
        all.sort();
        if self.offset >= all.len() {
            return Ok(Vec::new());
        }
        let end = cap.min(all.len());
        Ok(all.drain(self.offset..end).collect())
    }
}

impl SegmentCollector for MultiSortSegmentCollector {
    type Fruit = Vec<SortedHit>;

    fn collect(&mut self, doc: DocId, score: Score) {
        if self.cap == 0 {
            return;
        }
        let mut sort_values = Vec::with_capacity(self.readers.len());
        for reader in &self.readers {
            let val = match reader {
                SegmentColumnReader::Score => SortValue::Score(score),
                SegmentColumnReader::Doc => {
                    let key = ((self.segment_ord as u64) << 32) | (doc as u64);
                    SortValue::Doc(key)
                }
                SegmentColumnReader::Missing => SortValue::Missing,
                SegmentColumnReader::I64(Some(col), mode) => {
                    let mut best: Option<i64> = None;
                    for v in col.values_for_doc(doc) {
                        best = Some(match (best, mode) {
                            (None, _) => v,
                            (Some(cur), SortMode::Min) => cur.min(v),
                            (Some(cur), SortMode::Max) => cur.max(v),
                        });
                    }
                    best.map_or(SortValue::Missing, SortValue::I64)
                }
                SegmentColumnReader::F64(Some(col), mode) => {
                    let mut best: Option<f64> = None;
                    for v in col.values_for_doc(doc) {
                        best = Some(match (best, mode) {
                            (None, _) => v,
                            (Some(cur), SortMode::Min) => {
                                if v.total_cmp(&cur) == Ordering::Less {
                                    v
                                } else {
                                    cur
                                }
                            }
                            (Some(cur), SortMode::Max) => {
                                if v.total_cmp(&cur) == Ordering::Greater {
                                    v
                                } else {
                                    cur
                                }
                            }
                        });
                    }
                    best.map_or(SortValue::Missing, SortValue::F64)
                }
                SegmentColumnReader::Bool(Some(col), mode) => {
                    let mut best: Option<bool> = None;
                    for v in col.values_for_doc(doc) {
                        best = Some(match (best, mode) {
                            (None, _) => v,
                            (Some(cur), SortMode::Min) => cur & v,
                            (Some(cur), SortMode::Max) => cur | v,
                        });
                    }
                    best.map_or(SortValue::Missing, SortValue::Bool)
                }
                SegmentColumnReader::Date(Some(col), mode) => {
                    let mut best: Option<i64> = None;
                    for dt in col.values_for_doc(doc) {
                        let ms = dt.into_timestamp_millis();
                        best = Some(match (best, mode) {
                            (None, _) => ms,
                            (Some(cur), SortMode::Min) => cur.min(ms),
                            (Some(cur), SortMode::Max) => cur.max(ms),
                        });
                    }
                    best.map_or(SortValue::Missing, SortValue::DateMs)
                }
                SegmentColumnReader::Str(Some(col), mode) => {
                    let mut best_ord: Option<u64> = None;
                    for ord in col.term_ords(doc) {
                        best_ord = Some(match (best_ord, mode) {
                            (None, _) => ord,
                            (Some(cur), SortMode::Min) => cur.min(ord),
                            (Some(cur), SortMode::Max) => cur.max(ord),
                        });
                    }
                    if let Some(ord) = best_ord {
                        let mut buf = String::new();
                        if col.ord_to_str(ord, &mut buf).is_ok() {
                            SortValue::Str(buf)
                        } else {
                            SortValue::Missing
                        }
                    } else {
                        SortValue::Missing
                    }
                }
                _ => SortValue::Missing,
            };
            sort_values.push(val);
        }

        let hit = SortedHit {
            doc_address: DocAddress::new(self.segment_ord, doc),
            score,
            sort_values,
            specs: Arc::clone(&self.specs),
        };

        if self.heap.len() < self.cap {
            self.heap.push(hit);
        } else if let Some(worst) = self.heap.peek() {
            if hit < *worst {
                self.heap.pop();
                self.heap.push(hit);
            }
        }
    }

    fn harvest(self) -> Self::Fruit {
        self.heap.into_sorted_vec()
    }
}
