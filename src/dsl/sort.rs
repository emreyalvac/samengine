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

#[derive(Debug, Clone)]
pub enum SortTarget {
    Score,
    FastField { name: String, field_type: FieldType },
    Missing,
}

#[derive(Debug, Clone)]
pub struct SortClause {
    pub target: SortTarget,
    pub order: SortOrder,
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
                clauses.push(build_sort_clause(field_name, default_order, false, runtime)?);
            }
            Value::Object(map) => {
                if map.len() != 1 {
                    return Err(EngineError::QueryParsing(
                        "each sort object must contain exactly one field".to_string(),
                    ));
                }
                let (field_name, spec) = map.iter().next().unwrap();
                let (order, ignore_unmapped) = match spec {
                    Value::String(dir) => (parse_order_str(dir)?, false),
                    Value::Object(spec_obj) => {
                        let mut ord = if field_name == "_score" {
                            SortOrder::Desc
                        } else {
                            SortOrder::Asc
                        };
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
                                "unmapped_type" => {
                                    unmapped = true;
                                }
                                "missing" | "mode" | "nested" | "numeric_type" => {}
                                other => {
                                    return Err(EngineError::QueryParsing(format!(
                                        "unsupported sort parameter [{other}] on field [{field_name}]"
                                    )));
                                }
                            }
                        }
                        (ord, unmapped)
                    }
                    _ => {
                        return Err(EngineError::QueryParsing(format!(
                            "invalid sort specification for field [{field_name}]"
                        )));
                    }
                };
                clauses.push(build_sort_clause(
                    field_name,
                    order,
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
    ignore_unmapped: bool,
    runtime: &IndexRuntime,
) -> EngineResult<SortClause> {
    if field_name == "_score" || field_name == "_doc" {
        return Ok(SortClause {
            target: SortTarget::Score,
            order,
        });
    }
    let Some(ftype) = runtime.mapping.field_type(field_name) else {
        if ignore_unmapped || runtime.is_system_index() {
            return Ok(SortClause {
                target: SortTarget::Missing,
                order,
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
    })
}

#[derive(Debug, Clone)]
pub enum SortValue {
    Score(f32),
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
            SortValue::I64(v) => serde_json::json!(v),
            SortValue::F64(v) => serde_json::json!(v),
            SortValue::Bool(b) => serde_json::json!(b),
            SortValue::DateMs(ms) => serde_json::json!(ms),
            SortValue::Str(s) => Value::String(s.clone()),
            SortValue::Missing => Value::Null,
        }
    }

    pub fn cmp_with_order(&self, other: &Self, order: SortOrder) -> Ordering {
        match (self, other) {
            (SortValue::Missing, SortValue::Missing) => Ordering::Equal,
            (SortValue::Missing, _) => Ordering::Greater,
            (_, SortValue::Missing) => Ordering::Less,
            (a, b) => {
                let raw = match (a, b) {
                    (SortValue::Score(x), SortValue::Score(y)) => x.total_cmp(y),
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
    orders: Arc<[SortOrder]>,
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
        for ((a, b), order) in self
            .sort_values
            .iter()
            .zip(other.sort_values.iter())
            .zip(self.orders.iter())
        {
            let ord = a.cmp_with_order(b, *order);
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
    Missing,
    I64(Option<Column<i64>>),
    F64(Option<Column<f64>>),
    Bool(Option<Column<bool>>),
    Date(Option<Column<DateTime>>),
    Str(Option<StrColumn>),
}

pub struct MultiSortSegmentCollector {
    segment_ord: SegmentOrdinal,
    readers: Vec<SegmentColumnReader>,
    orders: Arc<[SortOrder]>,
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
        let mut orders = Vec::with_capacity(self.clauses.len());

        for clause in &self.clauses {
            orders.push(clause.order);
            let reader = match &clause.target {
                SortTarget::Score => SegmentColumnReader::Score,
                SortTarget::Missing => SegmentColumnReader::Missing,
                SortTarget::FastField { name, field_type } => match field_type {
                    FieldType::Long | FieldType::Integer => {
                        SegmentColumnReader::I64(ff.i64(name).ok())
                    }
                    FieldType::Float | FieldType::Double => {
                        SegmentColumnReader::F64(ff.f64(name).ok())
                    }
                    FieldType::Boolean => SegmentColumnReader::Bool(ff.bool(name).ok()),
                    FieldType::Date => SegmentColumnReader::Date(ff.date(name).ok()),
                    FieldType::Keyword => SegmentColumnReader::Str(ff.str(name)?),
                    FieldType::Text => SegmentColumnReader::Missing,
                },
            };
            readers.push(reader);
        }

        Ok(MultiSortSegmentCollector {
            segment_ord: segment_local_id,
            readers,
            orders: Arc::from(orders),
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
                SegmentColumnReader::Missing => SortValue::Missing,
                SegmentColumnReader::I64(Some(col)) => match col.values_for_doc(doc).next() {
                    Some(v) => SortValue::I64(v),
                    None => SortValue::Missing,
                },
                SegmentColumnReader::F64(Some(col)) => match col.values_for_doc(doc).next() {
                    Some(v) => SortValue::F64(v),
                    None => SortValue::Missing,
                },
                SegmentColumnReader::Bool(Some(col)) => match col.values_for_doc(doc).next() {
                    Some(v) => SortValue::Bool(v),
                    None => SortValue::Missing,
                },
                SegmentColumnReader::Date(Some(col)) => match col.values_for_doc(doc).next() {
                    Some(dt) => SortValue::DateMs(dt.into_timestamp_millis()),
                    None => SortValue::Missing,
                },
                SegmentColumnReader::Str(Some(col)) => {
                    if let Some(ord) = col.term_ords(doc).next() {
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
            orders: Arc::clone(&self.orders),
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
