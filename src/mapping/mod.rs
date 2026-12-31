use std::collections::BTreeMap;

use chrono::{DateTime as ChronoDateTime, Datelike, NaiveDate, NaiveDateTime, Timelike, Utc};
use serde_json::{json, Map, Value};
use simd_json::prelude::*;
use simd_json::BorrowedValue;
use tantivy::schema::{
    DateOptions, DateTimePrecision, Field, Schema, SchemaBuilder, FAST, INDEXED, STORED, STRING,
    TEXT,
};
use tantivy::{DateTime as TantivyDateTime, TantivyDocument};

use crate::error::{EngineError, EngineResult};
use crate::models::MappingsSpec;
use crate::vector::{VectorFieldSpec, VectorSimilarity};

pub const INTERNAL_ID_FIELD: &str = "_id";
pub const INTERNAL_ID_HASH_FIELD: &str = "_id_hash";
pub const INTERNAL_SOURCE_FIELD: &str = "_source";
pub const INTERNAL_FIELD_NAMES: &str = "_field_names";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    Text,
    Keyword,
    Long,
    Integer,
    Float,
    Double,
    Boolean,
    Date,
}

impl FieldType {
    pub fn from_es_str(s: &str) -> EngineResult<Self> {
        match s {
            "text" => Ok(FieldType::Text),
            "keyword" | "constant_keyword" | "ip" | "version" | "binary" | "token_count" => {
                Ok(FieldType::Keyword)
            }
            "long" | "short" | "byte" | "unsigned_long" => Ok(FieldType::Long),
            "integer" => Ok(FieldType::Integer),
            "float" | "half_float" => Ok(FieldType::Float),
            "double" | "scaled_float" => Ok(FieldType::Double),
            "boolean" => Ok(FieldType::Boolean),
            "date" | "date_nanos" => Ok(FieldType::Date),
            other => Err(EngineError::MapperParsing(format!(
                "unsupported field type [{other}]; supported types are: text, keyword, long, integer, float, double, boolean, date"
            ))),
        }
    }

    pub fn is_fast(&self) -> bool {
        !matches!(self, FieldType::Text)
    }

    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            FieldType::Long | FieldType::Integer | FieldType::Float | FieldType::Double
        )
    }

    pub fn is_integer_backed(&self) -> bool {
        matches!(self, FieldType::Long | FieldType::Integer)
    }

    pub fn is_float_backed(&self) -> bool {
        matches!(self, FieldType::Float | FieldType::Double)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            FieldType::Text => "text",
            FieldType::Keyword => "keyword",
            FieldType::Long => "long",
            FieldType::Integer => "integer",
            FieldType::Float => "float",
            FieldType::Double => "double",
            FieldType::Boolean => "boolean",
            FieldType::Date => "date",
        }
    }
}

/// Controls how fields arriving after the Tantivy schema is frozen are handled.
///
/// Tantivy schemas are immutable once an index is created:
/// - `StoreOnly` (`"dynamic": false`, default): unknown fields are preserved inside `_source`
///   without data loss, but are not indexed or searchable. Querying an unmapped field still
///   returns a `400` error on user indices rather than silently returning 0 hits.
/// - `Strict` (`"dynamic": "strict"`): indexing a document with any unknown field fails with
///   HTTP `400` (`strict_dynamic_mapping_exception`), except under sub-objects explicitly marked
///   `"dynamic": true` or `"enabled": false` (required by Kibana `.kibana` system mappings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DynamicMode {
    #[default]
    StoreOnly,
    Strict,
}

impl DynamicMode {
    pub fn from_es_value(v: Option<&Value>) -> EngineResult<Self> {
        match v {
            None => Ok(DynamicMode::StoreOnly),
            Some(Value::Bool(false)) => Ok(DynamicMode::StoreOnly),
            Some(Value::String(s)) if s == "false" => Ok(DynamicMode::StoreOnly),
            Some(Value::String(s)) if s == "strict" => Ok(DynamicMode::Strict),
            Some(Value::Bool(true)) => Ok(DynamicMode::StoreOnly),
            Some(Value::String(s)) if s == "true" => Ok(DynamicMode::StoreOnly),
            Some(_) => Err(EngineError::MapperParsing(
                "mappings.dynamic must be false, true, or \"strict\"".to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FieldMapping {
    pub name: String,
    pub field_type: FieldType,
    /// Multi-field sub-fields (e.g. `title.keyword`) populated from the same JSON value.
    pub sub_fields: Vec<(String, FieldType)>,
}

#[derive(Debug, Clone)]
pub struct IndexMapping {
    pub dynamic: DynamicMode,
    /// Whether raw `_source` JSON is stored in Tantivy (`_source.enabled`, default `true`).
    /// Setting `"_source": { "enabled": false }` skips storing raw JSON documents, cutting RAM
    /// usage dramatically for search/aggregation-only indices.
    pub source_enabled: bool,
    /// All indexed field definitions keyed by full dotted name (including multi-fields).
    pub fields: BTreeMap<String, FieldType>,
    /// Primary fields and their attached multi-fields for document ingestion.
    pub primary_fields: BTreeMap<String, FieldMapping>,
    /// Dense vector fields (`type: "dense_vector"`) backed by the SIMD HNSW `VectorStore`.
    pub vector_fields: BTreeMap<String, VectorFieldSpec>,
    /// Object subtrees explicitly configured with `"dynamic": true`, `"enabled": false`,
    /// `"type": "object"`, or `"type": "flattened"` where arbitrary child fields are stored
    /// in `_source` even if the top-level mapping is `"strict"`.
    pub flexible_prefixes: Vec<String>,
    /// Object subtrees configured with `"enabled": false` whose contents are stored in `_source`
    /// only (neither indexed nor recorded in `_field_names`).
    pub disabled_prefixes: Vec<String>,
    /// Optional raw ES `_meta` block (used by Kibana to track migration metadata).
    pub meta: Option<Value>,
}

impl IndexMapping {
    pub fn from_spec(spec: Option<&MappingsSpec>) -> EngineResult<Option<Self>> {
        let Some(spec) = spec else {
            return Ok(None);
        };
        let dynamic = DynamicMode::from_es_value(spec.dynamic.as_ref())?;
        let source_enabled = spec._source.as_ref().map(|s| s.enabled).unwrap_or(true);
        let Some(props) = spec.properties.as_ref() else {
            return Ok(None);
        };
        if props.is_empty() {
            return Ok(None);
        }

        let mut fields = BTreeMap::new();
        let mut primary_fields = BTreeMap::new();
        let mut vector_fields = BTreeMap::new();
        let mut flexible_prefixes = Vec::new();
        let mut disabled_prefixes = Vec::new();
        parse_properties(
            "",
            props,
            &mut fields,
            &mut primary_fields,
            &mut vector_fields,
            &mut flexible_prefixes,
            &mut disabled_prefixes,
        )?;

        Ok(Some(Self {
            dynamic,
            source_enabled,
            fields,
            primary_fields,
            vector_fields,
            flexible_prefixes,
            disabled_prefixes,
            meta: spec._meta.clone(),
        }))
    }

    pub fn dynamic_from_spec(spec: Option<&MappingsSpec>) -> EngineResult<DynamicMode> {
        DynamicMode::from_es_value(spec.and_then(|s| s.dynamic.as_ref()))
    }

    pub fn source_enabled_from_spec(spec: Option<&MappingsSpec>) -> bool {
        spec.and_then(|s| s._source.as_ref())
            .map(|s| s.enabled)
            .unwrap_or(true)
    }

    /// Infer an immutable mapping from the first indexed JSON document when an index was created
    /// without explicit `mappings.properties`.
    pub fn infer_from_document(
        doc: &Value,
        dynamic: DynamicMode,
        source_enabled: bool,
    ) -> EngineResult<Self> {
        let obj = doc.as_object().ok_or_else(|| {
            EngineError::MapperParsing("document body must be a JSON object".to_string())
        })?;

        let mut fields = BTreeMap::new();
        let mut primary_fields = BTreeMap::new();
        infer_object_fields("", obj, &mut fields, &mut primary_fields);

        Ok(Self {
            dynamic,
            source_enabled,
            fields,
            primary_fields,
            vector_fields: BTreeMap::new(),
            flexible_prefixes: Vec::new(),
            disabled_prefixes: Vec::new(),
            meta: None,
        })
    }

    pub fn is_under_flexible_prefix(&self, path: &str) -> bool {
        self.flexible_prefixes.iter().any(|prefix| {
            path == prefix
                || (path.starts_with(prefix)
                    && path.as_bytes().get(prefix.len()) == Some(&b'.'))
        })
    }

    pub fn is_under_disabled_prefix(&self, path: &str) -> bool {
        self.disabled_prefixes.iter().any(|prefix| {
            path == prefix
                || (path.starts_with(prefix)
                    && path.as_bytes().get(prefix.len()) == Some(&b'.'))
        })
    }

    pub fn build_tantivy_schema(&self) -> (Schema, SchemaFields) {
        let mut builder = SchemaBuilder::new();
        let id_field = builder.add_text_field(INTERNAL_ID_FIELD, STRING | STORED);
        let id_hash_field = if !self.vector_fields.is_empty() {
            Some(builder.add_u64_field(INTERNAL_ID_HASH_FIELD, FAST))
        } else {
            None
        };
        let source_field = if self.source_enabled {
            Some(builder.add_text_field(INTERNAL_SOURCE_FIELD, STORED))
        } else {
            None
        };
        let field_names_field = builder.add_text_field(INTERNAL_FIELD_NAMES, STRING);

        let mut field_handles = BTreeMap::new();
        for (name, ftype) in &self.fields {
            let handle = match ftype {
                FieldType::Text => builder.add_text_field(name, TEXT),
                FieldType::Keyword => builder.add_text_field(name, STRING | FAST),
                FieldType::Long | FieldType::Integer => builder.add_i64_field(name, INDEXED | FAST),
                FieldType::Float | FieldType::Double => builder.add_f64_field(name, INDEXED | FAST),
                FieldType::Boolean => builder.add_bool_field(name, INDEXED | FAST),
                FieldType::Date => {
                    let opts = DateOptions::from(INDEXED | FAST)
                        .set_precision(DateTimePrecision::Milliseconds);
                    builder.add_date_field(name, opts)
                }
            };
            field_handles.insert(name.clone(), handle);
        }

        let schema = builder.build();
        let handles = SchemaFields {
            id_field,
            id_hash_field,
            source_field,
            field_names_field,
            fields: field_handles,
        };
        (schema, handles)
    }

    pub fn field_type(&self, name: &str) -> Option<FieldType> {
        self.fields.get(name).copied()
    }

    /// Renders this mapping as an Elasticsearch-compatible `mappings` JSON object for
    /// `GET /{index}/_mapping` and `GET /{index}`.
    pub fn to_es_mapping_json(&self) -> Value {
        let mut props_root = Map::new();

        for primary in self.primary_fields.values() {
            let mut field_obj = Map::new();
            field_obj.insert(
                "type".to_string(),
                Value::String(primary.field_type.as_str().to_string()),
            );
            if !primary.sub_fields.is_empty() {
                let mut sub_map = Map::new();
                for (sub_full, sub_type) in &primary.sub_fields {
                    let sub_short = sub_full
                        .strip_prefix(&format!("{}.", primary.name))
                        .unwrap_or(sub_full);
                    sub_map.insert(
                        sub_short.to_string(),
                        json!({ "type": sub_type.as_str() }),
                    );
                }
                field_obj.insert("fields".to_string(), Value::Object(sub_map));
            }
            insert_nested_property(&mut props_root, &primary.name, Value::Object(field_obj));
        }

        for (vname, vspec) in &self.vector_fields {
            insert_nested_property(
                &mut props_root,
                vname,
                json!({
                    "type": "dense_vector",
                    "dims": vspec.dims,
                    "similarity": vspec.similarity.as_str()
                }),
            );
        }

        let mut root = Map::new();
        if let Some(meta) = &self.meta {
            root.insert("_meta".to_string(), meta.clone());
        }
        if self.dynamic == DynamicMode::Strict {
            root.insert("dynamic".to_string(), Value::String("strict".to_string()));
        }
        if !self.source_enabled {
            root.insert("_source".to_string(), json!({ "enabled": false }));
        }
        root.insert("properties".to_string(), Value::Object(props_root));
        Value::Object(root)
    }

    /// Populates Elasticsearch `_field_caps` entries for Kibana Index Patterns & Discover.
    pub fn collect_field_caps(&self, out: &mut Map<String, Value>) {
        // Built-in ES metadata fields expected by Kibana
        out.entry("_id".to_string()).or_insert_with(|| {
            json!({ "_id": { "type": "_id", "searchable": true, "aggregatable": false } })
        });
        out.entry("_index".to_string()).or_insert_with(|| {
            json!({ "_index": { "type": "_index", "searchable": true, "aggregatable": true } })
        });
        out.entry("_source".to_string()).or_insert_with(|| {
            json!({ "_source": { "type": "_source", "searchable": false, "aggregatable": false } })
        });
        out.entry("_score".to_string()).or_insert_with(|| {
            json!({ "_score": { "type": "_score", "searchable": false, "aggregatable": false } })
        });

        for (name, ftype) in &self.fields {
            let es_type = ftype.as_str();
            let aggregatable = ftype.is_fast();
            let entry = out
                .entry(name.clone())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(type_map) = entry {
                type_map.insert(
                    es_type.to_string(),
                    json!({
                        "type": es_type,
                        "searchable": true,
                        "aggregatable": aggregatable,
                    }),
                );
            }
        }

        for vname in self.vector_fields.keys() {
            let entry = out
                .entry(vname.clone())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(type_map) = entry {
                type_map.insert(
                    "dense_vector".to_string(),
                    json!({
                        "type": "dense_vector",
                        "searchable": true,
                        "aggregatable": false,
                    }),
                );
            }
        }
    }
}

fn insert_nested_property(root: &mut Map<String, Value>, dotted_path: &str, leaf: Value) {
    let parts: Vec<&str> = dotted_path.split('.').collect();
    if parts.len() == 1 {
        root.insert(parts[0].to_string(), leaf);
        return;
    }

    let mut current = root;
    for part in &parts[..parts.len() - 1] {
        let entry = current
            .entry((*part).to_string())
            .or_insert_with(|| json!({ "properties": {} }));
        if !entry.is_object() {
            *entry = json!({ "properties": {} });
        }
        let obj = entry.as_object_mut().unwrap();
        let props = obj
            .entry("properties".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        current = props.as_object_mut().unwrap();
    }
    current.insert(parts[parts.len() - 1].to_string(), leaf);
}

#[derive(Debug, Clone)]
pub struct SchemaFields {
    pub id_field: Field,
    pub id_hash_field: Option<Field>,
    pub source_field: Option<Field>,
    pub field_names_field: Field,
    pub fields: BTreeMap<String, Field>,
}

fn parse_properties(
    prefix: &str,
    props: &Map<String, Value>,
    fields: &mut BTreeMap<String, FieldType>,
    primary_fields: &mut BTreeMap<String, FieldMapping>,
    vector_fields: &mut BTreeMap<String, VectorFieldSpec>,
    flexible_prefixes: &mut Vec<String>,
    disabled_prefixes: &mut Vec<String>,
) -> EngineResult<()> {
    for (raw_name, def) in props {
        if raw_name.starts_with('_') {
            return Err(EngineError::MapperParsing(format!(
                "field name [{raw_name}] cannot start with '_' (reserved for metadata)"
            )));
        }
        let full_name = if prefix.is_empty() {
            raw_name.clone()
        } else {
            format!("{prefix}.{raw_name}")
        };

        let def_obj = def.as_object().ok_or_else(|| {
            EngineError::MapperParsing(format!("mapping for [{full_name}] must be a JSON object"))
        })?;

        let enabled = def_obj
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let sub_dynamic_overrides_strict = match def_obj.get("dynamic") {
            Some(Value::Bool(_)) => true,
            Some(Value::String(s)) => s != "strict",
            _ => false,
        };

        let type_opt = def_obj.get("type").and_then(|v| v.as_str());

        if !enabled {
            disabled_prefixes.push(full_name.clone());
            flexible_prefixes.push(full_name);
            continue;
        }

        if sub_dynamic_overrides_strict || matches!(type_opt, Some("object") | Some("flattened")) {
            flexible_prefixes.push(full_name.clone());
        }

        if let Some(nested_props) = def_obj.get("properties") {
            let nested_map = nested_props.as_object().ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "properties for [{full_name}] must be a JSON object"
                ))
            })?;
            parse_properties(
                &full_name,
                nested_map,
                fields,
                primary_fields,
                vector_fields,
                flexible_prefixes,
                disabled_prefixes,
            )?;
            continue;
        }

        // Dense vector fields (`type: "dense_vector"`)
        if type_opt == Some("dense_vector") {
            let dims = def_obj
                .get("dims")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    EngineError::MapperParsing(format!(
                        "dense_vector field [{full_name}] must specify positive integer [dims]"
                    ))
                })? as usize;
            if dims == 0 || dims > 4096 {
                return Err(EngineError::MapperParsing(format!(
                    "dense_vector [{full_name}] dims must be between 1 and 4096, got [{dims}]"
                )));
            }
            let similarity = match def_obj.get("similarity").and_then(|v| v.as_str()) {
                Some(s) => VectorSimilarity::from_es_str(s)?,
                None => VectorSimilarity::Cosine,
            };
            let mut spec = VectorFieldSpec::new(dims, similarity);
            if let Some(opts) = def_obj.get("index_options").and_then(|v| v.as_object()) {
                if let Some(m) = opts.get("m").and_then(|v| v.as_u64()) {
                    spec.m = (m as usize).clamp(4, 64);
                }
                if let Some(ef) = opts.get("ef_construction").and_then(|v| v.as_u64()) {
                    spec.ef_construction = (ef as usize).clamp(16, 1024);
                }
            }
            vector_fields.insert(full_name, spec);
            continue;
        }

        // Object / nested / flattened / dynamic containers without explicit child properties
        if matches!(type_opt, Some("object") | Some("nested") | Some("flattened"))
            || (type_opt.is_none() && (sub_dynamic_overrides_strict || def_obj.contains_key("dynamic")))
        {
            flexible_prefixes.push(full_name);
            continue;
        }

        let type_str = type_opt.ok_or_else(|| {
            EngineError::MapperParsing(format!(
                "mapping for [{full_name}] must specify a string 'type'"
            ))
        })?;
        let ftype = FieldType::from_es_str(type_str)?;
        fields.insert(full_name.clone(), ftype);

        let mut sub_fields = Vec::new();
        if let Some(multi) = def_obj.get("fields") {
            let multi_obj = multi.as_object().ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "multi-fields for [{full_name}] must be a JSON object"
                ))
            })?;
            for (sub_name, sub_def) in multi_obj {
                let sub_type_str = sub_def
                    .as_object()
                    .and_then(|o| o.get("type"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        EngineError::MapperParsing(format!(
                            "multi-field [{full_name}.{sub_name}] must specify a string 'type'"
                        ))
                    })?;
                let sub_type = FieldType::from_es_str(sub_type_str)?;
                let sub_full = format!("{full_name}.{sub_name}");
                fields.insert(sub_full.clone(), sub_type);
                sub_fields.push((sub_full, sub_type));
            }
        }

        primary_fields.insert(
            full_name.clone(),
            FieldMapping {
                name: full_name,
                field_type: ftype,
                sub_fields,
            },
        );
    }
    Ok(())
}

fn infer_object_fields(
    prefix: &str,
    obj: &Map<String, Value>,
    fields: &mut BTreeMap<String, FieldType>,
    primary_fields: &mut BTreeMap<String, FieldMapping>,
) {
    for (key, value) in obj {
        if key.starts_with('_') {
            continue;
        }
        let full_name = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        infer_value_field(&full_name, value, fields, primary_fields);
    }
}

fn infer_value_field(
    full_name: &str,
    value: &Value,
    fields: &mut BTreeMap<String, FieldType>,
    primary_fields: &mut BTreeMap<String, FieldMapping>,
) {
    match value {
        Value::Null => {}
        Value::Bool(_) => {
            fields.insert(full_name.to_string(), FieldType::Boolean);
            primary_fields.insert(
                full_name.to_string(),
                FieldMapping {
                    name: full_name.to_string(),
                    field_type: FieldType::Boolean,
                    sub_fields: vec![],
                },
            );
        }
        Value::Number(n) => {
            let ftype = if n.is_i64() || n.is_u64() {
                FieldType::Long
            } else {
                FieldType::Double
            };
            fields.insert(full_name.to_string(), ftype);
            primary_fields.insert(
                full_name.to_string(),
                FieldMapping {
                    name: full_name.to_string(),
                    field_type: ftype,
                    sub_fields: vec![],
                },
            );
        }
        Value::String(s) => {
            if parse_iso_date_strict(s).is_some() {
                fields.insert(full_name.to_string(), FieldType::Date);
                primary_fields.insert(
                    full_name.to_string(),
                    FieldMapping {
                        name: full_name.to_string(),
                        field_type: FieldType::Date,
                        sub_fields: vec![],
                    },
                );
            } else {
                // Mirror Elasticsearch dynamic string mapping: `text` + `.keyword` multi-field.
                let kw_name = format!("{full_name}.keyword");
                fields.insert(full_name.to_string(), FieldType::Text);
                fields.insert(kw_name.clone(), FieldType::Keyword);
                primary_fields.insert(
                    full_name.to_string(),
                    FieldMapping {
                        name: full_name.to_string(),
                        field_type: FieldType::Text,
                        sub_fields: vec![(kw_name, FieldType::Keyword)],
                    },
                );
            }
        }
        Value::Array(arr) => {
            let mut saw_scalar = false;
            for item in arr {
                match item {
                    Value::Null => {}
                    Value::Object(map) => {
                        infer_object_fields(full_name, map, fields, primary_fields);
                    }
                    Value::Array(_) => {
                        infer_value_field(full_name, item, fields, primary_fields);
                    }
                    other => {
                        if !saw_scalar {
                            infer_value_field(full_name, other, fields, primary_fields);
                            saw_scalar = true;
                        }
                    }
                }
            }
        }
        Value::Object(map) => {
            infer_object_fields(full_name, map, fields, primary_fields);
        }
    }
}

/// Convert a `serde_json::Value` document into a `TantivyDocument` plus extracted `dense_vector`
/// payloads using a zero-intermediate-Vec recursive visitor with a single reusable path buffer.
pub fn json_to_tantivy_doc(
    id: &str,
    source_json: &Value,
    raw_source: &str,
    mapping: &IndexMapping,
    handles: &SchemaFields,
) -> EngineResult<(TantivyDocument, Vec<String>, Vec<(String, Vec<f32>)>)> {
    let obj = source_json.as_object().ok_or_else(|| {
        EngineError::MapperParsing("document body must be a JSON object".to_string())
    })?;

    let mut doc = TantivyDocument::new();
    doc.add_text(handles.id_field, id);
    if let Some(ihf) = handles.id_hash_field {
        doc.add_u64(ihf, fxhash::hash64(id.as_bytes()));
    }
    if let Some(sf) = handles.source_field {
        doc.add_text(sf, raw_source);
    }

    let mut path_buf = String::with_capacity(64);
    let mut unknown_fields: Vec<String> = Vec::new();
    let mut vectors: Vec<(String, Vec<f32>)> = Vec::new();
    visit_serde_object(
        obj,
        &mut path_buf,
        mapping,
        handles,
        &mut doc,
        &mut unknown_fields,
        &mut vectors,
    )?;

    Ok((doc, unknown_fields, vectors))
}

fn visit_serde_object(
    obj: &Map<String, Value>,
    path_buf: &mut String,
    mapping: &IndexMapping,
    handles: &SchemaFields,
    doc: &mut TantivyDocument,
    unknown_fields: &mut Vec<String>,
    vectors: &mut Vec<(String, Vec<f32>)>,
) -> EngineResult<()> {
    let base_len = path_buf.len();
    for (k, v) in obj {
        if base_len > 0 {
            path_buf.push('.');
        }
        path_buf.push_str(k);

        if mapping.is_under_disabled_prefix(path_buf.as_str()) {
            path_buf.truncate(base_len);
            continue;
        }

        if let Some(vspec) = mapping.vector_fields.get(path_buf.as_str()) {
            if !v.is_null() {
                let vec_data = parse_serde_dense_vector(path_buf.as_str(), v, *vspec)?;
                doc.add_text(handles.field_names_field, path_buf.as_str());
                vectors.push((path_buf.clone(), vec_data));
            }
            path_buf.truncate(base_len);
            continue;
        }

        match v {
            Value::Null => {}
            Value::Object(nested) => {
                if !nested.is_empty() {
                    doc.add_text(handles.field_names_field, path_buf.as_str());
                    visit_serde_object(
                        nested,
                        path_buf,
                        mapping,
                        handles,
                        doc,
                        unknown_fields,
                        vectors,
                    )?;
                }
            }
            Value::Array(items) => {
                for item in items {
                    match item {
                        Value::Null => {}
                        Value::Object(nested) => {
                            if !nested.is_empty() {
                                doc.add_text(handles.field_names_field, path_buf.as_str());
                                visit_serde_object(
                                    nested,
                                    path_buf,
                                    mapping,
                                    handles,
                                    doc,
                                    unknown_fields,
                                    vectors,
                                )?;
                            }
                        }
                        other => {
                            index_serde_leaf(
                                path_buf.as_str(),
                                other,
                                mapping,
                                handles,
                                doc,
                                unknown_fields,
                            )?;
                        }
                    }
                }
            }
            other => {
                index_serde_leaf(
                    path_buf.as_str(),
                    other,
                    mapping,
                    handles,
                    doc,
                    unknown_fields,
                )?;
            }
        }

        path_buf.truncate(base_len);
    }
    Ok(())
}

fn parse_serde_dense_vector(
    field_name: &str,
    value: &Value,
    spec: VectorFieldSpec,
) -> EngineResult<Vec<f32>> {
    let arr = value.as_array().ok_or_else(|| {
        EngineError::MapperParsing(format!(
            "dense_vector field [{field_name}] must be a JSON array of numbers"
        ))
    })?;
    if arr.len() != spec.dims {
        return Err(EngineError::MapperParsing(format!(
            "dense_vector field [{field_name}] dimension mismatch: expected [{}], got [{}]",
            spec.dims,
            arr.len()
        )));
    }
    let mut out = Vec::with_capacity(spec.dims);
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            EngineError::MapperParsing(format!(
                "dense_vector field [{field_name}] elements must be numbers"
            ))
        })? as f32;
        if !f.is_finite() {
            return Err(EngineError::MapperParsing(format!(
                "dense_vector field [{field_name}] elements must be finite"
            )));
        }
        out.push(f);
    }
    Ok(out)
}

#[inline]
fn index_serde_leaf(
    path: &str,
    value: &Value,
    mapping: &IndexMapping,
    handles: &SchemaFields,
    doc: &mut TantivyDocument,
    unknown_fields: &mut Vec<String>,
) -> EngineResult<()> {
    doc.add_text(handles.field_names_field, path);
    if let Some(primary) = mapping.primary_fields.get(path) {
        let handle = handles.fields[&primary.name];
        add_value_to_doc(doc, handle, &primary.name, primary.field_type, value)?;
        for (sub_name, sub_type) in &primary.sub_fields {
            doc.add_text(handles.field_names_field, sub_name);
            let sub_handle = handles.fields[sub_name];
            add_value_to_doc(doc, sub_handle, sub_name, *sub_type, value)?;
        }
    } else if mapping.is_under_flexible_prefix(path) {
        unknown_fields.push(path.to_string());
    } else {
        match mapping.dynamic {
            DynamicMode::Strict => {
                return Err(EngineError::StrictDynamicMapping(format!(
                    "mapping set to strict, dynamic introduction of [{path}] is not allowed"
                )));
            }
            DynamicMode::StoreOnly => {
                unknown_fields.push(path.to_string());
            }
        }
    }
    Ok(())
}

/// Zero-copy fast path for `_bulk` ingestion: parses raw NDJSON line bytes via
/// `simd_json::to_borrowed_value` (borrowing string keys/values directly from the buffer) and
/// builds a `TantivyDocument` + extracted `dense_vector` payloads without `serde_json::Value`.
pub fn raw_json_bytes_to_tantivy_doc(
    id: &str,
    raw_line: &[u8],
    mapping: &IndexMapping,
    handles: &SchemaFields,
) -> EngineResult<(TantivyDocument, Vec<(String, Vec<f32>)>)> {
    let raw_str = std::str::from_utf8(raw_line)
        .map_err(|e| EngineError::QueryParsing(format!("invalid UTF-8 in document JSON: {e}")))?;

    let mut scratch = raw_line.to_vec();
    let borrowed = simd_json::to_borrowed_value(&mut scratch)
        .map_err(|e| EngineError::QueryParsing(format!("failed to parse document JSON: {e}")))?;

    let BorrowedValue::Object(obj) = &borrowed else {
        return Err(EngineError::MapperParsing(
            "document body must be a JSON object".to_string(),
        ));
    };

    let mut doc = TantivyDocument::new();
    doc.add_text(handles.id_field, id);
    if let Some(ihf) = handles.id_hash_field {
        doc.add_u64(ihf, fxhash::hash64(id.as_bytes()));
    }
    if let Some(sf) = handles.source_field {
        doc.add_text(sf, raw_str);
    }

    let mut path_buf = String::with_capacity(64);
    let mut vectors: Vec<(String, Vec<f32>)> = Vec::new();
    visit_borrowed_object(
        obj.as_ref(),
        &mut path_buf,
        mapping,
        handles,
        &mut doc,
        &mut vectors,
    )?;
    Ok((doc, vectors))
}

fn parse_borrowed_dense_vector(
    field_name: &str,
    value: &BorrowedValue<'_>,
    spec: VectorFieldSpec,
) -> EngineResult<Vec<f32>> {
    let BorrowedValue::Array(items) = value else {
        return Err(EngineError::MapperParsing(format!(
            "dense_vector field [{field_name}] must be a JSON array of numbers"
        )));
    };
    if items.len() != spec.dims {
        return Err(EngineError::MapperParsing(format!(
            "dense_vector field [{field_name}] dimension mismatch: expected [{}], got [{}]",
            spec.dims,
            items.len()
        )));
    }
    let mut out = Vec::with_capacity(spec.dims);
    for item in items.iter() {
        let f = item
            .as_f64()
            .or_else(|| item.as_i64().map(|i| i as f64))
            .or_else(|| item.as_u64().map(|u| u as f64))
            .ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "dense_vector field [{field_name}] elements must be numbers"
                ))
            })? as f32;
        if !f.is_finite() {
            return Err(EngineError::MapperParsing(format!(
                "dense_vector field [{field_name}] elements must be finite"
            )));
        }
        out.push(f);
    }
    Ok(out)
}

fn visit_borrowed_object(
    obj: &simd_json::borrowed::Object<'_>,
    path_buf: &mut String,
    mapping: &IndexMapping,
    handles: &SchemaFields,
    doc: &mut TantivyDocument,
    vectors: &mut Vec<(String, Vec<f32>)>,
) -> EngineResult<()> {
    let base_len = path_buf.len();
    let has_vectors = !mapping.vector_fields.is_empty();
    let has_disabled = !mapping.disabled_prefixes.is_empty();
    for (k, v) in obj.iter() {
        let key_str: &str = k.as_ref();
        if base_len == 0 {
            if has_disabled && mapping.is_under_disabled_prefix(key_str) {
                continue;
            }
            if has_vectors {
                if let Some(&vspec) = mapping.vector_fields.get(key_str) {
                    if !matches!(v, BorrowedValue::Static(simd_json::StaticNode::Null)) {
                        let vec_data = parse_borrowed_dense_vector(key_str, v, vspec)?;
                        doc.add_text(handles.field_names_field, key_str);
                        vectors.push((key_str.to_string(), vec_data));
                    }
                    continue;
                }
            }
            // Fast path: top-level field needs zero copy into `path_buf` for leaf values!
            match v {
                BorrowedValue::Static(simd_json::StaticNode::Null) => {}
                BorrowedValue::Object(nested) => {
                    if !nested.is_empty() {
                        doc.add_text(handles.field_names_field, key_str);
                        path_buf.push_str(key_str);
                        visit_borrowed_object(
                            nested.as_ref(),
                            path_buf,
                            mapping,
                            handles,
                            doc,
                            vectors,
                        )?;
                        path_buf.truncate(0);
                    }
                }
                BorrowedValue::Array(items) => {
                    for item in items.iter() {
                        match item {
                            BorrowedValue::Static(simd_json::StaticNode::Null) => {}
                            BorrowedValue::Object(nested) => {
                                if !nested.is_empty() {
                                    doc.add_text(handles.field_names_field, key_str);
                                    path_buf.push_str(key_str);
                                    visit_borrowed_object(
                                        nested.as_ref(),
                                        path_buf,
                                        mapping,
                                        handles,
                                        doc,
                                        vectors,
                                    )?;
                                    path_buf.truncate(0);
                                }
                            }
                            other => {
                                index_borrowed_leaf(key_str, other, mapping, handles, doc)?;
                            }
                        }
                    }
                }
                other => {
                    index_borrowed_leaf(key_str, other, mapping, handles, doc)?;
                }
            }
            continue;
        }

        path_buf.push('.');
        path_buf.push_str(key_str);
        if has_disabled && mapping.is_under_disabled_prefix(path_buf.as_str()) {
            path_buf.truncate(base_len);
            continue;
        }
        if has_vectors {
            if let Some(&vspec) = mapping.vector_fields.get(path_buf.as_str()) {
                if !matches!(v, BorrowedValue::Static(simd_json::StaticNode::Null)) {
                    let vec_data = parse_borrowed_dense_vector(path_buf.as_str(), v, vspec)?;
                    doc.add_text(handles.field_names_field, path_buf.as_str());
                    vectors.push((path_buf.clone(), vec_data));
                }
                path_buf.truncate(base_len);
                continue;
            }
        }
        match v {
            BorrowedValue::Static(simd_json::StaticNode::Null) => {}
            BorrowedValue::Object(nested) => {
                if !nested.is_empty() {
                    doc.add_text(handles.field_names_field, path_buf.as_str());
                    visit_borrowed_object(
                        nested.as_ref(),
                        path_buf,
                        mapping,
                        handles,
                        doc,
                        vectors,
                    )?;
                }
            }
            BorrowedValue::Array(items) => {
                for item in items.iter() {
                    match item {
                        BorrowedValue::Static(simd_json::StaticNode::Null) => {}
                        BorrowedValue::Object(nested) => {
                            if !nested.is_empty() {
                                doc.add_text(handles.field_names_field, path_buf.as_str());
                                visit_borrowed_object(
                                    nested.as_ref(),
                                    path_buf,
                                    mapping,
                                    handles,
                                    doc,
                                    vectors,
                                )?;
                            }
                        }
                        other => {
                            index_borrowed_leaf(path_buf.as_str(), other, mapping, handles, doc)?;
                        }
                    }
                }
            }
            other => {
                index_borrowed_leaf(path_buf.as_str(), other, mapping, handles, doc)?;
            }
        }
        path_buf.truncate(base_len);
    }
    Ok(())
}

#[inline]
fn index_borrowed_leaf(
    path: &str,
    value: &BorrowedValue<'_>,
    mapping: &IndexMapping,
    handles: &SchemaFields,
    doc: &mut TantivyDocument,
) -> EngineResult<()> {
    doc.add_text(handles.field_names_field, path);
    if let Some(primary) = mapping.primary_fields.get(path) {
        let handle = handles.fields[&primary.name];
        add_borrowed_value_to_doc(doc, handle, &primary.name, primary.field_type, value)?;
        for (sub_name, sub_type) in &primary.sub_fields {
            doc.add_text(handles.field_names_field, sub_name);
            let sub_handle = handles.fields[sub_name];
            add_borrowed_value_to_doc(doc, sub_handle, sub_name, *sub_type, value)?;
        }
    } else if !mapping.is_under_flexible_prefix(path) && mapping.dynamic == DynamicMode::Strict {
        return Err(EngineError::StrictDynamicMapping(format!(
            "mapping set to strict, dynamic introduction of [{path}] is not allowed"
        )));
    }
    Ok(())
}

#[inline]
fn add_borrowed_value_to_doc(
    doc: &mut TantivyDocument,
    field: Field,
    field_name: &str,
    field_type: FieldType,
    value: &BorrowedValue<'_>,
) -> EngineResult<()> {
    match field_type {
        FieldType::Text | FieldType::Keyword => {
            if let Some(s) = value.as_str() {
                doc.add_text(field, s);
            } else if let Some(b) = value.as_bool() {
                doc.add_text(field, if b { "true" } else { "false" });
            } else if let Some(n) = value.as_i64() {
                doc.add_text(field, &n.to_string());
            } else if let Some(n) = value.as_u64() {
                doc.add_text(field, &n.to_string());
            } else if let Some(f) = value.as_f64() {
                doc.add_text(field, &f.to_string());
            } else {
                return Err(EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [{}]: expected string value",
                    field_type.as_str()
                )));
            }
        }
        FieldType::Long | FieldType::Integer => {
            let n = value
                .as_i64()
                .or_else(|| value.as_u64().and_then(|u| i64::try_from(u).ok()))
                .or_else(|| value.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
                .ok_or_else(|| {
                    EngineError::MapperParsing(format!(
                        "failed to parse field [{field_name}] of type [{}]: invalid integer",
                        field_type.as_str()
                    ))
                })?;
            doc.add_i64(field, n);
        }
        FieldType::Float | FieldType::Double => {
            let n = value
                .as_f64()
                .or_else(|| value.as_i64().map(|i| i as f64))
                .or_else(|| value.as_u64().map(|u| u as f64))
                .or_else(|| value.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                .filter(|f| f.is_finite())
                .ok_or_else(|| {
                    EngineError::MapperParsing(format!(
                        "failed to parse field [{field_name}] of type [{}]: invalid float",
                        field_type.as_str()
                    ))
                })?;
            doc.add_f64(field, n);
        }
        FieldType::Boolean => {
            let b = value
                .as_bool()
                .or_else(|| {
                    value.as_str().and_then(|s| match s {
                        "true" | "TRUE" => Some(true),
                        "false" | "FALSE" => Some(false),
                        _ => None,
                    })
                })
                .ok_or_else(|| {
                    EngineError::MapperParsing(format!(
                        "failed to parse field [{field_name}] of type [boolean]: invalid value"
                    ))
                })?;
            doc.add_bool(field, b);
        }
        FieldType::Date => {
            let dt = if let Some(s) = value.as_str() {
                parse_date_str(s)
            } else if let Some(ms) = value.as_i64() {
                Some(TantivyDateTime::from_timestamp_millis(ms))
            } else {
                None
            }
            .ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [date]: invalid date"
                ))
            })?;
            doc.add_date(field, dt);
        }
    }
    Ok(())
}

fn add_value_to_doc(
    doc: &mut TantivyDocument,
    field: Field,
    field_name: &str,
    field_type: FieldType,
    value: &Value,
) -> EngineResult<()> {
    match field_type {
        FieldType::Text | FieldType::Keyword => match value {
            Value::String(s) => doc.add_text(field, s),
            Value::Number(n) => doc.add_text(field, &n.to_string()),
            Value::Bool(b) => doc.add_text(field, if *b { "true" } else { "false" }),
            _ => {
                return Err(EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [{}]: expected string value",
                    field_type.as_str()
                )));
            }
        },
        FieldType::Long | FieldType::Integer => {
            let n = parse_i64_value(value).ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [{}]: invalid integer [{value}]",
                    field_type.as_str()
                ))
            })?;
            doc.add_i64(field, n);
        }
        FieldType::Float | FieldType::Double => {
            let n = parse_f64_value(value).ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [{}]: invalid float [{value}]",
                    field_type.as_str()
                ))
            })?;
            doc.add_f64(field, n);
        }
        FieldType::Boolean => {
            let b = parse_bool_value(value).ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [boolean]: invalid value [{value}]"
                ))
            })?;
            doc.add_bool(field, b);
        }
        FieldType::Date => {
            let dt = parse_date_value(value).ok_or_else(|| {
                EngineError::MapperParsing(format!(
                    "failed to parse field [{field_name}] of type [date]: invalid date [{value}]"
                ))
            })?;
            doc.add_date(field, dt);
        }
    }
    Ok(())
}

pub fn parse_i64_value(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok())),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

pub fn parse_f64_value(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|f| f.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

pub fn parse_bool_value(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.as_str() {
            "true" | "TRUE" => Some(true),
            "false" | "FALSE" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Strictly checks ISO-8601 date strings (used during schema inference so plain numbers/strings
/// aren't accidentally misclassified as dates).
pub fn parse_iso_date_strict(s: &str) -> Option<TantivyDateTime> {
    if let Ok(dt) = ChronoDateTime::parse_from_rfc3339(s) {
        return Some(TantivyDateTime::from_timestamp_millis(
            dt.with_timezone(&Utc).timestamp_millis(),
        ));
    }
    if s.len() == 10 {
        if let Ok(d) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
            let dt = d.and_hms_opt(0, 0, 0)?.and_utc();
            return Some(TantivyDateTime::from_timestamp_millis(dt.timestamp_millis()));
        }
    }
    if let Ok(ndt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S") {
        let dt = ndt.and_utc();
        return Some(TantivyDateTime::from_timestamp_millis(dt.timestamp_millis()));
    }
    if let Ok(ndt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f") {
        let dt = ndt.and_utc();
        return Some(TantivyDateTime::from_timestamp_millis(dt.timestamp_millis()));
    }
    None
}

#[inline]
pub fn parse_date_str(s: &str) -> Option<TantivyDateTime> {
    let trimmed = s.trim();
    if trimmed == "now" {
        return Some(TantivyDateTime::from_timestamp_millis(
            Utc::now().timestamp_millis(),
        ));
    }
    if let Some(dt) = parse_date_math(trimmed) {
        return Some(dt);
    }
    if let Some(dt) = parse_iso_date_strict(trimmed) {
        return Some(dt);
    }
    if let Ok(ms) = trimmed.parse::<i64>() {
        return Some(TantivyDateTime::from_timestamp_millis(ms));
    }
    None
}

/// Parses a JSON value into a Tantivy `DateTime` (supports RFC3339, `YYYY-MM-DD`, `YYYY-MM-DD HH:MM:SS`,
/// `now` expressions, and Unix epoch milliseconds).
pub fn parse_date_value(v: &Value) -> Option<TantivyDateTime> {
    match v {
        Value::String(s) => parse_date_str(s),
        Value::Number(n) => n.as_i64().map(TantivyDateTime::from_timestamp_millis),
        _ => None,
    }
}

/// Elasticsearch date math support (`now-15m`, `now-1h+30m`, `now/d`, `now/d-1d`, `now-7d/d+2h`)
/// evaluated strictly left-to-right with checked arithmetic and UTC calendar rounding.
fn parse_date_math(expr: &str) -> Option<TantivyDateTime> {
    let rest = expr.strip_prefix("now")?;
    let mut ms = Utc::now().timestamp_millis();
    if rest.is_empty() {
        return Some(TantivyDateTime::from_timestamp_millis(ms));
    }

    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' | b'-' => {
                let sign: i64 = if bytes[i] == b'-' { -1 } else { 1 };
                i += 1;
                let num_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == num_start {
                    return None;
                }
                let amount: i64 = rest[num_start..i].parse().ok()?;
                let unit_start = i;
                while i < bytes.len() && !matches!(bytes[i], b'+' | b'-' | b'/') {
                    i += 1;
                }
                let unit = &rest[unit_start..i];
                let unit_ms: i64 = match unit {
                    "ms" => 1,
                    "s" => 1_000,
                    "m" => 60_000,
                    "h" => 3_600_000,
                    "d" => 86_400_000,
                    "w" => 7 * 86_400_000,
                    "M" => 30 * 86_400_000,
                    "y" => 365 * 86_400_000,
                    _ => return None,
                };
                let delta = amount.checked_mul(unit_ms)?.checked_mul(sign)?;
                ms = ms.checked_add(delta)?;
            }
            b'/' => {
                i += 1;
                let unit_start = i;
                while i < bytes.len() && !matches!(bytes[i], b'+' | b'-' | b'/') {
                    i += 1;
                }
                let unit = &rest[unit_start..i];
                let dt = ChronoDateTime::<Utc>::from_timestamp_millis(ms)?;
                let rounded = match unit {
                    "s" => dt.with_nanosecond(0)?,
                    "m" => dt.with_second(0)?.with_nanosecond(0)?,
                    "h" => dt.with_minute(0)?.with_second(0)?.with_nanosecond(0)?,
                    "d" => dt.date_naive().and_hms_opt(0, 0, 0)?.and_utc(),
                    "w" => {
                        let days_from_mon = dt.weekday().num_days_from_monday() as i64;
                        let monday = dt.date_naive() - chrono::Duration::days(days_from_mon);
                        monday.and_hms_opt(0, 0, 0)?.and_utc()
                    }
                    "M" => NaiveDate::from_ymd_opt(dt.year(), dt.month(), 1)?
                        .and_hms_opt(0, 0, 0)?
                        .and_utc(),
                    "y" => NaiveDate::from_ymd_opt(dt.year(), 1, 1)?
                        .and_hms_opt(0, 0, 0)?
                        .and_utc(),
                    _ => return None,
                };
                ms = rounded.timestamp_millis();
            }
            _ => return None,
        }
    }

    Some(TantivyDateTime::from_timestamp_millis(ms))
}
