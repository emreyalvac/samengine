use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Serialize)]
pub struct NodeInfoResponse {
    pub name: String,
    pub cluster_name: String,
    pub cluster_uuid: String,
    pub version: VersionInfo,
    pub tagline: String,
}

#[derive(Debug, Serialize)]
pub struct VersionInfo {
    pub number: String,
    pub build_flavor: String,
    pub build_type: String,
    pub build_hash: String,
    pub build_date: String,
    pub build_snapshot: bool,
    pub lucene_version: String,
    pub minimum_wire_compatibility_version: String,
    pub minimum_index_compatibility_version: String,
    pub storage_mode: String,
    pub engine: String,
}

#[derive(Debug, Serialize, Deserialize, Default, Clone)]
pub struct CreateIndexRequest {
    #[serde(default)]
    pub settings: Option<Value>,
    #[serde(default)]
    pub mappings: Option<MappingsSpec>,
    #[serde(default)]
    pub aliases: Option<serde_json::Map<String, Value>>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct SourceMappingSpec {
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for SourceMappingSpec {
    fn default() -> Self {
        Self { enabled: true }
    }
}

#[derive(Debug, Serialize, Deserialize, Default, Clone)]
pub struct MappingsSpec {
    #[serde(default)]
    pub dynamic: Option<Value>,
    #[serde(default)]
    pub _source: Option<SourceMappingSpec>,
    #[serde(default)]
    pub properties: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    pub _meta: Option<Value>,
    #[serde(default)]
    pub dynamic_templates: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct CreateIndexResponse {
    pub acknowledged: bool,
    pub shards_acknowledged: bool,
    pub index: String,
}

#[derive(Debug, Serialize)]
pub struct AcknowledgedResponse {
    pub acknowledged: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IndexDocResponse {
    pub _index: String,
    pub _type: String,
    pub _id: String,
    pub _version: u64,
    pub result: String,
    pub _shards: ShardsInfo,
    pub _seq_no: u64,
    pub _primary_term: u64,
}

#[derive(Debug, Serialize)]
pub struct GetDocResponse {
    pub _index: String,
    pub _type: String,
    pub _id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _version: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _seq_no: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _primary_term: Option<u64>,
    pub found: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _source: Option<Value>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DeleteDocResponse {
    pub _index: String,
    pub _type: String,
    pub _id: String,
    pub _version: u64,
    pub result: String,
    pub _shards: ShardsInfo,
    pub _seq_no: u64,
    pub _primary_term: u64,
}

#[derive(Debug, Serialize)]
pub struct RefreshResponse {
    pub _shards: ShardsInfo,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ShardsInfo {
    pub total: u32,
    pub successful: u32,
    pub skipped: u32,
    pub failed: u32,
}

impl ShardsInfo {
    pub fn single_ok() -> Self {
        Self {
            total: 1,
            successful: 1,
            skipped: 0,
            failed: 0,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchResponse {
    pub took: u64,
    pub timed_out: bool,
    pub _shards: ShardsInfo,
    pub hits: HitsEnvelope,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aggregations: Option<Value>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HitsEnvelope {
    pub total: TotalHits,
    pub max_score: Option<f32>,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TotalHits {
    pub value: u64,
    pub relation: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub _index: String,
    pub _type: String,
    pub _id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _version: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _seq_no: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _primary_term: Option<u64>,
    pub _score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _source: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fields: Option<serde_json::Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<Vec<Value>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BulkResponse {
    pub took: u64,
    pub errors: bool,
    pub items: Vec<serde_json::Map<String, Value>>,
}

#[derive(Debug, Serialize)]
pub struct BulkItemResult {
    pub _index: String,
    pub _type: String,
    pub _id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _version: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _seq_no: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _primary_term: Option<u64>,
    pub status: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<crate::error::ErrorBody>,
}
