use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use thiserror::Error;

pub type EngineResult<T> = Result<T, EngineError>;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no such index [{0}]")]
    IndexNotFound(String),

    #[error("index [{0}] already exists")]
    IndexAlreadyExists(String),

    #[error("Invalid index name [{0}]: {1}")]
    InvalidIndexName(String, String),

    #[error("{0}")]
    MapperParsing(String),

    #[error("{0}")]
    StrictDynamicMapping(String),

    #[error("{0}")]
    QueryParsing(String),

    #[error("{0}")]
    IllegalArgument(String),

    #[error("{0}")]
    VersionConflict(String),

    #[error("{0}")]
    DocumentMissing(String),

    #[error("internal engine error: {0}")]
    Internal(String),
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
    pub status: u16,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    #[serde(rename = "type")]
    pub error_type: String,
    pub reason: String,
}

impl EngineError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            EngineError::IndexNotFound(_) | EngineError::DocumentMissing(_) => StatusCode::NOT_FOUND,
            EngineError::IndexAlreadyExists(_)
            | EngineError::InvalidIndexName(_, _)
            | EngineError::MapperParsing(_)
            | EngineError::StrictDynamicMapping(_)
            | EngineError::QueryParsing(_)
            | EngineError::IllegalArgument(_) => StatusCode::BAD_REQUEST,
            EngineError::VersionConflict(_) => StatusCode::CONFLICT,
            EngineError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn error_type(&self) -> &'static str {
        match self {
            EngineError::IndexNotFound(_) => "index_not_found_exception",
            EngineError::DocumentMissing(_) => "document_missing_exception",
            EngineError::IndexAlreadyExists(_) => "resource_already_exists_exception",
            EngineError::InvalidIndexName(_, _) => "invalid_index_name_exception",
            EngineError::MapperParsing(_) => "mapper_parsing_exception",
            EngineError::StrictDynamicMapping(_) => "strict_dynamic_mapping_exception",
            EngineError::QueryParsing(_) => "parsing_exception",
            EngineError::IllegalArgument(_) => "illegal_argument_exception",
            EngineError::VersionConflict(_) => "version_conflict_engine_exception",
            EngineError::Internal(_) => "internal_server_error",
        }
    }

    pub fn to_error_response(&self) -> ErrorResponse {
        let status = self.status_code();
        ErrorResponse {
            error: ErrorBody {
                error_type: self.error_type().to_string(),
                reason: self.to_string(),
            },
            status: status.as_u16(),
        }
    }
}

impl IntoResponse for EngineError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = self.to_error_response();
        (status, Json(body)).into_response()
    }
}

impl From<tantivy::TantivyError> for EngineError {
    fn from(err: tantivy::TantivyError) -> Self {
        EngineError::Internal(err.to_string())
    }
}
