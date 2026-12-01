//! Optional AI-driven context scoring backend (OpenAI / Ollama-compatible HTTP/1.1)
//! with strict timeout, latency budget enforcement, and zero external dependencies.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use crate::segment::ContextSegment;

/// How the local AI endpoint produces relevance scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiScoringMode {
    /// OpenAI `/v1/embeddings` or Ollama `/api/embeddings` cosine similarity
    /// between query embedding and each segment embedding.
    EmbeddingCosine,
    /// OpenAI-compatible `/v1/chat/completions` JSON score array response.
    ChatScore,
}

/// Configuration for connecting to a local OpenAI/Ollama-compatible scoring endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiEndpointConfig {
    /// Full HTTP URL, e.g. `"http://127.0.0.1:11434/v1/embeddings"`.
    pub endpoint_url: String,
    /// Model identifier, e.g. `"nomic-embed-text"` or `"qwen2.5:3b"`.
    pub model: String,
    /// Optional Bearer API key.
    pub api_key: Option<String>,
    /// Scoring mode (embeddings cosine or chat score).
    pub mode: AiScoringMode,
    /// Per-request socket connect/read/write timeout in milliseconds.
    pub timeout_ms: u64,
    /// Total wall-clock latency budget across all calls in a single `prioritize()` invocation.
    pub latency_budget_ms: u64,
}

impl Default for AiEndpointConfig {
    fn default() -> Self {
        Self {
            endpoint_url: "http://127.0.0.1:11434/v1/embeddings".to_string(),
            model: "nomic-embed-text".to_string(),
            api_key: None,
            mode: AiScoringMode::EmbeddingCosine,
            timeout_ms: 250,
            latency_budget_ms: 500,
        }
    }
}

/// Errors returned by an AI scoring backend (always handled via deterministic fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiError {
    InvalidUrl(String),
    ConnectionFailed(String),
    Timeout,
    LatencyBudgetExceeded,
    HttpStatus(u16),
    ParseError(String),
}

/// Pluggable backend trait for AI relevance scoring.
///
/// Implementations return one score in `[0.0, 1.0]` per segment in `segments`.
pub trait AiScorerBackend: Send + Sync {
    fn score_segments(
        &self,
        query: &str,
        segments: &[ContextSegment],
    ) -> Result<Vec<f64>, AiError>;
}

/// Pure-`std` HTTP/1.1 client for local OpenAI/Ollama-compatible scoring endpoints.
#[derive(Debug, Clone)]
pub struct HttpAiBackend {
    pub config: AiEndpointConfig,
}

impl HttpAiBackend {
    pub fn new(config: AiEndpointConfig) -> Self {
        Self { config }
    }

    fn parse_http_url(url: &str) -> Result<(&str, u16, &str), AiError> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| AiError::InvalidUrl(format!("only http:// supported, got: {url}")))?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let (host, port) = match host_port.rfind(':') {
            Some(idx) => {
                let p = host_port[idx + 1..]
                    .parse::<u16>()
                    .map_err(|_| AiError::InvalidUrl(format!("invalid port in {url}")))?;
                (&host_port[..idx], p)
            }
            None => (host_port, 80),
        };
        if host.is_empty() {
            return Err(AiError::InvalidUrl(format!("empty host in {url}")));
        }
        Ok((host, port, path))
    }

    fn post_json(&self, body: &str, deadline: Instant) -> Result<String, AiError> {
        let now = Instant::now();
        if now >= deadline {
            return Err(AiError::LatencyBudgetExceeded);
        }
        let remaining = deadline.saturating_duration_since(now);
        let timeout = Duration::from_millis(self.config.timeout_ms).min(remaining);

        let (host, port, path) = Self::parse_http_url(&self.config.endpoint_url)?;
        let addr = (host, port)
            .to_socket_addrs()
            .map_err(|e| AiError::ConnectionFailed(e.to_string()))?
            .next()
            .ok_or_else(|| AiError::ConnectionFailed("no resolved socket address".to_string()))?;

        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::TimedOut {
                    AiError::Timeout
                } else {
                    AiError::ConnectionFailed(e.to_string())
                }
            })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(ref key) = self.config.api_key {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req.push_str("\r\n");
        req.push_str(body);

        stream
            .write_all(req.as_bytes())
            .map_err(|e| AiError::ConnectionFailed(e.to_string()))?;

        let mut resp = String::new();
        stream.read_to_string(&mut resp).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut || e.kind() == std::io::ErrorKind::WouldBlock
            {
                AiError::Timeout
            } else {
                AiError::ConnectionFailed(e.to_string())
            }
        })?;

        let (head, resp_body) = resp
            .split_once("\r\n\r\n")
            .ok_or_else(|| AiError::ParseError("malformed HTTP response".to_string()))?;

        let status_code = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .ok_or_else(|| AiError::ParseError("missing HTTP status".to_string()))?;

        if !(200..300).contains(&status_code) {
            return Err(AiError::HttpStatus(status_code));
        }

        Ok(resp_body.to_string())
    }
}

impl AiScorerBackend for HttpAiBackend {
    fn score_segments(
        &self,
        query: &str,
        segments: &[ContextSegment],
    ) -> Result<Vec<f64>, AiError> {
        if segments.is_empty() {
            return Ok(Vec::new());
        }
        let deadline = Instant::now() + Duration::from_millis(self.config.latency_budget_ms);

        match self.config.mode {
            AiScoringMode::EmbeddingCosine => {
                // Batch query + all segment texts into a single OpenAI-compatible embeddings request.
                let mut inputs = Vec::with_capacity(segments.len() + 1);
                inputs.push(json_escape(query));
                for seg in segments {
                    inputs.push(json_escape(&seg.content));
                }
                let body = format!(
                    "{{\"model\":{},\"input\":[{}]}}",
                    json_escape(&self.config.model),
                    inputs.join(",")
                );
                let resp = self.post_json(&body, deadline)?;
                let vectors = parse_embedding_arrays(&resp)?;
                if vectors.len() != segments.len() + 1 {
                    return Err(AiError::ParseError(format!(
                        "expected {} embeddings, got {}",
                        segments.len() + 1,
                        vectors.len()
                    )));
                }
                let q_vec = &vectors[0];
                let scores = vectors[1..]
                    .iter()
                    .map(|v| ((cosine_similarity(q_vec, v) + 1.0) * 0.5).clamp(0.0, 1.0))
                    .collect();
                Ok(scores)
            }
            AiScoringMode::ChatScore => {
                let mut prompt = format!(
                    "Rate relevance of each segment to the query on [0.0, 1.0]. Return ONLY a JSON array of {} floats.\nQuery: {}\n",
                    segments.len(),
                    query
                );
                for (i, seg) in segments.iter().enumerate() {
                    let snippet: String = seg.content.chars().take(256).collect();
                    prompt.push_str(&format!("[{i}] {snippet}\n"));
                }
                let body = format!(
                    "{{\"model\":{},\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}",
                    json_escape(&self.config.model),
                    json_escape(&prompt)
                );
                let resp = self.post_json(&body, deadline)?;
                let floats = parse_first_float_array(&resp)?;
                if floats.len() != segments.len() {
                    return Err(AiError::ParseError(format!(
                        "expected {} scores, got {}",
                        segments.len(),
                        floats.len()
                    )));
                }
                Ok(floats.into_iter().map(|v| v.clamp(0.0, 1.0)).collect())
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Extracts all `"embedding":[f1,f2,...]` arrays from an OpenAI/Ollama JSON response.
pub(crate) fn parse_embedding_arrays(json: &str) -> Result<Vec<Vec<f64>>, AiError> {
    let mut results = Vec::new();
    let needle = "\"embedding\"";
    let mut cursor = 0usize;
    while let Some(pos) = json[cursor..].find(needle) {
        let after = cursor + pos + needle.len();
        let rest = &json[after..];
        let open = rest
            .find('[')
            .ok_or_else(|| AiError::ParseError("missing '[' after embedding".to_string()))?;
        let close = rest[open + 1..]
            .find(']')
            .ok_or_else(|| AiError::ParseError("missing ']' for embedding".to_string()))?;
        let slice = &rest[open + 1..open + 1 + close];
        let mut vec = Vec::new();
        for tok in slice.split(',') {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val = trimmed
                .parse::<f64>()
                .map_err(|_| AiError::ParseError(format!("invalid float: {trimmed}")))?;
            vec.push(val);
        }
        results.push(vec);
        cursor = after + open + 1 + close + 1;
    }
    if results.is_empty() {
        return Err(AiError::ParseError("no embedding arrays found".to_string()));
    }
    Ok(results)
}

fn parse_first_float_array(text: &str) -> Result<Vec<f64>, AiError> {
    let open = text
        .find('[')
        .ok_or_else(|| AiError::ParseError("no '[' in score response".to_string()))?;
    let close = text[open + 1..]
        .find(']')
        .ok_or_else(|| AiError::ParseError("no ']' in score response".to_string()))?;
    let slice = &text[open + 1..open + 1 + close];
    let mut out = Vec::new();
    for tok in slice.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed
            .parse::<f64>()
            .map_err(|_| AiError::ParseError(format!("invalid float: {trimmed}")))?;
        out.push(val);
    }
    Ok(out)
}

pub(crate) fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..len {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}
