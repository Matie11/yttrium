//! Dual OpenAI (`:8787`) and Anthropic (`:8788`) loopback API gateway plus
//! headless Control & Telemetry API (`:7860`) with Windows DPAPI key storage.

use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, options, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use subtle::ConstantTimeEq;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::BroadcastStream;
use yttrium_hw::HardwareProfile;
use yttrium_telemetry::{GatewayCounters, TelemetryHub};

/// Errors emitted by the API gateway or DPAPI keystore.
#[derive(Debug, Error)]
pub enum GatewayError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("DPAPI/crypto error: {0}")]
    Crypto(String),
    #[error("bind failed on {addr}: {source}")]
    Bind {
        addr: String,
        source: std::io::Error,
    },
}

/// Supported client API protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointProtocol {
    OpenAi,
    Anthropic,
}

/// Normalizes a user-provided custom model ID override.
/// Trims surrounding whitespace and treats empty strings as `None` (no override).
pub fn normalize_model_override(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn resolve_effective_model(
    override_lock: &RwLock<Option<String>>,
    worker_model_alias: &str,
) -> String {
    override_lock
        .read()
        .ok()
        .and_then(|g| normalize_model_override(g.as_deref()))
        .unwrap_or_else(|| worker_model_alias.to_string())
}

fn set_model_if_different(obj: &mut serde_json::Map<String, Value>, public_model: &str) -> bool {
    if let Some(existing) = obj.get("model").and_then(Value::as_str)
        && existing != public_model
    {
        obj.insert("model".to_string(), Value::String(public_model.to_string()));
        return true;
    }
    false
}

/// Rewrites `model` fields inside OpenAI/Anthropic JSON payloads:
/// - top-level `"model"` (chat completions, completions, responses, messages, OpenAI SSE chunks)
/// - `"message"."model"` (Anthropic SSE `message_start`)
/// - `"response"."model"` (OpenAI Responses API SSE lifecycle events)
fn rewrite_json_model_field(val: &mut Value, public_model: &str) -> bool {
    let Some(obj) = val.as_object_mut() else {
        return false;
    };
    let mut changed = set_model_if_different(obj, public_model);
    if let Some(msg) = obj.get_mut("message").and_then(Value::as_object_mut) {
        changed |= set_model_if_different(msg, public_model);
    }
    if let Some(resp) = obj.get_mut("response").and_then(Value::as_object_mut) {
        changed |= set_model_if_different(resp, public_model);
    }
    changed
}

fn transform_sse_line(line: &[u8], public_model: &str) -> Vec<u8> {
    let (content, ending): (&[u8], &[u8]) = if let Some(stripped) = line.strip_suffix(b"\r\n") {
        (stripped, b"\r\n".as_slice())
    } else if let Some(stripped) = line.strip_suffix(b"\n") {
        (stripped, b"\n".as_slice())
    } else {
        (line, b"".as_slice())
    };
    let Some(rest) = content.strip_prefix(b"data:") else {
        return line.to_vec();
    };
    let trimmed = rest
        .iter()
        .position(|b| *b != b' ')
        .map_or(&[][..], |idx| &rest[idx..]);
    if trimmed.is_empty()
        || trimmed == b"[DONE]"
        || !trimmed.starts_with(b"{")
        || !trimmed.windows(7).any(|w| w == b"\"model\"")
    {
        return line.to_vec();
    }
    let Ok(mut val) = serde_json::from_slice::<Value>(trimmed) else {
        return line.to_vec();
    };
    if !rewrite_json_model_field(&mut val, public_model) {
        return line.to_vec();
    }
    let Ok(encoded) = serde_json::to_vec(&val) else {
        return line.to_vec();
    };
    let mut out = Vec::with_capacity(6 + encoded.len() + ending.len());
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(&encoded);
    out.extend_from_slice(ending);
    out
}

fn rewrite_sse_stream(
    upstream: reqwest::Response,
    effective_model: String,
) -> impl futures_util::Stream<Item = Result<axum::body::Bytes, std::io::Error>> + Send {
    let inner = Box::pin(upstream.bytes_stream());
    futures_util::stream::unfold(
        (inner, Vec::<u8>::new(), false, effective_model),
        |(mut inner, mut buf, done, model)| async move {
            if done {
                return None;
            }
            loop {
                let mut out = Vec::new();
                while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    out.extend_from_slice(&transform_sse_line(&line, &model));
                }
                if !out.is_empty() {
                    return Some((Ok(axum::body::Bytes::from(out)), (inner, buf, false, model)));
                }
                match inner.next().await {
                    Some(Ok(chunk)) => {
                        buf.extend_from_slice(&chunk);
                    }
                    Some(Err(e)) => {
                        return Some((
                            Err(std::io::Error::other(e.to_string())),
                            (inner, buf, true, model),
                        ));
                    }
                    None => {
                        if buf.is_empty() {
                            return None;
                        }
                        let tail = std::mem::take(&mut buf);
                        let rewritten = transform_sse_line(&tail, &model);
                        return Some((
                            Ok(axum::body::Bytes::from(rewritten)),
                            (inner, buf, true, model),
                        ));
                    }
                }
            }
        },
    )
}

/// Configuration for a single local API listener.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewayConfig {
    pub protocol: EndpointProtocol,
    pub bind_addr: String,
    pub port: u16,
    pub model_alias: String,
    #[serde(default)]
    pub model_id_override: Option<String>,
    pub enabled: bool,
}

impl GatewayConfig {
    /// Default loopback configuration for OpenAI-compatible clients.
    pub fn default_openai(port: u16, model_alias: String) -> Self {
        Self {
            protocol: EndpointProtocol::OpenAi,
            bind_addr: "127.0.0.1".to_string(),
            port,
            model_alias,
            model_id_override: None,
            enabled: true,
        }
    }

    /// Default loopback configuration for Anthropic-compatible clients (e.g. Claude Code).
    pub fn default_anthropic(port: u16, model_alias: String) -> Self {
        Self {
            protocol: EndpointProtocol::Anthropic,
            bind_addr: "127.0.0.1".to_string(),
            port,
            model_alias,
            model_id_override: None,
            enabled: true,
        }
    }

    /// Returns the public model ID advertised to clients, falling back to `model_alias`.
    pub fn effective_model_id(&self) -> &str {
        self.model_id_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.model_alias)
    }
}

/// Encrypts bytes using user-scoped Windows DPAPI (`CryptProtectData`).
#[cfg(windows)]
pub fn protect_bytes(plain: &[u8]) -> Result<Vec<u8>, GatewayError> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData,
    };

    let src = CRYPT_INTEGER_BLOB {
        cbData: plain.len() as u32,
        pbData: plain.as_ptr().cast_mut(),
    };
    let mut dst = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptProtectData(
            &src,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut dst,
        )
    };
    if ok == 0 {
        return Err(GatewayError::Crypto("CryptProtectData failed".to_string()));
    }
    let out = unsafe { std::slice::from_raw_parts(dst.pbData, dst.cbData as usize).to_vec() };
    unsafe { LocalFree(dst.pbData.cast()) };
    Ok(out)
}

/// Decrypts bytes protected by `protect_bytes` (`CryptUnprotectData`).
#[cfg(windows)]
pub fn unprotect_bytes(cipher: &[u8]) -> Result<Vec<u8>, GatewayError> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptUnprotectData,
    };

    let src = CRYPT_INTEGER_BLOB {
        cbData: cipher.len() as u32,
        pbData: cipher.as_ptr().cast_mut(),
    };
    let mut dst = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptUnprotectData(
            &src,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut dst,
        )
    };
    if ok == 0 {
        return Err(GatewayError::Crypto(
            "CryptUnprotectData failed".to_string(),
        ));
    }
    let out = unsafe { std::slice::from_raw_parts(dst.pbData, dst.cbData as usize).to_vec() };
    unsafe { LocalFree(dst.pbData.cast()) };
    Ok(out)
}

#[cfg(not(windows))]
pub fn protect_bytes(plain: &[u8]) -> Result<Vec<u8>, GatewayError> {
    Ok(plain.to_vec())
}

#[cfg(not(windows))]
pub fn unprotect_bytes(cipher: &[u8]) -> Result<Vec<u8>, GatewayError> {
    Ok(cipher.to_vec())
}

/// Generates a cryptographically strong random API key with the given prefix.
pub fn generate_api_key(prefix: &str) -> Result<String, GatewayError> {
    let mut buf = [0u8; 32];
    #[cfg(windows)]
    {
        use windows_sys::Win32::Security::Cryptography::{
            BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
        };
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(GatewayError::Crypto(format!(
                "BCryptGenRandom failed: 0x{status:x}"
            )));
        }
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")?.read_exact(&mut buf)?;
    }
    Ok(format!("{prefix}{}", URL_SAFE_NO_PAD.encode(buf)))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredEndpoint {
    port: u16,
    model_alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id_override: Option<String>,
    enabled: bool,
    credential_dpapi_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredKeyFile {
    openai: StoredEndpoint,
    anthropic: StoredEndpoint,
    #[serde(default)]
    require_api_key: bool,
}

/// Encrypted credential store persisting OpenAI and Anthropic keys via Windows DPAPI.
#[derive(Debug, Clone)]
pub struct KeyStore {
    pub path: PathBuf,
    pub openai_cfg: GatewayConfig,
    pub openai_key: String,
    pub anthropic_cfg: GatewayConfig,
    pub anthropic_key: String,
    pub require_api_key: bool,
}

impl KeyStore {
    /// Loads existing DPAPI-protected keys or creates fresh keys atomically,
    /// updating `model_alias` to the currently loaded worker model alias while
    /// preserving any user-configured `model_id_override` values.
    pub fn load_or_create(
        path: &Path,
        openai_port: u16,
        anthropic_port: u16,
        model_alias: &str,
    ) -> Result<Self, GatewayError> {
        Self::load_or_create_inner(path, openai_port, anthropic_port, model_alias, false)
    }

    /// Like [`KeyStore::load_or_create`], but preserves the stored `model_alias`
    /// values on disk when the keystore file already exists.
    pub fn load_or_create_preserving_alias(
        path: &Path,
        openai_port: u16,
        anthropic_port: u16,
        fallback_alias: &str,
    ) -> Result<Self, GatewayError> {
        Self::load_or_create_inner(path, openai_port, anthropic_port, fallback_alias, true)
    }

    fn load_or_create_inner(
        path: &Path,
        openai_port: u16,
        anthropic_port: u16,
        model_alias: &str,
        preserve_stored_alias: bool,
    ) -> Result<Self, GatewayError> {
        if path.is_file() {
            let raw = std::fs::read_to_string(path)?;
            let stored: StoredKeyFile = serde_json::from_str(&raw)?;
            let oai_bytes = unprotect_bytes(
                &STANDARD
                    .decode(&stored.openai.credential_dpapi_b64)
                    .map_err(|e| GatewayError::Crypto(e.to_string()))?,
            )?;
            let ant_bytes = unprotect_bytes(
                &STANDARD
                    .decode(&stored.anthropic.credential_dpapi_b64)
                    .map_err(|e| GatewayError::Crypto(e.to_string()))?,
            )?;
            let openai_key =
                String::from_utf8(oai_bytes).map_err(|e| GatewayError::Crypto(e.to_string()))?;
            let anthropic_key =
                String::from_utf8(ant_bytes).map_err(|e| GatewayError::Crypto(e.to_string()))?;
            let oai_alias = if preserve_stored_alias && !stored.openai.model_alias.trim().is_empty()
            {
                stored.openai.model_alias
            } else {
                model_alias.to_string()
            };
            let ant_alias =
                if preserve_stored_alias && !stored.anthropic.model_alias.trim().is_empty() {
                    stored.anthropic.model_alias
                } else {
                    model_alias.to_string()
                };
            return Ok(Self {
                path: path.to_path_buf(),
                openai_cfg: GatewayConfig {
                    protocol: EndpointProtocol::OpenAi,
                    bind_addr: "127.0.0.1".to_string(),
                    port: openai_port,
                    model_alias: oai_alias,
                    model_id_override: normalize_model_override(
                        stored.openai.model_id_override.as_deref(),
                    ),
                    enabled: stored.openai.enabled,
                },
                openai_key,
                anthropic_cfg: GatewayConfig {
                    protocol: EndpointProtocol::Anthropic,
                    bind_addr: "127.0.0.1".to_string(),
                    port: anthropic_port,
                    model_alias: ant_alias,
                    model_id_override: normalize_model_override(
                        stored.anthropic.model_id_override.as_deref(),
                    ),
                    enabled: stored.anthropic.enabled,
                },
                anthropic_key,
                require_api_key: stored.require_api_key,
            });
        }

        let ks = Self {
            path: path.to_path_buf(),
            openai_cfg: GatewayConfig::default_openai(openai_port, model_alias.to_string()),
            openai_key: generate_api_key("sk-yt-oai-")?,
            anthropic_cfg: GatewayConfig::default_anthropic(
                anthropic_port,
                model_alias.to_string(),
            ),
            anthropic_key: generate_api_key("sk-yt-ant-")?,
            require_api_key: false,
        };
        ks.save()?;
        Ok(ks)
    }

    /// Saves keys atomically via a sibling `.tmp` file rename. Never writes plaintext.
    pub fn save(&self) -> Result<(), GatewayError> {
        let oai_enc = STANDARD.encode(protect_bytes(self.openai_key.as_bytes())?);
        let ant_enc = STANDARD.encode(protect_bytes(self.anthropic_key.as_bytes())?);
        let stored = StoredKeyFile {
            openai: StoredEndpoint {
                port: self.openai_cfg.port,
                model_alias: self.openai_cfg.model_alias.clone(),
                model_id_override: normalize_model_override(
                    self.openai_cfg.model_id_override.as_deref(),
                ),
                enabled: self.openai_cfg.enabled,
                credential_dpapi_b64: oai_enc,
            },
            anthropic: StoredEndpoint {
                port: self.anthropic_cfg.port,
                model_alias: self.anthropic_cfg.model_alias.clone(),
                model_id_override: normalize_model_override(
                    self.anthropic_cfg.model_id_override.as_deref(),
                ),
                enabled: self.anthropic_cfg.enabled,
                credential_dpapi_b64: ant_enc,
            },
            require_api_key: self.require_api_key,
        };
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&stored)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    /// Returns masked endpoint metadata safe to expose via the control API.
    pub fn public_endpoints(&self) -> Value {
        let suffix = |k: &str| {
            let skip = k.len().saturating_sub(5);
            k[skip..].to_string()
        };
        json!({
            "openai": {
                "base_url": format!("http://127.0.0.1:{}/v1", self.openai_cfg.port),
                "port": self.openai_cfg.port,
                "model": self.openai_cfg.effective_model_id(),
                "loaded_model": self.openai_cfg.model_alias,
                "model_override": self.openai_cfg.model_id_override,
                "enabled": self.openai_cfg.enabled,
                "key_suffix": suffix(&self.openai_key),
            },
            "anthropic": {
                "base_url": format!("http://127.0.0.1:{}", self.anthropic_cfg.port),
                "port": self.anthropic_cfg.port,
                "model": self.anthropic_cfg.effective_model_id(),
                "loaded_model": self.anthropic_cfg.model_alias,
                "model_override": self.anthropic_cfg.model_id_override,
                "enabled": self.anthropic_cfg.enabled,
                "key_suffix": suffix(&self.anthropic_key),
            }
        })
    }
}

#[derive(Clone)]
struct ProxyState {
    protocol: EndpointProtocol,
    worker_model_alias: String,
    model_id_override: Arc<RwLock<Option<String>>>,
    expected_key: String,
    require_api_key: Arc<AtomicBool>,
    worker_base_url: String,
    worker_api_key: String,
    client: reqwest::Client,
    total_requests: Arc<AtomicU64>,
    active_requests: Arc<AtomicU32>,
}

#[derive(Clone)]
struct ControlState {
    hardware: HardwareProfile,
    telemetry: TelemetryHub,
    endpoints_public: Value,
    model_alias: String,
    plan_json: Option<Value>,
    openai_model_override: Option<Arc<RwLock<Option<String>>>>,
    anthropic_model_override: Option<Arc<RwLock<Option<String>>>>,
}

fn apply_gateway_cors(headers: &HeaderMap, resp: &mut Response) {
    let allow_origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .and_then(|o| HeaderValue::from_str(o).ok())
        .unwrap_or_else(|| HeaderValue::from_static("*"));
    resp.headers_mut()
        .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, allow_origin);
    resp.headers_mut()
        .insert(header::VARY, HeaderValue::from_static("Origin"));
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "authorization, content-type, x-api-key, api-key, anthropic-version, anthropic-beta, x-stainless-os, x-stainless-lang, x-stainless-package-version, x-stainless-runtime, x-stainless-runtime-version, x-stainless-arch, accept",
        ),
    );
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("86400"),
    );
}

async fn gateway_preflight(headers: HeaderMap) -> Response {
    let mut resp = StatusCode::NO_CONTENT.into_response();
    apply_gateway_cors(&headers, &mut resp);
    resp
}

async fn handle_gateway_health(headers: HeaderMap) -> Response {
    let mut resp = Json(json!({ "status": "ok" })).into_response();
    apply_gateway_cors(&headers, &mut resp);
    resp
}

fn extract_provided_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let trimmed = auth.trim();
        if !trimmed.is_empty() {
            if trimmed.len() > 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                let tok = trimmed[7..].trim();
                if !tok.is_empty() {
                    return Some(tok);
                }
            } else if !trimmed.contains(char::is_whitespace) {
                return Some(trimmed);
            }
        }
    }
    if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let tok = xkey.trim();
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    if let Some(akey) = headers.get("api-key").and_then(|v| v.to_str().ok()) {
        let tok = akey.trim();
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    None
}

fn verify_key(expected: &str, headers: &HeaderMap, require_api_key: bool) -> bool {
    if !require_api_key {
        return true;
    }
    let Some(provided) = extract_provided_key(headers) else {
        return false;
    };
    if provided.len() != expected.len() {
        return false;
    }
    bool::from(provided.as_bytes().ct_eq(expected.as_bytes()))
}

fn error_response(
    protocol: EndpointProtocol,
    req_headers: &HeaderMap,
    status: StatusCode,
    msg: &str,
) -> Response {
    let err_type = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "invalid_request_error",
    };
    let body = if protocol == EndpointProtocol::Anthropic {
        json!({ "type": "error", "error": { "type": err_type, "message": msg } })
    } else {
        json!({ "error": { "type": err_type, "message": msg } })
    };
    let mut resp = (status, Json(body)).into_response();
    apply_gateway_cors(req_headers, &mut resp);
    resp
}

fn model_object(protocol: EndpointProtocol, model: &str) -> Value {
    if protocol == EndpointProtocol::Anthropic {
        json!({ "id": model, "display_name": model, "type": "model" })
    } else {
        json!({ "id": model, "object": "model", "owned_by": "yttrium" })
    }
}

async fn handle_list_models(State(st): State<ProxyState>, headers: HeaderMap) -> Response {
    if !verify_key(
        &st.expected_key,
        &headers,
        st.require_api_key.load(Ordering::Relaxed),
    ) {
        return error_response(
            st.protocol,
            &headers,
            StatusCode::UNAUTHORIZED,
            "Invalid local API key",
        );
    }
    let effective_model = resolve_effective_model(&st.model_id_override, &st.worker_model_alias);
    let obj = model_object(st.protocol, &effective_model);
    let body = if st.protocol == EndpointProtocol::Anthropic {
        json!({ "data": [obj], "first_id": effective_model, "last_id": effective_model, "has_more": false })
    } else {
        json!({ "object": "list", "data": [obj] })
    };
    let mut resp = Json(body).into_response();
    apply_gateway_cors(&headers, &mut resp);
    resp
}

async fn handle_get_model(
    State(st): State<ProxyState>,
    headers: HeaderMap,
    AxumPath(_id): AxumPath<String>,
) -> Response {
    if !verify_key(
        &st.expected_key,
        &headers,
        st.require_api_key.load(Ordering::Relaxed),
    ) {
        return error_response(
            st.protocol,
            &headers,
            StatusCode::UNAUTHORIZED,
            "Invalid local API key",
        );
    }
    let effective_model = resolve_effective_model(&st.model_id_override, &st.worker_model_alias);
    let mut resp = Json(model_object(st.protocol, &effective_model)).into_response();
    apply_gateway_cors(&headers, &mut resp);
    resp
}

struct ActiveRequestGuard(Arc<AtomicU32>);
impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn proxy_json_post(
    st: ProxyState,
    headers: HeaderMap,
    worker_path: &str,
    raw_body: axum::body::Bytes,
) -> Response {
    if !verify_key(
        &st.expected_key,
        &headers,
        st.require_api_key.load(Ordering::Relaxed),
    ) {
        return error_response(
            st.protocol,
            &headers,
            StatusCode::UNAUTHORIZED,
            "Invalid local API key",
        );
    }
    let mut payload: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => {
            return error_response(
                st.protocol,
                &headers,
                StatusCode::BAD_REQUEST,
                "Invalid JSON",
            );
        }
    };
    let Some(obj) = payload.as_object_mut() else {
        return error_response(
            st.protocol,
            &headers,
            StatusCode::BAD_REQUEST,
            "Expected a JSON object",
        );
    };
    // Always route single-model local proxy requests to the real loaded worker model
    // alias so PolyStrata keeps its model-family heuristics and never hits 404.
    obj.insert(
        "model".to_string(),
        Value::String(st.worker_model_alias.clone()),
    );

    // Snapshot the public model ID once per request so streaming frames stay consistent.
    let (effective_model, has_override) = {
        let ov = st
            .model_id_override
            .read()
            .ok()
            .and_then(|g| normalize_model_override(g.as_deref()));
        match ov {
            Some(custom) => (custom, true),
            None => (st.worker_model_alias.clone(), false),
        }
    };
    let should_rewrite = has_override || effective_model != st.worker_model_alias;

    st.total_requests.fetch_add(1, Ordering::Relaxed);
    st.active_requests.fetch_add(1, Ordering::Relaxed);
    let _guard = ActiveRequestGuard(st.active_requests.clone());

    let url = format!("{}{worker_path}", st.worker_base_url);
    let mut req = st
        .client
        .post(&url)
        .header(
            header::AUTHORIZATION,
            format!("Bearer {}", st.worker_api_key),
        )
        .json(&payload);

    if st.protocol == EndpointProtocol::Anthropic {
        req = req.header("x-api-key", &st.worker_api_key);
        let ver = headers
            .get("anthropic-version")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("2023-06-01");
        req = req.header("anthropic-version", ver);
        if let Some(beta) = headers.get("anthropic-beta").and_then(|v| v.to_str().ok()) {
            req = req.header("anthropic-beta", beta);
        }
    }

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            return error_response(
                st.protocol,
                &headers,
                StatusCode::SERVICE_UNAVAILABLE,
                &format!("Engine worker unavailable: {e}"),
            );
        }
    };

    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let content_type_lower = content_type.to_ascii_lowercase();

    if content_type_lower.starts_with("text/event-stream") {
        let mut resp = if should_rewrite {
            Response::new(Body::from_stream(rewrite_sse_stream(
                upstream,
                effective_model,
            )))
        } else {
            let stream = upstream
                .bytes_stream()
                .map(|item| item.map_err(|e| std::io::Error::other(e.to_string())));
            Response::new(Body::from_stream(stream))
        };
        *resp.status_mut() = status;
        if let Ok(hv) = HeaderValue::from_str(&content_type) {
            resp.headers_mut().insert(header::CONTENT_TYPE, hv);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        apply_gateway_cors(&headers, &mut resp);
        return resp;
    }

    match upstream.bytes().await {
        Ok(bytes) => {
            let out_bytes = if should_rewrite && content_type_lower.starts_with("application/json")
            {
                if let Ok(mut val) = serde_json::from_slice::<Value>(&bytes)
                    && rewrite_json_model_field(&mut val, &effective_model)
                    && let Ok(encoded) = serde_json::to_vec(&val)
                {
                    axum::body::Bytes::from(encoded)
                } else {
                    bytes
                }
            } else {
                bytes
            };
            let mut resp = Response::new(Body::from(out_bytes));
            *resp.status_mut() = status;
            if let Ok(hv) = HeaderValue::from_str(&content_type) {
                resp.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            apply_gateway_cors(&headers, &mut resp);
            resp
        }
        Err(_) => error_response(
            st.protocol,
            &headers,
            StatusCode::BAD_GATEWAY,
            "Failed reading upstream response",
        ),
    }
}

/// Builds the OpenAI-compatible `axum::Router` (strict API key enforcement enabled).
pub fn build_openai_router(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
) -> Router {
    build_openai_router_with_policy(
        expected_key,
        model_alias,
        worker_base_url,
        worker_api_key,
        GatewayCounters::default(),
        Arc::new(AtomicBool::new(true)),
    )
}

/// Builds the OpenAI-compatible `axum::Router` sharing live request counters.
pub fn build_openai_router_with_counters(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
) -> Router {
    build_openai_router_with_policy(
        expected_key,
        model_alias,
        worker_base_url,
        worker_api_key,
        counters,
        Arc::new(AtomicBool::new(true)),
    )
}

/// Builds the OpenAI-compatible `axum::Router` with live counters and toggleable auth policy.
pub fn build_openai_router_with_policy(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
    require_api_key: Arc<AtomicBool>,
) -> Router {
    build_openai_router_with_override(
        expected_key,
        model_alias,
        Arc::new(RwLock::new(None)),
        worker_base_url,
        worker_api_key,
        counters,
        require_api_key,
    )
}

/// Builds the OpenAI-compatible `axum::Router` with live counters, toggleable auth policy,
/// and a live-updatable public model ID override.
#[allow(clippy::too_many_arguments)]
pub fn build_openai_router_with_override(
    expected_key: String,
    worker_model_alias: String,
    model_id_override: Arc<RwLock<Option<String>>>,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
    require_api_key: Arc<AtomicBool>,
) -> Router {
    let client = reqwest::Client::builder()
        .no_proxy()
        .pool_max_idle_per_host(0)
        .tcp_nodelay(true)
        .build()
        .unwrap_or_default();
    let state = ProxyState {
        protocol: EndpointProtocol::OpenAi,
        worker_model_alias,
        model_id_override,
        expected_key,
        require_api_key,
        worker_base_url,
        worker_api_key,
        client,
        total_requests: counters.total_requests,
        active_requests: counters.active_requests,
    };
    Router::new()
        .route(
            "/health",
            get(handle_gateway_health).options(gateway_preflight),
        )
        .route(
            "/v1/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/v1/v1/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/v1/models/{id}",
            get(handle_get_model).options(gateway_preflight),
        )
        .route(
            "/models/{id}",
            get(handle_get_model).options(gateway_preflight),
        )
        .route(
            "/v1/chat/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/chat/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/chat/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/chat/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/v1/chat/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/chat/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/v1/completions",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/completions", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/responses",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/responses", b))
                .options(gateway_preflight),
        )
        .route(
            "/responses",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/responses", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/v1/responses",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/responses", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/responses/input_tokens",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/responses/input_tokens", b))
                .options(gateway_preflight),
        )
        .route("/{*path}", options(gateway_preflight))
        .with_state(state)
}

/// Builds the Anthropic-compatible `axum::Router` (strict API key enforcement enabled).
pub fn build_anthropic_router(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
) -> Router {
    build_anthropic_router_with_policy(
        expected_key,
        model_alias,
        worker_base_url,
        worker_api_key,
        GatewayCounters::default(),
        Arc::new(AtomicBool::new(true)),
    )
}

/// Builds the Anthropic-compatible `axum::Router` sharing live request counters.
pub fn build_anthropic_router_with_counters(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
) -> Router {
    build_anthropic_router_with_policy(
        expected_key,
        model_alias,
        worker_base_url,
        worker_api_key,
        counters,
        Arc::new(AtomicBool::new(true)),
    )
}

/// Builds the Anthropic-compatible `axum::Router` with live counters and toggleable auth policy.
pub fn build_anthropic_router_with_policy(
    expected_key: String,
    model_alias: String,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
    require_api_key: Arc<AtomicBool>,
) -> Router {
    build_anthropic_router_with_override(
        expected_key,
        model_alias,
        Arc::new(RwLock::new(None)),
        worker_base_url,
        worker_api_key,
        counters,
        require_api_key,
    )
}

/// Builds the Anthropic-compatible `axum::Router` with live counters, toggleable auth policy,
/// and a live-updatable public model ID override.
#[allow(clippy::too_many_arguments)]
pub fn build_anthropic_router_with_override(
    expected_key: String,
    worker_model_alias: String,
    model_id_override: Arc<RwLock<Option<String>>>,
    worker_base_url: String,
    worker_api_key: String,
    counters: GatewayCounters,
    require_api_key: Arc<AtomicBool>,
) -> Router {
    let client = reqwest::Client::builder()
        .no_proxy()
        .pool_max_idle_per_host(0)
        .tcp_nodelay(true)
        .build()
        .unwrap_or_default();
    let state = ProxyState {
        protocol: EndpointProtocol::Anthropic,
        worker_model_alias,
        model_id_override,
        expected_key,
        require_api_key,
        worker_base_url,
        worker_api_key,
        client,
        total_requests: counters.total_requests,
        active_requests: counters.active_requests,
    };
    Router::new()
        .route(
            "/health",
            get(handle_gateway_health).options(gateway_preflight),
        )
        .route(
            "/v1/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/v1/v1/models",
            get(handle_list_models).options(gateway_preflight),
        )
        .route(
            "/v1/models/{id}",
            get(handle_get_model).options(gateway_preflight),
        )
        .route(
            "/models/{id}",
            get(handle_get_model).options(gateway_preflight),
        )
        .route(
            "/v1/messages",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages", b))
                .options(gateway_preflight),
        )
        .route(
            "/messages",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/v1/messages",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/messages/count_tokens",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages/count_tokens", b))
                .options(gateway_preflight),
        )
        .route(
            "/messages/count_tokens",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages/count_tokens", b))
                .options(gateway_preflight),
        )
        .route(
            "/v1/v1/messages/count_tokens",
            post(|State(st), h, b| proxy_json_post(st, h, "/v1/messages/count_tokens", b))
                .options(gateway_preflight),
        )
        .route("/{*path}", options(gateway_preflight))
        .with_state(state)
}

fn is_allowed_local_origin(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else {
        return true;
    };
    let lower = origin.to_ascii_lowercase();
    lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("tauri://localhost")
        || lower.starts_with("http://tauri.localhost")
        || lower.starts_with("https://tauri.localhost")
}

fn apply_local_cors_headers(headers: &HeaderMap, resp: &mut Response) {
    if let Some(origin) = headers.get(header::ORIGIN) {
        resp.headers_mut()
            .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
        resp.headers_mut()
            .insert(header::VARY, HeaderValue::from_static("Origin"));
        resp.headers_mut().insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        resp.headers_mut().insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("content-type, authorization"),
        );
    }
}

async fn control_preflight(headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut resp = StatusCode::NO_CONTENT.into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

/// Builds the headless Control & Telemetry `axum::Router`.
pub fn build_control_router(
    hardware: HardwareProfile,
    telemetry: TelemetryHub,
    endpoints_public: Value,
    model_alias: String,
) -> Router {
    build_control_router_with_plan(hardware, telemetry, endpoints_public, model_alias, None)
}

/// Builds the Control & Telemetry `axum::Router` including the active execution plan JSON.
pub fn build_control_router_with_plan(
    hardware: HardwareProfile,
    telemetry: TelemetryHub,
    endpoints_public: Value,
    model_alias: String,
    plan_json: Option<Value>,
) -> Router {
    build_control_router_inner(
        hardware,
        telemetry,
        endpoints_public,
        model_alias,
        plan_json,
        None,
        None,
    )
}

/// Builds the Control & Telemetry `axum::Router` with live model ID override reflection
/// on `GET /api/v1/endpoints`.
#[allow(clippy::too_many_arguments)]
pub fn build_control_router_live(
    hardware: HardwareProfile,
    telemetry: TelemetryHub,
    endpoints_public: Value,
    model_alias: String,
    plan_json: Option<Value>,
    openai_model_override: Arc<RwLock<Option<String>>>,
    anthropic_model_override: Arc<RwLock<Option<String>>>,
) -> Router {
    build_control_router_inner(
        hardware,
        telemetry,
        endpoints_public,
        model_alias,
        plan_json,
        Some(openai_model_override),
        Some(anthropic_model_override),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_control_router_inner(
    hardware: HardwareProfile,
    telemetry: TelemetryHub,
    endpoints_public: Value,
    model_alias: String,
    plan_json: Option<Value>,
    openai_model_override: Option<Arc<RwLock<Option<String>>>>,
    anthropic_model_override: Option<Arc<RwLock<Option<String>>>>,
) -> Router {
    let state = ControlState {
        hardware,
        telemetry,
        endpoints_public,
        model_alias,
        plan_json,
        openai_model_override,
        anthropic_model_override,
    };
    Router::new()
        .route("/api/v1/status", get(control_status))
        .route("/api/v1/hardware", get(control_hardware))
        .route("/api/v1/endpoints", get(control_endpoints))
        .route("/api/v1/plan", get(control_plan))
        .route("/api/v1/telemetry/latest", get(control_telemetry_latest))
        .route("/api/v1/telemetry/history", get(control_telemetry_history))
        .route("/api/v1/telemetry/stream", get(control_telemetry_stream))
        .route("/api/v1/{*path}", options(control_preflight))
        .with_state(state)
}

async fn control_status(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut resp = Json(json!({ "status": "ready", "model": st.model_alias })).into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_hardware(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut resp = Json(&st.hardware).into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_endpoints(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut payload = st.endpoints_public.clone();
    if let Some(root) = payload.as_object_mut() {
        for (key, lock) in [
            ("openai", &st.openai_model_override),
            ("anthropic", &st.anthropic_model_override),
        ] {
            if let Some(ov_lock) = lock
                && let Some(ep) = root.get_mut(key).and_then(Value::as_object_mut)
            {
                let current_override = ov_lock
                    .read()
                    .ok()
                    .and_then(|g| normalize_model_override(g.as_deref()));
                let effective = current_override
                    .as_deref()
                    .unwrap_or(&st.model_alias)
                    .to_string();
                ep.insert("model".to_string(), Value::String(effective));
                ep.insert(
                    "loaded_model".to_string(),
                    Value::String(st.model_alias.clone()),
                );
                ep.insert(
                    "model_override".to_string(),
                    current_override.map_or(Value::Null, Value::String),
                );
            }
        }
    }
    let mut resp = Json(payload).into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_plan(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let payload = st.plan_json.unwrap_or_else(|| json!({}));
    let mut resp = Json(payload).into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_telemetry_latest(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut resp = match st.telemetry.latest().await {
        Some(snap) => Json(snap).into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "no telemetry yet" })),
        )
            .into_response(),
    };
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_telemetry_history(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let frames = st.telemetry.history(180).await;
    let mut resp = Json(frames).into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

async fn control_telemetry_stream(State(st): State<ControlState>, headers: HeaderMap) -> Response {
    if !is_allowed_local_origin(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let rx = st.telemetry.tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|res| async move {
        match res {
            Ok(snap) => {
                let data = serde_json::to_string(&snap).ok()?;
                Some(Ok::<Event, Infallible>(Event::default().data(data)))
            }
            Err(_) => None,
        }
    });
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    apply_local_cors_headers(&headers, &mut resp);
    resp
}

/// Handle controlling all three loopback HTTP servers (OpenAI, Anthropic, Control).
pub struct GatewayServers {
    shutdowns: Vec<oneshot::Sender<()>>,
    handles: Vec<tokio::task::JoinHandle<()>>,
    require_api_key: Arc<AtomicBool>,
    worker_model_alias: String,
    openai_model_override: Arc<RwLock<Option<String>>>,
    anthropic_model_override: Arc<RwLock<Option<String>>>,
}

impl GatewayServers {
    /// Updates API key enforcement live on both OpenAI and Anthropic listeners.
    pub fn set_require_api_key(&self, enabled: bool) {
        self.require_api_key.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether API key enforcement is currently enabled on the listeners.
    pub fn require_api_key(&self) -> bool {
        self.require_api_key.load(Ordering::Relaxed)
    }

    /// Updates the public model ID override live for the given protocol.
    pub fn set_model_id_override(&self, protocol: EndpointProtocol, model_id: Option<String>) {
        let normalized = normalize_model_override(model_id.as_deref());
        let lock = match protocol {
            EndpointProtocol::OpenAi => &self.openai_model_override,
            EndpointProtocol::Anthropic => &self.anthropic_model_override,
        };
        if let Ok(mut guard) = lock.write() {
            *guard = normalized;
        }
    }

    /// Returns the currently active model ID override for the given protocol.
    pub fn model_id_override(&self, protocol: EndpointProtocol) -> Option<String> {
        let lock = match protocol {
            EndpointProtocol::OpenAi => &self.openai_model_override,
            EndpointProtocol::Anthropic => &self.anthropic_model_override,
        };
        lock.read()
            .ok()
            .and_then(|g| normalize_model_override(g.as_deref()))
    }

    /// Returns the effective public model ID advertised by the given protocol listener.
    pub fn effective_model_id(&self, protocol: EndpointProtocol) -> String {
        let lock = match protocol {
            EndpointProtocol::OpenAi => &self.openai_model_override,
            EndpointProtocol::Anthropic => &self.anthropic_model_override,
        };
        resolve_effective_model(lock, &self.worker_model_alias)
    }

    /// Returns the underlying loaded worker model alias sent upstream to PolyStrata.
    pub fn worker_model_alias(&self) -> &str {
        &self.worker_model_alias
    }

    /// Binds and starts the OpenAI, Anthropic, and headless Control/Telemetry servers on `127.0.0.1`.
    #[allow(clippy::too_many_arguments)]
    pub async fn start(
        keystore: &KeyStore,
        control_port: u16,
        worker_base_url: String,
        worker_api_key: String,
        hardware: HardwareProfile,
        telemetry: TelemetryHub,
        plan_json: Option<Value>,
        counters: GatewayCounters,
    ) -> Result<Self, GatewayError> {
        let mut shutdowns = Vec::new();
        let mut handles = Vec::new();
        let require_api_key = Arc::new(AtomicBool::new(keystore.require_api_key));
        let worker_model_alias = keystore.openai_cfg.model_alias.clone();
        let openai_model_override = Arc::new(RwLock::new(normalize_model_override(
            keystore.openai_cfg.model_id_override.as_deref(),
        )));
        let anthropic_model_override = Arc::new(RwLock::new(normalize_model_override(
            keystore.anthropic_cfg.model_id_override.as_deref(),
        )));

        let specs = vec![
            (
                SocketAddr::from(([127, 0, 0, 1], keystore.openai_cfg.port)),
                build_openai_router_with_override(
                    keystore.openai_key.clone(),
                    keystore.openai_cfg.model_alias.clone(),
                    openai_model_override.clone(),
                    worker_base_url.clone(),
                    worker_api_key.clone(),
                    counters.clone(),
                    require_api_key.clone(),
                ),
            ),
            (
                SocketAddr::from(([127, 0, 0, 1], keystore.anthropic_cfg.port)),
                build_anthropic_router_with_override(
                    keystore.anthropic_key.clone(),
                    keystore.anthropic_cfg.model_alias.clone(),
                    anthropic_model_override.clone(),
                    worker_base_url,
                    worker_api_key,
                    counters,
                    require_api_key.clone(),
                ),
            ),
            (
                SocketAddr::from(([127, 0, 0, 1], control_port)),
                build_control_router_live(
                    hardware,
                    telemetry,
                    keystore.public_endpoints(),
                    worker_model_alias.clone(),
                    plan_json,
                    openai_model_override.clone(),
                    anthropic_model_override.clone(),
                ),
            ),
        ];

        for (addr, router) in specs {
            let listener = TcpListener::bind(addr)
                .await
                .map_err(|source| GatewayError::Bind {
                    addr: addr.to_string(),
                    source,
                })?;
            let (tx, rx) = oneshot::channel::<()>();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, router)
                    .with_graceful_shutdown(async {
                        let _ = rx.await;
                    })
                    .await;
            });
            shutdowns.push(tx);
            handles.push(handle);
        }

        Ok(Self {
            shutdowns,
            handles,
            require_api_key,
            worker_model_alias,
            openai_model_override,
            anthropic_model_override,
        })
    }

    /// Gracefully stops all gateway listeners, aborting any lingering SSE/streaming
    /// connections after a short deadline so shutdown never deadlocks.
    pub async fn stop(self) {
        for tx in self.shutdowns {
            let _ = tx.send(());
        }
        for mut h in self.handles {
            if tokio::time::timeout(std::time::Duration::from_millis(250), &mut h)
                .await
                .is_err()
            {
                h.abort();
                let _ = h.await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::http::Request;

    #[test]
    fn dpapi_round_trip_and_non_plaintext() {
        let secret = b"sk-yt-oai-test-secret-value-12345";
        let encrypted = protect_bytes(secret).unwrap();
        #[cfg(windows)]
        assert_ne!(encrypted.as_slice(), secret.as_slice());
        let decrypted = unprotect_bytes(&encrypted).unwrap();
        assert_eq!(decrypted.as_slice(), secret.as_slice());
    }

    #[test]
    fn key_generation_has_prefix_and_entropy() {
        let k1 = generate_api_key("sk-yt-oai-").unwrap();
        let k2 = generate_api_key("sk-yt-oai-").unwrap();
        assert!(k1.starts_with("sk-yt-oai-"));
        assert!(k2.starts_with("sk-yt-oai-"));
        assert_ne!(k1, k2);
    }

    #[tokio::test]
    async fn gateway_enforces_cross_key_401_and_origin_403() {
        let oai_app = build_openai_router(
            "sk-yt-oai-good".to_string(),
            "yttrium-moe".to_string(),
            "http://127.0.0.1:1".to_string(),
            "internal".to_string(),
        );
        // Cross-key must fail with 401
        let r1 = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer sk-yt-ant-wrong")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r1.status(), StatusCode::UNAUTHORIZED);

        // Valid key returns 200
        let r2 = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer sk-yt-oai-good")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r2.status(), StatusCode::OK);
        let body = to_bytes(r2.into_body(), 4096).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("yttrium-moe"));

        // Invalid JSON returns 400
        let r3 = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-yt-oai-good")
                .body(Body::from("{bad"))
                .unwrap(),
        )
        .await;
        assert_eq!(r3.status(), StatusCode::BAD_REQUEST);

        // Arbitrary model alias is rewritten to the loaded single model (503 here only because test upstream :1 is offline)
        let r4 = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-yt-oai-good")
                .body(Body::from(r#"{"model":"gpt-4o","messages":[]}"#))
                .unwrap(),
        )
        .await;
        assert_eq!(r4.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Route alias without /v1 and double /v1/v1 work identically
        let r4b = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/models")
                .header("x-api-key", "sk-yt-oai-good")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r4b.status(), StatusCode::OK);
        let r4c = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/v1/models")
                .header("authorization", "sk-yt-oai-good")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r4c.status(), StatusCode::OK);

        // CORS preflight OPTIONS returns 204 with Allow-Origin
        let r_opt = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://localhost:3000")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r_opt.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            r_opt
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );

        // Open localhost policy allows blank/any key
        let open_app = build_openai_router_with_policy(
            "sk-yt-oai-good".to_string(),
            "yttrium-moe".to_string(),
            "http://127.0.0.1:1".to_string(),
            "internal".to_string(),
            GatewayCounters::default(),
            Arc::new(AtomicBool::new(false)),
        );
        let r_open = tower_oneshot(
            &open_app,
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r_open.status(), StatusCode::OK);

        // Control API rejects foreign Origin with 403
        let hw = yttrium_hw::HardwareProfile {
            gpu: yttrium_hw::GpuInfo {
                index: 0,
                name: "Test GPU".to_string(),
                compute_major: 8,
                compute_minor: 6,
                vram_total_mib: 8192,
                vram_free_mib: 7000,
                pcie_link: yttrium_hw::PcieLink {
                    generation: 3,
                    width: 16,
                },
                pcie_max_link: yttrium_hw::PcieLink {
                    generation: 4,
                    width: 16,
                },
                driver_version: "test".to_string(),
            },
            cpu: yttrium_hw::CpuTopology {
                brand: "Test CPU".to_string(),
                physical_cores: 8,
                logical_processors: 16,
                p_core_count: 8,
                e_core_count: 0,
                has_avx2: true,
                has_avx512: false,
                physical_core_mask: 0x5555,
            },
            memory: yttrium_hw::MemorySnapshot {
                ram_total_mib: 32768,
                ram_available_mib: 24576,
                commit_limit_mib: 40000,
                commit_used_mib: 12000,
            },
            measured_ram_bw_gb_s: None,
            measured_pcie_h2d_gb_s: None,
        };
        let ctrl_app = build_control_router(
            hw,
            TelemetryHub::new(8),
            json!({}),
            "yttrium-moe".to_string(),
        );
        let r5 = tower_oneshot(
            &ctrl_app,
            Request::builder()
                .uri("/api/v1/status")
                .header("origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r5.status(), StatusCode::FORBIDDEN);

        for allowed in ["http://tauri.localhost", "http://localhost:5173"] {
            let resp = tower_oneshot_with_headers(
                &ctrl_app,
                Request::builder()
                    .uri("/api/v1/status")
                    .header("origin", allowed)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .and_then(|v| v.to_str().ok()),
                Some(allowed)
            );
        }
    }

    #[test]
    fn keystore_persists_model_overrides_and_loads_legacy_json() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "yttrium-keystore-override-{}-{nanos}.json",
            std::process::id()
        ));

        let mut ks = KeyStore::load_or_create(&path, 8787, 8788, "qwen4-35b-a3b-internal").unwrap();
        assert_eq!(ks.openai_cfg.model_id_override, None);
        assert_eq!(ks.anthropic_cfg.model_id_override, None);

        // Simulate a legacy file without `model_id_override` fields.
        let mut legacy: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if let Some(obj) = legacy.get_mut("openai").and_then(Value::as_object_mut) {
            obj.remove("model_id_override");
        }
        if let Some(obj) = legacy.get_mut("anthropic").and_then(Value::as_object_mut) {
            obj.remove("model_id_override");
        }
        std::fs::write(&path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();

        let reloaded =
            KeyStore::load_or_create_preserving_alias(&path, 8787, 8788, "default").unwrap();
        assert_eq!(reloaded.openai_cfg.model_alias, "qwen4-35b-a3b-internal");
        assert_eq!(reloaded.anthropic_cfg.model_alias, "qwen4-35b-a3b-internal");
        assert_eq!(reloaded.openai_cfg.model_id_override, None);
        assert_eq!(
            reloaded.openai_cfg.effective_model_id(),
            "qwen4-35b-a3b-internal"
        );

        ks.openai_cfg.model_id_override = Some("  my-custom-opencode  ".to_string());
        ks.anthropic_cfg.model_id_override = Some("claude-sonnet-4-5".to_string());
        ks.save().unwrap();

        let preserved =
            KeyStore::load_or_create_preserving_alias(&path, 8787, 8788, "default").unwrap();
        assert_eq!(preserved.openai_cfg.model_alias, "qwen4-35b-a3b-internal");
        assert_eq!(
            preserved.openai_cfg.model_id_override.as_deref(),
            Some("my-custom-opencode")
        );
        assert_eq!(
            preserved.anthropic_cfg.model_id_override.as_deref(),
            Some("claude-sonnet-4-5")
        );
        assert_eq!(
            preserved.openai_cfg.effective_model_id(),
            "my-custom-opencode"
        );
        assert_eq!(
            preserved.anthropic_cfg.effective_model_id(),
            "claude-sonnet-4-5"
        );

        let updated_alias =
            KeyStore::load_or_create(&path, 8787, 8788, "qwen4-next-loaded").unwrap();
        assert_eq!(updated_alias.openai_cfg.model_alias, "qwen4-next-loaded");
        assert_eq!(
            updated_alias.openai_cfg.model_id_override.as_deref(),
            Some("my-custom-opencode")
        );
        assert_eq!(
            updated_alias.anthropic_cfg.model_id_override.as_deref(),
            Some("claude-sonnet-4-5")
        );

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn model_id_override_rewrites_models_json_and_sse_end_to_end() {
        let recorded_models: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let rec_oai = recorded_models.clone();
        let rec_resp = recorded_models.clone();
        let rec_ant = recorded_models.clone();

        let mock_upstream = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |Json(payload): Json<Value>| {
                    let rec = rec_oai.clone();
                    async move {
                        if let Some(m) = payload.get("model").and_then(Value::as_str) {
                            rec.lock().unwrap().push(m.to_string());
                        }
                        if payload.get("stream").and_then(Value::as_bool) == Some(true) {
                            // Split a single SSE JSON line right through the `"model"` value.
                            let parts = vec![
                                Ok::<axum::body::Bytes, Infallible>(axum::body::Bytes::from_static(
                                    b"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen4-",
                                )),
                                Ok(axum::body::Bytes::from_static(
                                    b"35b-a3b-internal\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
                                )),
                                Ok(axum::body::Bytes::from_static(
                                    b"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen4-35b-a3b-internal\",\"choices\":[],\"usage\":{\"total_tokens\":2}}\r\ndata: [DONE]\n\n",
                                )),
                            ];
                            let mut resp =
                                Response::new(Body::from_stream(futures_util::stream::iter(parts)));
                            resp.headers_mut().insert(
                                header::CONTENT_TYPE,
                                HeaderValue::from_static("text/event-stream"),
                            );
                            resp
                        } else {
                            Json(json!({
                                "id": "chatcmpl-1",
                                "object": "chat.completion",
                                "model": "qwen4-35b-a3b-internal",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "model stays qwen4-35b-a3b-internal in prose"
                                    }
                                }]
                            }))
                            .into_response()
                        }
                    }
                }),
            )
            .route(
                "/v1/responses",
                post(move |Json(payload): Json<Value>| {
                    let rec = rec_resp.clone();
                    async move {
                        if let Some(m) = payload.get("model").and_then(Value::as_str) {
                            rec.lock().unwrap().push(m.to_string());
                        }
                        let sse = concat!(
                            "event: response.created\n",
                            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"qwen4-35b-a3b-internal\"}}\n\n",
                            "event: response.completed\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"qwen4-35b-a3b-internal\"}}\n\n"
                        );
                        let mut resp = Response::new(Body::from(sse));
                        resp.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        );
                        resp
                    }
                }),
            )
            .route(
                "/v1/messages",
                post(move |Json(payload): Json<Value>| {
                    let rec = rec_ant.clone();
                    async move {
                        if let Some(m) = payload.get("model").and_then(Value::as_str) {
                            rec.lock().unwrap().push(m.to_string());
                        }
                        if payload.get("stream").and_then(Value::as_bool) == Some(true) {
                            let sse = concat!(
                                "event: message_start\n",
                                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"role\":\"assistant\",\"model\":\"qwen4-35b-a3b-internal\"}}\n\n",
                                "event: message_stop\n",
                                "data: {\"type\":\"message_stop\"}\n\n"
                            );
                            let mut resp = Response::new(Body::from(sse));
                            resp.headers_mut().insert(
                                header::CONTENT_TYPE,
                                HeaderValue::from_static("text/event-stream"),
                            );
                            resp
                        } else {
                            Json(json!({
                                "id": "msg_1",
                                "type": "message",
                                "role": "assistant",
                                "model": "qwen4-35b-a3b-internal",
                                "content": [{"type": "text", "text": "hello"}]
                            }))
                            .into_response()
                        }
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = listener.local_addr().unwrap();
        let upstream_srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_upstream).await;
        });
        let upstream_url = format!("http://{upstream_addr}");

        let oai_override = Arc::new(RwLock::new(Some("my-custom-opencode".to_string())));
        let ant_override = Arc::new(RwLock::new(Some("claude-sonnet-4-5".to_string())));

        let oai_app = build_openai_router_with_override(
            "sk-yt-oai-good".to_string(),
            "qwen4-35b-a3b-internal".to_string(),
            oai_override.clone(),
            upstream_url.clone(),
            "internal".to_string(),
            GatewayCounters::default(),
            Arc::new(AtomicBool::new(false)),
        );
        let ant_app = build_anthropic_router_with_override(
            "sk-yt-ant-good".to_string(),
            "qwen4-35b-a3b-internal".to_string(),
            ant_override.clone(),
            upstream_url,
            "internal".to_string(),
            GatewayCounters::default(),
            Arc::new(AtomicBool::new(false)),
        );

        // OpenAI /v1/models and /v1/models/{id}
        let r_models = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let models_json: Value =
            serde_json::from_slice(&to_bytes(r_models.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(models_json["data"][0]["id"], "my-custom-opencode");

        let r_model_get = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/models/anything")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let model_json: Value =
            serde_json::from_slice(&to_bytes(r_model_get.into_body(), 4096).await.unwrap())
                .unwrap();
        assert_eq!(model_json["id"], "my-custom-opencode");

        // OpenAI non-streaming JSON
        let r_chat = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"my-custom-opencode","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await;
        let chat_json: Value =
            serde_json::from_slice(&to_bytes(r_chat.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(chat_json["model"], "my-custom-opencode");
        assert_eq!(
            chat_json["choices"][0]["message"]["content"],
            "model stays qwen4-35b-a3b-internal in prose"
        );

        // OpenAI chunk-split SSE
        let r_sse = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"my-custom-opencode","stream":true,"messages":[]}"#,
                ))
                .unwrap(),
        )
        .await;
        let sse_text =
            String::from_utf8(to_bytes(r_sse.into_body(), 8192).await.unwrap().to_vec()).unwrap();
        assert!(sse_text.contains("\"model\":\"my-custom-opencode\""));
        assert!(!sse_text.contains("qwen4-35b-a3b-internal"));
        assert!(sse_text.contains("data: [DONE]"));

        // OpenAI /v1/responses SSE
        let r_resp_sse = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"my-custom-opencode","stream":true}"#,
                ))
                .unwrap(),
        )
        .await;
        let resp_sse_text = String::from_utf8(
            to_bytes(r_resp_sse.into_body(), 8192)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert_eq!(
            resp_sse_text
                .matches("\"model\":\"my-custom-opencode\"")
                .count(),
            2
        );
        assert!(!resp_sse_text.contains("qwen4-35b-a3b-internal"));

        // Anthropic /v1/models
        let r_ant_models = tower_oneshot(
            &ant_app,
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let ant_models_json: Value =
            serde_json::from_slice(&to_bytes(r_ant_models.into_body(), 4096).await.unwrap())
                .unwrap();
        assert_eq!(ant_models_json["data"][0]["id"], "claude-sonnet-4-5");
        assert_eq!(
            ant_models_json["data"][0]["display_name"],
            "claude-sonnet-4-5"
        );
        assert_eq!(ant_models_json["first_id"], "claude-sonnet-4-5");
        assert_eq!(ant_models_json["last_id"], "claude-sonnet-4-5");

        // Anthropic non-streaming JSON
        let r_ant_json = tower_oneshot(
            &ant_app,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"claude-sonnet-4-5","messages":[]}"#))
                .unwrap(),
        )
        .await;
        let ant_json: Value =
            serde_json::from_slice(&to_bytes(r_ant_json.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(ant_json["model"], "claude-sonnet-4-5");

        // Anthropic SSE message_start
        let r_ant_sse = tower_oneshot(
            &ant_app,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"claude-sonnet-4-5","stream":true,"messages":[]}"#,
                ))
                .unwrap(),
        )
        .await;
        let ant_sse_text = String::from_utf8(
            to_bytes(r_ant_sse.into_body(), 8192)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(ant_sse_text.contains("\"model\":\"claude-sonnet-4-5\""));
        assert!(!ant_sse_text.contains("qwen4-35b-a3b-internal"));

        // Verify live control /api/v1/endpoints reflection
        let hw = yttrium_hw::HardwareProfile {
            gpu: yttrium_hw::GpuInfo {
                index: 0,
                name: "Test GPU".to_string(),
                compute_major: 8,
                compute_minor: 6,
                vram_total_mib: 8192,
                vram_free_mib: 7000,
                pcie_link: yttrium_hw::PcieLink {
                    generation: 3,
                    width: 16,
                },
                pcie_max_link: yttrium_hw::PcieLink {
                    generation: 4,
                    width: 16,
                },
                driver_version: "test".to_string(),
            },
            cpu: yttrium_hw::CpuTopology {
                brand: "Test CPU".to_string(),
                physical_cores: 8,
                logical_processors: 16,
                p_core_count: 8,
                e_core_count: 0,
                has_avx2: true,
                has_avx512: false,
                physical_core_mask: 0x5555,
            },
            memory: yttrium_hw::MemorySnapshot {
                ram_total_mib: 32768,
                ram_available_mib: 24576,
                commit_limit_mib: 40000,
                commit_used_mib: 12000,
            },
            measured_ram_bw_gb_s: None,
            measured_pcie_h2d_gb_s: None,
        };
        let ctrl_app = build_control_router_live(
            hw,
            TelemetryHub::new(8),
            json!({
                "openai": { "base_url": "http://127.0.0.1:8787/v1", "port": 8787, "model": "qwen4-35b-a3b-internal", "enabled": true, "key_suffix": "12345" },
                "anthropic": { "base_url": "http://127.0.0.1:8788", "port": 8788, "model": "qwen4-35b-a3b-internal", "enabled": true, "key_suffix": "67890" }
            }),
            "qwen4-35b-a3b-internal".to_string(),
            None,
            oai_override.clone(),
            ant_override,
        );
        let r_ep = tower_oneshot(
            &ctrl_app,
            Request::builder()
                .uri("/api/v1/endpoints")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let ep_json: Value =
            serde_json::from_slice(&to_bytes(r_ep.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(ep_json["openai"]["model"], "my-custom-opencode");
        assert_eq!(ep_json["openai"]["loaded_model"], "qwen4-35b-a3b-internal");
        assert_eq!(ep_json["openai"]["model_override"], "my-custom-opencode");
        assert_eq!(ep_json["anthropic"]["model"], "claude-sonnet-4-5");

        // Reset OpenAI override back to None and verify immediate fallback.
        *oai_override.write().unwrap() = None;
        let r_models_reset = tower_oneshot(
            &oai_app,
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let models_reset: Value =
            serde_json::from_slice(&to_bytes(r_models_reset.into_body(), 4096).await.unwrap())
                .unwrap();
        assert_eq!(models_reset["data"][0]["id"], "qwen4-35b-a3b-internal");

        let r_chat_reset = tower_oneshot(
            &oai_app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"arbitrary","messages":[]}"#))
                .unwrap(),
        )
        .await;
        let chat_reset: Value =
            serde_json::from_slice(&to_bytes(r_chat_reset.into_body(), 4096).await.unwrap())
                .unwrap();
        assert_eq!(chat_reset["model"], "qwen4-35b-a3b-internal");

        // Every upstream request MUST have received the real loaded model alias.
        let seen = recorded_models.lock().unwrap().clone();
        assert_eq!(seen.len(), 6);
        assert!(seen.iter().all(|m| m == "qwen4-35b-a3b-internal"));

        upstream_srv.abort();
    }

    async fn tower_oneshot(router: &Router, req: Request<Body>) -> Response {
        tower_oneshot_with_headers(router, req).await
    }

    async fn tower_oneshot_with_headers(router: &Router, req: Request<Body>) -> Response {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router.clone();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let uri = format!("http://{}{}", addr, req.uri());
        let mut builder = client.request(
            reqwest::Method::from_bytes(req.method().as_str().as_bytes()).unwrap(),
            uri,
        );
        for (k, v) in req.headers() {
            builder = builder.header(k.as_str(), v.to_str().unwrap());
        }
        let body_bytes = to_bytes(req.into_body(), 1024 * 64).await.unwrap();
        if !body_bytes.is_empty() {
            builder = builder.body(body_bytes.to_vec());
        }
        let resp = builder.send().await.unwrap();
        let status = StatusCode::from_u16(resp.status().as_u16()).unwrap();
        let resp_headers = resp.headers().clone();
        let bytes = resp.bytes().await.unwrap();
        srv.abort();
        let mut out = Response::builder()
            .status(status)
            .body(Body::from(bytes))
            .unwrap();
        *out.headers_mut() = resp_headers;
        out
    }
}
