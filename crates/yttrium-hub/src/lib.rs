//! Resumable Hugging Face model downloader, remote GGUF Range fit checker,
//! and TOML model profile store for **Yttrium**.

use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use yttrium_gguf::{
    GgufError, ModelArchitecture, inspect_gguf_header_slice, is_polystrata_supported_arch,
};
use yttrium_hw::HardwareProfile;
use yttrium_planner::ModelProfile;

/// Default Hugging Face Hub base URL.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";
/// Number of leading bytes requested when probing a remote GGUF v3 header.
pub const REMOTE_HEADER_PROBE_BYTES: u64 = 4 * 1024 * 1024;

/// Errors returned by profile persistence, Hugging Face discovery, fit checks, and downloads.
#[derive(Debug, Error)]
pub enum HubError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("unexpected HTTP status {status} from {url}")]
    HttpStatus { url: String, status: u16 },
    #[error("failed to parse TOML profile: {0}")]
    TomlDe(#[from] toml::de::Error),
    #[error("failed to serialize TOML profile: {0}")]
    TomlSer(#[from] toml::ser::Error),
    #[error("GGUF header inspection failed: {0}")]
    Gguf(#[from] GgufError),
    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch { expected: String, actual: String },
    #[error("no model profiles found in {0}")]
    ProfileNotFound(String),
}

/// Multi-profile TOML wrapper (`[[profiles]]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileCollection {
    pub profiles: Vec<ModelProfile>,
}

/// Loads all model profiles from either a single-profile TOML file or a `[[profiles]]` collection.
pub fn load_profiles(path: &Path) -> Result<Vec<ModelProfile>, HubError> {
    let raw = std::fs::read_to_string(path)?;
    if let Ok(single) = toml::from_str::<ModelProfile>(&raw) {
        return Ok(vec![single]);
    }
    let collection: ProfileCollection = toml::from_str(&raw)?;
    if collection.profiles.is_empty() {
        return Err(HubError::ProfileNotFound(path.display().to_string()));
    }
    Ok(collection.profiles)
}

/// Loads the first (or only) model profile from a TOML file.
pub fn load_profile(path: &Path) -> Result<ModelProfile, HubError> {
    load_profiles(path)?
        .into_iter()
        .next()
        .ok_or_else(|| HubError::ProfileNotFound(path.display().to_string()))
}

/// Saves a single `ModelProfile` as pretty-printed TOML, creating parent directories if needed.
pub fn save_profile(path: &Path, profile: &ModelProfile) -> Result<(), HubError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let text = toml::to_string_pretty(profile)?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Metadata for a GGUF file discovered in a Hugging Face model repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileInfo {
    pub path: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub download_url: String,
}

/// Summary card returned by Hugging Face GGUF repository search (strictly filtered to PolyStrata).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelSummary {
    pub id: String,
    pub author: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
    pub last_modified: Option<String>,
    /// Matched PolyStrata (`strata-poly`) architecture family label, e.g. `"Qwen4 · qwen4exp"`.
    #[serde(default)]
    pub polystrata_family: Option<String>,
}

/// Seed queries covering every model family natively supported by PolyStrata (`strata-poly`).
const POLYSTRATA_BROWSE_SEEDS: &[&str] = &[
    "Qwen4-35B-A3B",
    "NemoChonk-Nano-95B",
    "Qwen3.6-35B-A3B",
    "Gemma-4-26B",
    "LFM2.5-24B",
    "Inkling-2-Mini",
    "Ornith-1.5",
    "Tiel-Coder",
    "Flint-40B",
    "Clover-35B",
    "GLM-5.3-Flash",
];

/// Classifies whether a Hugging Face repository belongs to a model family natively supported
/// by PolyStrata (`strata-poly`), returning a human-readable family/architecture label.
///
/// Incompatible families (Llama, Mistral, Phi, Qwen2.5, dense Qwen3, Gemma 2/3, DeepSeek V3/R1,
/// etc.) return `None` and are excluded from Yttrium Hub search results.
pub fn match_polystrata_family(repo_id: &str, tags: &[String]) -> Option<&'static str> {
    let lower_id = repo_id.to_ascii_lowercase();
    let lower_tags = tags.join(" ").to_ascii_lowercase();
    let hay = format!("{lower_id} {lower_tags}");

    // Exclude standalone drafter / adapter-only / retired DeepSeek V4.1 repos that aren't
    // runnable base `strata-poly` MoE GGUF models.
    if lower_id.contains("dflash")
        || lower_id.contains("dblaze")
        || lower_id.contains("dspark")
        || lower_id.contains("control-vector")
        || lower_id.contains("controlvector")
        || lower_id.contains("lora")
        || lower_id.contains("deepseek-v4.1")
        || lower_id.contains("deepseek_v4_1")
        || lower_id.contains("deepseek41")
    {
        return None;
    }

    if lower_id.contains("qwen4")
        || lower_id.contains("qwen-4")
        || lower_id.contains("qwen_4")
        || hay.contains("qwen4exp")
    {
        return Some("Qwen4 · qwen4exp");
    }
    if lower_id.contains("nemochonk")
        || lower_id.contains("nemo-chonk")
        || lower_id.contains("nemo_chonk")
        || lower_id.contains("mistral-5-nano")
        || lower_id.contains("mistral_5_nano")
        || hay.contains("nemochonk")
    {
        if lower_id.contains("422b") || lower_id.contains("flash") {
            return Some("NemoChonk · nemochonk");
        }
        return Some("NemoChonk 95B · nemochonk");
    }
    if lower_id.contains("qwen3.6")
        || lower_id.contains("qwen3-6")
        || lower_id.contains("qwen3_6")
        || hay.contains("qwen35moe")
        || (lower_id.contains("qwen3.5")
            && (lower_id.contains("a3b")
                || lower_id.contains("35b")
                || lower_id.contains("122b")
                || lower_id.contains("moe")))
    {
        return Some("Qwen3.6 / 3.5 MoE · qwen35moe");
    }
    if lower_id.contains("qwen3-next")
        || lower_id.contains("qwen3_next")
        || hay.contains("qwen3next")
    {
        return Some("Qwen3-Next · qwen3next");
    }
    if lower_id.contains("ornith")
        || lower_id.contains("tiel-coder")
        || lower_id.contains("tiel_coder")
        || lower_id.contains("occamy")
        || lower_id.contains("groot-19b")
        || lower_id.contains("groot_19b")
        || lower_id.contains("minicpm-v-4.7")
        || lower_id.contains("minicpmv-4.7")
    {
        return Some("Qwen35MoE Family · qwen35moe");
    }
    if (lower_id.contains("gemma-4") || lower_id.contains("gemma4") || lower_id.contains("gemma_4"))
        && (lower_id.contains("26b") || lower_id.contains("a4b") || lower_id.contains("moe"))
    {
        return Some("Gemma 4 MoE · gemma4");
    }
    if lower_id.contains("lfm2.5-24b")
        || lower_id.contains("lfm2.5_24b")
        || lower_id.contains("lfm2-24b")
        || lower_id.contains("lfm-2.5-24b")
        || hay.contains("lfm2moe")
    {
        return Some("LFM2.5 MoE · lfm2moe");
    }
    if lower_id.contains("inkling-2")
        || lower_id.contains("inkling2")
        || lower_id.contains("inkling_2")
    {
        return Some("Inkling 2 · inkling2_loop");
    }
    if lower_id.contains("flint-40b")
        || lower_id.contains("flint_40b")
        || lower_id.contains("flint.")
        || lower_id.contains("flint-a2.5b")
    {
        return Some("Flint · flint");
    }
    if lower_id.contains("clover-35b")
        || lower_id.contains("clover_35b")
        || lower_id.contains("clover-moe")
        || hay.contains("clover_moe")
    {
        return Some("Clover MoE · clover_moe");
    }
    if lower_id.contains("kolibri-1")
        || lower_id.contains("kolibri1")
        || lower_id.contains("kolibri_1")
    {
        return Some("Kolibri 1 · kolibri1");
    }
    if lower_id.contains("laguna-s")
        || lower_id.contains("laguna_s")
        || lower_id.contains("laguna-2.1")
    {
        return Some("Laguna · laguna");
    }
    if lower_id.contains("glm-5.3")
        || lower_id.contains("glm5.3")
        || lower_id.contains("glm-5-3")
        || hay.contains("glm5next")
    {
        return Some("GLM 5.3 Flash · glm5next");
    }
    if lower_id.contains("deepseek-v4")
        || lower_id.contains("deepseek_v4")
        || hay.contains("deepseek4")
    {
        return Some("DeepSeek V4 · deepseek4");
    }
    None
}

fn parse_hf_model_summary(val: &serde_json::Value) -> Option<HfModelSummary> {
    let id = val
        .get("id")
        .or_else(|| val.get("modelId"))
        .and_then(|v| v.as_str())?
        .to_string();
    let (split_author, split_name) = match id.split_once('/') {
        Some((a, n)) => (a.to_string(), n.to_string()),
        None => ("huggingface".to_string(), id.clone()),
    };
    let author = val
        .get("author")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or(split_author);
    let gated = match val.get("gated") {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => !s.is_empty() && !s.eq_ignore_ascii_case("false"),
        _ => false,
    };
    let tags: Vec<String> = val
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let polystrata_family = match_polystrata_family(&id, &tags).map(str::to_string);
    Some(HfModelSummary {
        id,
        author,
        name: split_name,
        downloads: val.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
        likes: val.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
        gated,
        pipeline_tag: val
            .get("pipeline_tag")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        tags,
        last_modified: val
            .get("lastModified")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        polystrata_family,
    })
}

async fn fetch_hf_search_slice(
    client: &reqwest::Client,
    base: &str,
    search: &str,
    safe_sort: &str,
    slice_limit: usize,
    hf_token: Option<&str>,
) -> Result<Vec<HfModelSummary>, HubError> {
    let mut url =
        format!("{base}/api/models?filter=gguf&sort={safe_sort}&direction=-1&limit={slice_limit}");
    if !search.is_empty() {
        url.push_str("&search=");
        url.push_str(&percent_encode_query(search));
    }
    let mut req = client.get(&url);
    if let Some(token) = hf_token.filter(|t| !t.is_empty()) {
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(HubError::HttpStatus {
            url,
            status: resp.status().as_u16(),
        });
    }
    let raw: Vec<serde_json::Value> = resp.json().await?;
    Ok(raw.iter().filter_map(parse_hf_model_summary).collect())
}

/// Searches Hugging Face GGUF repositories strictly filtered to PolyStrata-compatible families.
pub async fn search_hf_models(
    client: &reqwest::Client,
    query: &str,
    sort: &str,
    limit: usize,
    hf_token: Option<&str>,
) -> Result<Vec<HfModelSummary>, HubError> {
    search_hf_models_with_base(client, DEFAULT_HF_BASE_URL, query, sort, limit, hf_token).await
}

/// Searches Hugging Face GGUF repositories against a configurable base URL, strictly retaining
/// only repositories belonging to PolyStrata-supported model architectures.
pub async fn search_hf_models_with_base(
    client: &reqwest::Client,
    base_url: &str,
    query: &str,
    sort: &str,
    limit: usize,
    hf_token: Option<&str>,
) -> Result<Vec<HfModelSummary>, HubError> {
    let base = base_url.trim_end_matches('/');
    let trimmed = query.trim();
    let safe_sort = match sort {
        "likes" => "likes",
        "lastModified" => "lastModified",
        _ => "downloads",
    };
    let max_out = limit.clamp(1, 60);

    let mut results: Vec<HfModelSummary> = if trimmed.is_empty() && base == DEFAULT_HF_BASE_URL {
        let futs = POLYSTRATA_BROWSE_SEEDS
            .iter()
            .map(|seed| fetch_hf_search_slice(client, base, seed, safe_sort, 8, hf_token));
        let batches = futures_util::future::join_all(futs).await;
        let mut seen = std::collections::HashSet::new();
        let mut merged = Vec::new();
        for item in batches.into_iter().flatten().flatten() {
            if item.polystrata_family.is_some() && seen.insert(item.id.to_ascii_lowercase()) {
                merged.push(item);
            }
        }
        merged
    } else {
        // Over-fetch before strict PolyStrata filtering so keyword queries still fill the page.
        let fetch_limit = limit.max(100);
        fetch_hf_search_slice(client, base, trimmed, safe_sort, fetch_limit, hf_token)
            .await?
            .into_iter()
            .filter(|m| m.polystrata_family.is_some())
            .collect()
    };

    // If the user typed an exact `owner/repo` ID that belongs to a PolyStrata family,
    // ensure it appears at the top even if not in the top search slice.
    let looks_like_exact_repo = !trimmed.contains(char::is_whitespace)
        && trimmed.split('/').count() == 2
        && trimmed.split('/').all(|p| !p.is_empty());
    if looks_like_exact_repo && !results.iter().any(|r| r.id.eq_ignore_ascii_case(trimmed)) {
        let exact_url = format!("{base}/api/models/{trimmed}");
        let mut exact_req = client.get(&exact_url);
        if let Some(token) = hf_token.filter(|t| !t.is_empty()) {
            exact_req = exact_req.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        if let Ok(exact_resp) = exact_req.send().await
            && exact_resp.status().is_success()
            && let Ok(val) = exact_resp.json::<serde_json::Value>().await
            && let Some(summary) = parse_hf_model_summary(&val)
            && summary.polystrata_family.is_some()
        {
            results.insert(0, summary);
        }
    }

    match safe_sort {
        "likes" => {
            results.sort_by(|a, b| b.likes.cmp(&a.likes).then(b.downloads.cmp(&a.downloads)))
        }
        "lastModified" => results.sort_by(|a, b| b.last_modified.cmp(&a.last_modified)),
        _ => results.sort_by(|a, b| b.downloads.cmp(&a.downloads).then(b.likes.cmp(&a.likes))),
    }
    results.truncate(max_out);

    Ok(results)
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
    size: u64,
}

/// Lists all `.gguf` files in a Hugging Face repository revision.
pub async fn fetch_hf_gguf_files(
    client: &reqwest::Client,
    repo_id: &str,
    revision: &str,
    hf_token: Option<&str>,
) -> Result<Vec<HfFileInfo>, HubError> {
    fetch_hf_gguf_files_with_base(client, DEFAULT_HF_BASE_URL, repo_id, revision, hf_token).await
}

/// Lists `.gguf` files against a configurable base URL (used for testing).
pub async fn fetch_hf_gguf_files_with_base(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    hf_token: Option<&str>,
) -> Result<Vec<HfFileInfo>, HubError> {
    let base = base_url.trim_end_matches('/');
    let url = format!("{base}/api/models/{repo_id}/tree/{revision}?recursive=true");
    let mut req = client.get(&url);
    if let Some(token) = hf_token.filter(|t| !t.is_empty()) {
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(HubError::HttpStatus {
            url,
            status: resp.status().as_u16(),
        });
    }
    let entries: Vec<HfTreeEntry> = resp.json().await?;
    let mut files: Vec<HfFileInfo> = entries
        .into_iter()
        .filter(|e| e.entry_type == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .map(|e| {
            let (size_bytes, sha256) = match e.lfs {
                Some(lfs) => (lfs.size, Some(lfs.oid)),
                None => (e.size, None),
            };
            let download_url = format!("{base}/{repo_id}/resolve/{revision}/{}", e.path);
            HfFileInfo {
                path: e.path,
                size_bytes,
                sha256,
                download_url,
            }
        })
        .collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

/// Pre-download compatibility report derived from a remote GGUF Range probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteFitReport {
    pub arch_name: String,
    pub classification: ModelArchitecture,
    pub polystrata_supported: bool,
    pub layer_count: u32,
    pub expert_count: u32,
    pub active_experts: u32,
    pub total_size_mib: u64,
    pub fits_moe_policy: bool,
    pub fits_ram: bool,
    pub advisories: Vec<String>,
}

/// Issues a bounded HTTP Range probe against a remote GGUF file and checks MoE & RAM fit.
pub async fn check_remote_fit(
    client: &reqwest::Client,
    url: &str,
    total_bytes: u64,
    hw: &HardwareProfile,
    hf_token: Option<&str>,
) -> Result<RemoteFitReport, HubError> {
    let end = REMOTE_HEADER_PROBE_BYTES.saturating_sub(1);
    let mut req = client.get(url).header(RANGE, format!("bytes=0-{end}"));
    if let Some(token) = hf_token.filter(|t| !t.is_empty()) {
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
        return Err(HubError::HttpStatus {
            url: url.to_string(),
            status: status.as_u16(),
        });
    }
    let bytes = resp.bytes().await?;
    let header = inspect_gguf_header_slice(&bytes)?;

    let total_size_mib = total_bytes.div_ceil(1024 * 1024);
    let arch_supported = is_polystrata_supported_arch(&header.arch_name);
    let is_moe = header.classification == ModelArchitecture::Moe;
    let polystrata_supported = arch_supported && is_moe;
    let fits_moe_policy = polystrata_supported;
    let fits_ram = total_size_mib <= hw.memory.ram_total_mib.saturating_add(4096);
    let mut advisories = Vec::new();

    if !arch_supported {
        advisories.push(format!(
            "Architecture '{}' is not natively supported by PolyStrata strata-poly.",
            header.arch_name
        ));
    } else if !is_moe {
        advisories.push(format!(
            "Architecture '{}' is a Dense variant (0 routed experts); PolyStrata strata-poly only runs MoE variants.",
            header.arch_name
        ));
    }
    if total_size_mib > hw.memory.ram_available_mib {
        advisories.push(format!(
            "Total model size ({total_size_mib} MiB) exceeds currently free RAM ({} MiB); PolyStrata mmap / bounded cold RAM pool will be used.",
            hw.memory.ram_available_mib
        ));
    }
    if !fits_ram {
        advisories.push(format!(
            "Total model size ({total_size_mib} MiB) exceeds system RAM ({} MiB) by >4 GiB; expect SSD paging.",
            hw.memory.ram_total_mib
        ));
    }

    Ok(RemoteFitReport {
        arch_name: header.arch_name,
        classification: header.classification,
        polystrata_supported,
        layer_count: header.layer_count,
        expert_count: header.expert_count,
        active_experts: header.active_experts,
        total_size_mib,
        fits_moe_policy,
        fits_ram,
        advisories,
    })
}

/// Live progress snapshot reported during resumable downloads.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub resumed_from_bytes: u64,
}

/// Completed download metadata returned after SHA-256 verification and atomic rename.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadResult {
    pub path: PathBuf,
    pub bytes_total: u64,
    pub resumed_from_bytes: u64,
    pub sha256: String,
    pub verified: bool,
}

/// Downloads a remote file to `dest_path` using a sibling `.part` file with HTTP Range resume
/// and full-file SHA-256 verification before renaming into place.
pub async fn download_file_resumable<F>(
    client: &reqwest::Client,
    url: &str,
    dest_path: &Path,
    expected_sha256: Option<&str>,
    hf_token: Option<&str>,
    mut on_progress: F,
) -> Result<DownloadResult, HubError>
where
    F: FnMut(DownloadProgress),
{
    if let Some(parent) = dest_path.parent()
        && !parent.as_os_str().is_empty()
    {
        tokio::fs::create_dir_all(parent).await?;
    }

    let part_path = part_file_path(dest_path);
    let existing_len = match tokio::fs::metadata(&part_path).await {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(HubError::Io(e)),
    };

    let mut req = client.get(url);
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }
    if let Some(token) = hf_token.filter(|t| !t.is_empty()) {
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }

    let resp = req.send().await?;
    let status = resp.status();

    let (mut downloaded_bytes, resumed_from_bytes, total_bytes) =
        if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
            (existing_len, existing_len, Some(existing_len))
        } else if status == StatusCode::PARTIAL_CONTENT && existing_len > 0 {
            let total = resp
                .content_length()
                .map(|rem| existing_len.saturating_add(rem));
            let mut file = tokio::fs::OpenOptions::new()
                .append(true)
                .open(&part_path)
                .await?;
            let mut bytes_written = existing_len;
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let data = chunk?;
                file.write_all(&data).await?;
                bytes_written = bytes_written.saturating_add(data.len() as u64);
                on_progress(DownloadProgress {
                    downloaded_bytes: bytes_written,
                    total_bytes: total,
                    resumed_from_bytes: existing_len,
                });
            }
            file.flush().await?;
            (bytes_written, existing_len, total)
        } else if status == StatusCode::OK {
            let total = resp.content_length();
            let mut file = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await?;
            let mut bytes_written = 0u64;
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let data = chunk?;
                file.write_all(&data).await?;
                bytes_written = bytes_written.saturating_add(data.len() as u64);
                on_progress(DownloadProgress {
                    downloaded_bytes: bytes_written,
                    total_bytes: total,
                    resumed_from_bytes: 0,
                });
            }
            file.flush().await?;
            (bytes_written, 0, total)
        } else {
            return Err(HubError::HttpStatus {
                url: url.to_string(),
                status: status.as_u16(),
            });
        };

    let part_for_hash = part_path.clone();
    let actual_sha256 = tokio::task::spawn_blocking(move || compute_sha256_hex(&part_for_hash))
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))??;

    let verified = if let Some(expected) = expected_sha256 {
        if !actual_sha256.eq_ignore_ascii_case(expected.trim()) {
            return Err(HubError::Sha256Mismatch {
                expected: expected.trim().to_ascii_lowercase(),
                actual: actual_sha256,
            });
        }
        true
    } else {
        false
    };

    if tokio::fs::try_exists(dest_path).await.unwrap_or(false) {
        let _ = tokio::fs::remove_file(dest_path).await;
    }
    tokio::fs::rename(&part_path, dest_path).await?;
    if let Some(t) = total_bytes {
        downloaded_bytes = downloaded_bytes.max(t);
    }

    Ok(DownloadResult {
        path: dest_path.to_path_buf(),
        bytes_total: downloaded_bytes,
        resumed_from_bytes,
        sha256: actual_sha256,
        verified,
    })
}

fn part_file_path(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn compute_sha256_hex(path: &Path) -> Result<String, std::io::Error> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(bytes_to_lower_hex(&hasher.finalize()))
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn percent_encode_query(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() * 3);
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, Response, StatusCode, header};
    use axum::routing::get;
    use std::sync::Arc;
    use yttrium_hw::{CpuTopology, GpuInfo, MemorySnapshot, PcieLink};
    use yttrium_planner::{DraftingMode, KvCacheMode};

    fn sample_hw() -> HardwareProfile {
        HardwareProfile {
            gpu: GpuInfo {
                index: 0,
                name: "NVIDIA GeForce RTX 3070".to_string(),
                compute_major: 8,
                compute_minor: 6,
                vram_total_mib: 8192,
                vram_free_mib: 6000,
                pcie_link: PcieLink {
                    generation: 3,
                    width: 16,
                },
                pcie_max_link: PcieLink {
                    generation: 4,
                    width: 16,
                },
                driver_version: "617.14".to_string(),
            },
            cpu: CpuTopology {
                brand: "Intel Core i7-10700KF".to_string(),
                physical_cores: 8,
                logical_processors: 16,
                p_core_count: 8,
                e_core_count: 0,
                has_avx2: true,
                has_avx512: false,
                physical_core_mask: 0x5555,
            },
            memory: MemorySnapshot {
                ram_total_mib: 32683,
                ram_available_mib: 24576,
                commit_limit_mib: 40000,
                commit_used_mib: 12000,
            },
            measured_ram_bw_gb_s: None,
            measured_pcie_h2d_gb_s: None,
        }
    }

    async fn spawn_range_server(payload: Vec<u8>) -> String {
        let state = Arc::new(payload);
        let app = Router::new()
            .route(
                "/file.bin",
                get(
                    |State(data): State<Arc<Vec<u8>>>, headers: HeaderMap| async move {
                        if let Some(range_val) =
                            headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                            && let Some(spec) = range_val.strip_prefix("bytes=")
                        {
                            let mut parts = spec.split('-');
                            let start = parts
                                .next()
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(0);
                            let end = parts
                                .next()
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(data.len().saturating_sub(1))
                                .min(data.len().saturating_sub(1));
                            if start >= data.len() {
                                return Response::builder()
                                    .status(StatusCode::RANGE_NOT_SATISFIABLE)
                                    .body(Body::empty())
                                    .unwrap();
                            }
                            let slice = data[start..=end].to_vec();
                            return Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header(header::CONTENT_LENGTH, slice.len())
                                .body(Body::from(slice))
                                .unwrap();
                        }
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_LENGTH, data.len())
                            .body(Body::from((*data).clone()))
                            .unwrap()
                    },
                ),
            )
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://127.0.0.1:{}/file.bin", addr.port())
    }

    #[test]
    fn profile_toml_roundtrip() {
        let mut profile = ModelProfile::default_for_model(
            "qwen4-35b-a3b".to_string(),
            "Qwen4 35B A3B".to_string(),
            "models/qwen4.gguf".to_string(),
            98_304,
        );
        profile.kv_mode = KvCacheMode::KvBlockCacheQ8;
        profile.drafting = DraftingMode::Mtp;

        let tmp = std::env::temp_dir().join("yttrium_hub_profile_test.toml");
        save_profile(&tmp, &profile).unwrap();
        let loaded = load_profile(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.id, "qwen4-35b-a3b");
        assert_eq!(loaded.kv_mode, KvCacheMode::KvBlockCacheQ8);
        assert_eq!(loaded.drafting, DraftingMode::Mtp);
    }

    #[tokio::test]
    async fn resumable_download_and_sha256_pass() {
        let payload: Vec<u8> = (0u32..512).map(|i| (i % 251) as u8).collect();
        let expected_sha = bytes_to_lower_hex(&Sha256::digest(&payload));
        let url = spawn_range_server(payload.clone()).await;

        let dir = std::env::temp_dir().join("yttrium_hub_dl_pass");
        let _ = std::fs::create_dir_all(&dir);
        let dest = dir.join("model.gguf");
        let part = part_file_path(&dest);
        let _ = std::fs::remove_file(&dest);
        std::fs::write(&part, &payload[..64]).unwrap();

        let client = reqwest::Client::new();
        let mut saw_progress = false;
        let res = download_file_resumable(&client, &url, &dest, Some(&expected_sha), None, |p| {
            if p.downloaded_bytes > 64 {
                saw_progress = true;
            }
        })
        .await
        .unwrap();

        let saved = std::fs::read(&dest).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(saw_progress);
        assert_eq!(res.resumed_from_bytes, 64);
        assert!(res.verified);
        assert_eq!(res.sha256, expected_sha);
        assert_eq!(saved, payload);
    }

    #[tokio::test]
    async fn download_rejects_sha256_mismatch() {
        let payload = b"yttrium-integrity-test-bytes".to_vec();
        let url = spawn_range_server(payload).await;

        let dir = std::env::temp_dir().join("yttrium_hub_dl_fail");
        let _ = std::fs::create_dir_all(&dir);
        let dest = dir.join("bad.gguf");
        let part = part_file_path(&dest);
        let _ = std::fs::remove_file(&dest);
        let _ = std::fs::remove_file(&part);

        let client = reqwest::Client::new();
        let err = download_file_resumable(
            &client,
            &url,
            &dest,
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
            None,
            |_| {},
        )
        .await
        .unwrap_err();

        let dest_exists = dest.exists();
        let part_exists = part.exists();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(matches!(err, HubError::Sha256Mismatch { .. }));
        assert!(!dest_exists);
        assert!(part_exists);
    }

    #[tokio::test]
    async fn remote_gguf_range_fit_check() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());

        let (k, v) = ("general.architecture", "qwen4exp");
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
        for (k, v) in [
            ("qwen4exp.block_count", 40u32),
            ("qwen4exp.expert_count", 256u32),
        ] {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let url = spawn_range_server(buf).await;
        let client = reqwest::Client::new();
        let report = check_remote_fit(&client, &url, 18 * 1024 * 1024 * 1024, &sample_hw(), None)
            .await
            .unwrap();

        assert_eq!(report.arch_name, "qwen4exp");
        assert!(report.fits_moe_policy);
        assert!(report.fits_ram);
        assert_eq!(report.layer_count, 40);
        assert_eq!(report.expert_count, 256);
    }

    #[tokio::test]
    async fn search_hf_models_filters_strictly_to_polystrata_and_preserves_gated() {
        let mock_json = serde_json::json!([
            {
                "id": "unsloth/Qwen4-35B-A3B-GGUF",
                "downloads": 17052958,
                "likes": 4740,
                "gated": false,
                "pipeline_tag": "image-text-to-text",
                "tags": ["gguf", "imatrix"],
                "lastModified": "2026-12-05T10:00:00.000Z"
            },
            {
                "id": "meta-llama/Llama-3.3-70B-Instruct-GGUF",
                "author": "meta-llama",
                "downloads": 99999999,
                "likes": 15000,
                "gated": false,
                "tags": ["gguf", "llama"]
            },
            {
                "id": "ExampleOrg/Gemma-4-26B-A4B-GGUF",
                "author": "ExampleOrg",
                "downloads": 4200,
                "likes": 120,
                "gated": "auto",
                "tags": ["gguf", "gemma4"]
            },
            {
                "id": "ExampleOrg/Gemma-4-E2B-it-GGUF",
                "author": "ExampleOrg",
                "downloads": 50000,
                "likes": 900,
                "gated": false,
                "tags": ["gguf", "gemma4"]
            },
            {
                "id": "unsloth/DeepSeek-V4.1-Flash-GGUF",
                "author": "unsloth",
                "downloads": 90000,
                "likes": 1500,
                "gated": false,
                "tags": ["gguf"]
            }
        ]);
        let app = Router::new().route(
            "/api/models",
            get(move || {
                let body = mock_json.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let results = search_hf_models_with_base(
            &client,
            &format!("http://127.0.0.1:{}", addr.port()),
            "Qwen4",
            "downloads",
            10,
            None,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].author, "unsloth");
        assert_eq!(results[0].name, "Qwen4-35B-A3B-GGUF");
        assert_eq!(
            results[0].polystrata_family.as_deref(),
            Some("Qwen4 · qwen4exp")
        );
        assert!(!results[0].gated);
        assert_eq!(results[1].author, "ExampleOrg");
        assert_eq!(
            results[1].polystrata_family.as_deref(),
            Some("Gemma 4 MoE · gemma4")
        );
        assert!(results[1].gated);
        assert!(!results.iter().any(|r| r.id.contains("Llama")));
        assert!(!results.iter().any(|r| r.id.contains("E2B")));
        assert!(!results.iter().any(|r| r.id.contains("V4.1")));
    }

    #[test]
    fn match_polystrata_family_recognizes_nemochonk_variants() {
        assert_eq!(
            match_polystrata_family("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", &[]),
            Some("NemoChonk 95B · nemochonk")
        );
        assert_eq!(
            match_polystrata_family("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", &[]),
            Some("NemoChonk 95B · nemochonk")
        );
        assert_eq!(
            match_polystrata_family("antirez/mistral-5-nano-gguf", &[]),
            Some("NemoChonk 95B · nemochonk")
        );
        assert_eq!(
            match_polystrata_family("ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF", &[]),
            Some("NemoChonk · nemochonk")
        );
    }
}
