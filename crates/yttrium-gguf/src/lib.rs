//! Pure-Rust GGUF v3 binary header parser and generalized MoE tensor mapper.
//!
//! Automatically discovers sibling split shards (`*-00001-of-0000N.gguf`) and
//! aggregates exact byte totals per tensor category without hardcoded model names.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION_3: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;

/// Architectures natively supported by `strata-poly` (`engine/src/poly/engine.cpp`).
pub const POLYSTRATA_SUPPORTED_ARCHES: &[&str] = &[
    "qwen35moe",
    "qwen3next",
    "clover_moe",
    "qwen4exp",
    "inkling2",
    "inkling2_loop",
    "kolibri1",
    "flint",
    "lfm2moe",
    "laguna",
    "gemma4",
    "glm5next",
    "glm5-next",
    "deepseek4",
    "nemochonk",
];

/// Returns `true` if `arch_name` (`general.architecture`) is natively supported by `strata-poly`.
pub fn is_polystrata_supported_arch(arch_name: &str) -> bool {
    let lower = arch_name.to_ascii_lowercase();
    POLYSTRATA_SUPPORTED_ARCHES.iter().any(|&a| a == lower)
}

/// Returns `true` if `strata-poly` supports `--kv q8_0` for this architecture.
pub fn supports_q8_kv(arch_name: &str) -> bool {
    matches!(
        arch_name.to_ascii_lowercase().as_str(),
        "qwen35moe"
            | "qwen4exp"
            | "kolibri1"
            | "flint"
            | "lfm2moe"
            | "laguna"
            | "inkling2"
            | "inkling2_loop"
            | "nemochonk"
    )
}

/// Returns `true` if `strata-poly` supports exact RAM `--kv-block-cache` for this architecture.
pub fn supports_kv_block_cache(arch_name: &str) -> bool {
    arch_name.eq_ignore_ascii_case("qwen4exp")
}

/// Returns the optional `arch` hint key recognized by PolyStrata's `serve/server.py`.
///
/// Only `qwen4exp`, `qwen35moe`, and `hy4flash` are read by `server.py`; other
/// architectures omit this key so the server keeps their defaults while `strata-poly`
/// detects `general.architecture` directly from the GGUF header.
pub fn server_arch_key(arch_name: &str) -> Option<&'static str> {
    match arch_name.to_ascii_lowercase().as_str() {
        "qwen4exp" => Some("qwen4exp"),
        "qwen35moe" => Some("qwen35moe"),
        "hy4flash" => Some("hy4flash"),
        _ => None,
    }
}

/// Errors emitted while inspecting a GGUF v3 file.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("invalid GGUF magic header in {0}")]
    InvalidMagic(PathBuf),
    #[error("unsupported GGUF version {0} (expected 3)")]
    UnsupportedVersion(u32),
    #[error("unsupported GGUF metadata value type {0}")]
    UnsupportedValueType(u32),
    #[error("architecture '{0}' is not supported in Yttrium v1.0 (MoE-only)")]
    UnsupportedArchitecture(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// High-level model family classification.
///
/// Yttrium v1.0 targets `Moe` exclusively. `Dense` is reserved for a future
/// release so planner traits remain cleanly extensible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    Moe,
    Dense,
}

/// Single tensor descriptor parsed from a GGUF v3 header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shard_path: PathBuf,
    pub ggml_type: u32,
    pub n_elements: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub layer_index: Option<u32>,
    pub is_routed_expert: bool,
    pub is_shared_expert: bool,
    pub is_ple_table: bool,
    pub is_mtp_head: bool,
    pub is_output_or_embed: bool,
}

/// Lightweight metadata extracted from a partial (e.g. HTTP Range) GGUF v3 header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteGgufHeader {
    pub arch_name: String,
    pub classification: ModelArchitecture,
    pub layer_count: u32,
    pub expert_count: u32,
    pub active_experts: u32,
    pub head_count_kv: u32,
    /// Number of attention layers with non-zero KV heads when `attention.head_count_kv`
    /// is encoded as a per-layer array (e.g. hybrid SSM/attention architectures like `nemochonk`).
    #[serde(default)]
    pub kv_layer_count: Option<u32>,
    pub max_context_length: u32,
    pub tensor_count: u64,
}

/// Parses metadata from the leading bytes of a GGUF v3 file (such as a 4 MiB
/// HTTP Range response).
///
/// If an oversized array (such as a tokenizer vocabulary) runs past the end of
/// `bytes`, parsing stops gracefully once `general.architecture` has already
/// been recovered.
pub fn inspect_gguf_header_slice(bytes: &[u8]) -> Result<RemoteGgufHeader, GgufError> {
    let mut reader = std::io::Cursor::new(bytes);
    let total_len = bytes.len() as u64;

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(PathBuf::from("<remote>")));
    }
    let version = read_u32(&mut reader)?;
    if version != GGUF_VERSION_3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;

    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let key = match read_string_bounded(&mut reader, total_len) {
            Ok(k) => k,
            Err(GgufError::Io(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof
                    && metadata.contains_key("general.architecture") =>
            {
                break;
            }
            Err(e) => return Err(e),
        };
        let kind = match read_u32(&mut reader) {
            Ok(k) => k,
            Err(GgufError::Io(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof
                    && metadata.contains_key("general.architecture") =>
            {
                break;
            }
            Err(e) => return Err(e),
        };
        let keep = key == "general.architecture"
            || key.ends_with(".block_count")
            || key.ends_with(".expert_count")
            || key.ends_with(".expert_used_count")
            || key.ends_with(".attention.head_count_kv")
            || key.ends_with(".context_length");

        match read_meta_value_bounded(&mut reader, kind, keep, total_len) {
            Ok(val) => {
                if keep {
                    metadata.insert(key, val);
                }
            }
            Err(GgufError::Io(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof
                    && metadata.contains_key("general.architecture") =>
            {
                break;
            }
            Err(e) => return Err(e),
        }
    }

    let arch_name = metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let layer_count = meta_u32(&metadata, &arch_name, "block_count").unwrap_or(0);
    let expert_count = meta_u32(&metadata, &arch_name, "expert_count").unwrap_or(0);
    let active_experts = meta_u32(&metadata, &arch_name, "expert_used_count").unwrap_or(0);
    let head_count_kv = meta_u32(&metadata, &arch_name, "attention.head_count_kv").unwrap_or(0);
    let kv_layer_count = metadata
        .get(&format!("{arch_name}.attention.head_count_kv"))
        .and_then(MetaValue::nonzero_array_len);
    let max_context_length = meta_u32(&metadata, &arch_name, "context_length").unwrap_or(0);
    let classification = if expert_count > 0 {
        ModelArchitecture::Moe
    } else {
        ModelArchitecture::Dense
    };

    Ok(RemoteGgufHeader {
        arch_name,
        classification,
        layer_count,
        expert_count,
        active_experts,
        head_count_kv,
        kv_layer_count,
        max_context_length,
        tensor_count,
    })
}

/// Generalized MoE layout extracted from one or more split GGUF v3 shards.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeTensorMap {
    pub primary_path: PathBuf,
    pub shards: Vec<PathBuf>,
    pub arch_name: String,
    pub classification: ModelArchitecture,
    pub layer_count: u32,
    pub expert_count: u32,
    pub active_experts: u32,
    pub head_count_kv: u32,
    /// Number of attention layers with non-zero KV heads when `attention.head_count_kv`
    /// is encoded as a per-layer array (e.g. hybrid SSM/attention architectures like `nemochonk`).
    #[serde(default)]
    pub kv_layer_count: Option<u32>,
    pub key_length: u32,
    pub value_length: u32,
    pub max_context_length: u32,
    pub has_mtp_head: bool,
    pub total_file_bytes: u64,
    pub total_trunk_bytes: u64,
    pub total_shared_expert_bytes: u64,
    pub total_routed_expert_bytes: u64,
    pub total_ple_bytes: u64,
    pub total_mtp_bytes: u64,
    pub total_output_embed_bytes: u64,
    /// Per-layer routed expert byte totals indexed by layer `0..layer_count`.
    pub routed_bytes_per_layer: Vec<u64>,
    /// Total tensor bytes belonging to each transformer block `0..layer_count` (used for Dense `-ngl`).
    #[serde(default)]
    pub layer_bytes_per_layer: Vec<u64>,
    /// True if any MoE layer stores `ffn_gate_exps` and `ffn_up_exps` in different GGML types
    /// (rejected at load by `strata-poly`).
    #[serde(default)]
    pub has_mixed_gate_up_types: bool,
    pub tensors: Vec<TensorEntry>,
}

impl MoeTensorMap {
    /// Returns `(shard_path, byte_offset, byte_len)` strictly for routed expert
    /// tensors on CPU-offloaded layers (`layer_index < cpu_layer_cutoff`).
    ///
    /// Used by `yttrium-supervisor` to pre-warm Windows Standby Cache via
    /// `PrefetchVirtualMemory` without touching GPU layers or cold PLE tables.
    pub fn cpu_expert_ranges(&self, cpu_layer_cutoff: u32) -> Vec<(PathBuf, u64, u64)> {
        self.tensors
            .iter()
            .filter(|t| {
                t.is_routed_expert
                    && !t.is_ple_table
                    && t.layer_index.is_some_and(|idx| idx < cpu_layer_cutoff)
            })
            .map(|t| (t.shard_path.clone(), t.byte_offset, t.byte_len))
            .collect()
    }

    /// Bytes occupied by routed experts placed on the GPU (`layer_index >= cpu_layer_cutoff`).
    pub fn gpu_routed_expert_bytes(&self, cpu_layer_cutoff: u32) -> u64 {
        self.routed_bytes_per_layer
            .iter()
            .enumerate()
            .filter(|(idx, _)| (*idx as u32) >= cpu_layer_cutoff)
            .map(|(_, &bytes)| bytes)
            .sum()
    }

    /// Bytes occupied by routed experts placed on CPU (`layer_index < cpu_layer_cutoff`).
    pub fn cpu_routed_expert_bytes(&self, cpu_layer_cutoff: u32) -> u64 {
        self.routed_bytes_per_layer
            .iter()
            .enumerate()
            .filter(|(idx, _)| (*idx as u32) < cpu_layer_cutoff)
            .map(|(_, &bytes)| bytes)
            .sum()
    }
}

#[derive(Debug, Clone)]
enum MetaValue {
    Uint(u64),
    UintArray(Vec<u64>),
    String(String),
    Other,
}

impl MetaValue {
    fn as_u32(&self) -> Option<u32> {
        match self {
            MetaValue::Uint(v) => u32::try_from(*v).ok(),
            MetaValue::UintArray(arr) => arr
                .iter()
                .copied()
                .max()
                .and_then(|v| u32::try_from(v).ok()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::Uint(v) => Some(*v),
            MetaValue::UintArray(arr) => arr.iter().copied().max(),
            _ => None,
        }
    }

    fn nonzero_array_len(&self) -> Option<u32> {
        match self {
            MetaValue::UintArray(arr) => Some(arr.iter().filter(|&&v| v > 0).count() as u32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Discovers sibling split shards for a `*-00001-of-0000N.gguf` path.
pub fn discover_shards(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return vec![path.to_path_buf()];
    };
    let Some(of_pos) = name.rfind("-of-") else {
        return vec![path.to_path_buf()];
    };
    let after_of = &name[of_pos + 4..];
    let Some(total_str) = after_of.strip_suffix(".gguf") else {
        return vec![path.to_path_buf()];
    };
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return vec![path.to_path_buf()];
    }
    let Ok(total) = total_str.parse::<u32>() else {
        return vec![path.to_path_buf()];
    };
    if total <= 1 {
        return vec![path.to_path_buf()];
    }
    let before_of = &name[..of_pos];
    let Some(dash_pos) = before_of.rfind('-') else {
        return vec![path.to_path_buf()];
    };
    let idx_str = &before_of[dash_pos + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return vec![path.to_path_buf()];
    }
    let width = total_str.len();
    let prefix = &before_of[..dash_pos + 1];
    let parent = path.parent().unwrap_or_else(|| Path::new("."));

    let mut shards = Vec::new();
    for i in 1..=total {
        let candidate = parent.join(format!("{prefix}{i:0width$}-of-{total:0width$}.gguf"));
        if candidate.is_file() {
            shards.push(candidate);
        }
    }
    if shards.is_empty() {
        vec![path.to_path_buf()]
    } else {
        shards
    }
}

/// Inspects a GGUF v3 file (and any sibling split shards) and builds a `MoeTensorMap`.
pub fn inspect_gguf_file(path: &Path) -> Result<MoeTensorMap, GgufError> {
    let shards = discover_shards(path);
    let mut metadata: HashMap<String, MetaValue> = HashMap::new();
    let mut tensors: Vec<TensorEntry> = Vec::new();
    let mut total_file_bytes: u64 = 0;

    for (idx, shard) in shards.iter().enumerate() {
        let shard_len = std::fs::metadata(shard)?.len();
        total_file_bytes += shard_len;
        let (shard_meta, shard_tensors) = parse_single_shard(shard, shard_len)?;
        if idx == 0 {
            metadata = shard_meta;
        } else {
            for (k, v) in shard_meta {
                metadata.entry(k).or_insert(v);
            }
        }
        tensors.extend(shard_tensors);
    }

    let arch_name = metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("unknown")
        .to_string();

    let layer_count = meta_u32(&metadata, &arch_name, "block_count").unwrap_or(0);
    let expert_count = meta_u32(&metadata, &arch_name, "expert_count").unwrap_or(0);
    let active_experts = meta_u32(&metadata, &arch_name, "expert_used_count").unwrap_or(0);
    let head_count_kv = meta_u32(&metadata, &arch_name, "attention.head_count_kv").unwrap_or(0);
    let kv_layer_count = metadata
        .get(&format!("{arch_name}.attention.head_count_kv"))
        .and_then(MetaValue::nonzero_array_len);
    let key_length = meta_u32(&metadata, &arch_name, "attention.key_length")
        .or_else(|| {
            let embd = meta_u32(&metadata, &arch_name, "embedding_length")?;
            let heads = meta_u32(&metadata, &arch_name, "attention.head_count")?;
            embd.checked_div(heads)
        })
        .unwrap_or(128);
    let value_length =
        meta_u32(&metadata, &arch_name, "attention.value_length").unwrap_or(key_length);
    let max_context_length = meta_u32(&metadata, &arch_name, "context_length").unwrap_or(0);

    let mut total_trunk_bytes = 0u64;
    let mut total_shared_expert_bytes = 0u64;
    let mut total_routed_expert_bytes = 0u64;
    let mut total_ple_bytes = 0u64;
    let mut total_mtp_bytes = 0u64;
    let mut total_output_embed_bytes = 0u64;
    let mut has_mtp_head = false;
    let mut max_layer_seen = layer_count;
    let mut routed_bytes_per_layer = vec![0u64; layer_count as usize];
    let mut layer_bytes_per_layer = vec![0u64; layer_count as usize];

    // Identify layers that contain `nextn`/`mtp` tensors so their co-located
    // routed experts (e.g. `blk.40.ffn_*_exps.weight` in qwen4exp) are grouped
    // with the MTP block rather than pre-warmed as regular transformer layers.
    let mut mtp_layers = std::collections::HashSet::new();
    for t in &tensors {
        let lower = t.name.to_ascii_lowercase();
        if (lower.contains(".nextn.") || lower.contains(".mtp."))
            && let Some(l) = parse_layer_index(&lower)
        {
            mtp_layers.insert(l);
        }
    }

    for t in &mut tensors {
        classify_tensor(t, layer_count, &mtp_layers);
        if let Some(l) = t.layer_index
            && (l as usize) < layer_bytes_per_layer.len()
        {
            layer_bytes_per_layer[l as usize] += t.byte_len;
        }
        if t.is_mtp_head {
            has_mtp_head = true;
            total_mtp_bytes += t.byte_len;
        } else if t.is_ple_table {
            total_ple_bytes += t.byte_len;
        } else if t.is_routed_expert {
            total_routed_expert_bytes += t.byte_len;
            if let Some(l) = t.layer_index {
                if l >= layer_count {
                    max_layer_seen = max_layer_seen.max(l + 1);
                } else {
                    routed_bytes_per_layer[l as usize] += t.byte_len;
                }
            }
        } else if t.is_shared_expert {
            total_shared_expert_bytes += t.byte_len;
        } else if t.is_output_or_embed {
            total_output_embed_bytes += t.byte_len;
        } else {
            total_trunk_bytes += t.byte_len;
        }
    }

    let classification = if expert_count > 0 || total_routed_expert_bytes > 0 {
        ModelArchitecture::Moe
    } else {
        ModelArchitecture::Dense
    };

    let effective_layers = if layer_count > 0 {
        layer_count
    } else {
        max_layer_seen
    };

    // Detect mismatched gate/up routed expert GGML types on any layer (`strata-poly` refuses these).
    let tensor_types: HashMap<&str, u32> = tensors
        .iter()
        .map(|t| (t.name.as_str(), t.ggml_type))
        .collect();
    let has_mixed_gate_up_types = tensors.iter().any(|t| {
        t.name.contains(".ffn_gate_exps.")
            && tensor_types
                .get(t.name.replace(".ffn_gate_exps.", ".ffn_up_exps.").as_str())
                .is_some_and(|&up_ty| up_ty != t.ggml_type)
    });

    Ok(MoeTensorMap {
        primary_path: shards[0].clone(),
        shards,
        arch_name,
        classification,
        layer_count: effective_layers,
        expert_count,
        active_experts,
        head_count_kv,
        kv_layer_count,
        key_length,
        value_length,
        max_context_length,
        has_mtp_head,
        total_file_bytes,
        total_trunk_bytes,
        total_shared_expert_bytes,
        total_routed_expert_bytes,
        total_ple_bytes,
        total_mtp_bytes,
        total_output_embed_bytes,
        routed_bytes_per_layer,
        layer_bytes_per_layer,
        has_mixed_gate_up_types,
        tensors,
    })
}

fn meta_u32(map: &HashMap<String, MetaValue>, arch: &str, suffix: &str) -> Option<u32> {
    let key = format!("{arch}.{suffix}");
    map.get(&key).and_then(MetaValue::as_u32)
}

fn parse_layer_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<u32>().ok()
}

fn classify_tensor(
    t: &mut TensorEntry,
    layer_count: u32,
    mtp_layers: &std::collections::HashSet<u32>,
) {
    let lower = t.name.to_ascii_lowercase();
    t.layer_index = parse_layer_index(&lower);

    t.is_ple_table = lower.contains("per_layer") || lower.contains("ple_");
    t.is_mtp_head = lower.contains("mtp")
        || lower.contains("nextn")
        || t.layer_index.is_some_and(|l| mtp_layers.contains(&l))
        || (layer_count > 0 && t.layer_index.is_some_and(|l| l >= layer_count));
    t.is_shared_expert = lower.contains("_shexp") || lower.contains(".shared_expert");
    let is_indexed_expert = [".ffn_gate.", ".ffn_up.", ".ffn_down."].iter().any(|pat| {
        if let Some(pos) = lower.find(pat) {
            let rest = &lower[pos + pat.len()..];
            if let Some(dot) = rest.find('.') {
                return !rest[..dot].is_empty() && rest[..dot].bytes().all(|b| b.is_ascii_digit());
            }
        }
        false
    });
    t.is_routed_expert = !t.is_mtp_head
        && !t.is_ple_table
        && !t.is_shared_expert
        && (lower.contains("_exps.")
            || lower.contains(".exps.")
            || lower.ends_with("_exps.weight")
            || is_indexed_expert);
    t.is_output_or_embed = !t.is_mtp_head
        && !t.is_ple_table
        && (lower == "output.weight"
            || lower == "output_norm.weight"
            || lower == "token_embd.weight");
}

fn parse_single_shard(
    path: &Path,
    shard_len: u64,
) -> Result<(HashMap<String, MetaValue>, Vec<TensorEntry>), GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(path.to_path_buf()));
    }
    let version = read_u32(&mut reader)?;
    if version != GGUF_VERSION_3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;

    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let key = read_string(&mut reader)?;
        let kind = read_u32(&mut reader)?;
        let keep = key == "general.architecture"
            || key == "general.alignment"
            || key.ends_with(".block_count")
            || key.ends_with(".expert_count")
            || key.ends_with(".expert_used_count")
            || key.ends_with(".attention.head_count")
            || key.ends_with(".attention.head_count_kv")
            || key.ends_with(".attention.key_length")
            || key.ends_with(".attention.value_length")
            || key.ends_with(".embedding_length")
            || key.ends_with(".context_length");
        let val = read_meta_value(&mut reader, kind, keep)?;
        if keep {
            metadata.insert(key, val);
        }
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(MetaValue::as_u64)
        .filter(|&a| a > 0)
        .unwrap_or(DEFAULT_ALIGNMENT);

    let mut raw = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        let mut n_elements = 1u64;
        for _ in 0..n_dims {
            n_elements = n_elements.saturating_mul(read_u64(&mut reader)?);
        }
        let ggml_type = read_u32(&mut reader)?;
        let rel_offset = read_u64(&mut reader)?;
        raw.push((rel_offset, name, ggml_type, n_elements));
    }

    let header_end = reader.stream_position()?;
    let data_start = header_end.div_ceil(alignment) * alignment;

    raw.sort_by_key(|(offset, _, _, _)| *offset);

    let mut entries = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let (rel_offset, ref name, ggml_type, n_elements) = raw[i];
        let abs_offset = data_start.saturating_add(rel_offset);
        let next_abs = if i + 1 < raw.len() {
            data_start.saturating_add(raw[i + 1].0)
        } else {
            shard_len
        };
        let byte_len = next_abs.saturating_sub(abs_offset);
        entries.push(TensorEntry {
            name: name.clone(),
            shard_path: path.to_path_buf(),
            ggml_type,
            n_elements,
            byte_offset: abs_offset,
            byte_len,
            layer_index: None,
            is_routed_expert: false,
            is_shared_expert: false,
            is_ple_table: false,
            is_mtp_head: false,
            is_output_or_embed: false,
        });
    }

    Ok((metadata, entries))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_string_bounded<R: Read + Seek>(r: &mut R, total_len: u64) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    let pos = r.stream_position()?;
    if len > total_len.saturating_sub(pos) {
        return Err(GgufError::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "truncated GGUF string",
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_meta_value_bounded<R: Read + Seek>(
    r: &mut R,
    kind: u32,
    keep: bool,
    total_len: u64,
) -> Result<MetaValue, GgufError> {
    let eof = || {
        GgufError::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "truncated GGUF metadata value",
        ))
    };
    if kind == 8 {
        if keep {
            return Ok(MetaValue::String(read_string_bounded(r, total_len)?));
        }
        let len = read_u64(r)?;
        let pos = r.stream_position()?;
        if len > total_len.saturating_sub(pos) {
            return Err(eof());
        }
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(MetaValue::Other);
    }
    if kind == 9 {
        let elem_kind = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(w) = scalar_width(elem_kind) {
            let skip = w.checked_mul(count).ok_or_else(eof)?;
            let pos = r.stream_position()?;
            if skip > total_len.saturating_sub(pos) {
                return Err(eof());
            }
            if keep && count <= 4096 && is_int_scalar(elem_kind) {
                let mut vals = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    vals.push(read_int_as_u64(r, elem_kind)?);
                }
                return Ok(MetaValue::UintArray(vals));
            }
            r.seek(SeekFrom::Current(skip as i64))?;
        } else {
            for _ in 0..count {
                read_meta_value_bounded(r, elem_kind, false, total_len)?;
            }
        }
        return Ok(MetaValue::Other);
    }
    let pos = r.stream_position()?;
    let w = scalar_width(kind).ok_or(GgufError::UnsupportedValueType(kind))?;
    if w > total_len.saturating_sub(pos) {
        return Err(eof());
    }
    if keep {
        return match kind {
            0 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                Ok(MetaValue::Uint(u64::from(b[0])))
            }
            2 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                Ok(MetaValue::Uint(u64::from(u16::from_le_bytes(b))))
            }
            4 => Ok(MetaValue::Uint(u64::from(read_u32(r)?))),
            10 => Ok(MetaValue::Uint(read_u64(r)?)),
            _ => {
                r.seek(SeekFrom::Current(w as i64))?;
                Ok(MetaValue::Other)
            }
        };
    }
    r.seek(SeekFrom::Current(w as i64))?;
    Ok(MetaValue::Other)
}

fn is_int_scalar(kind: u32) -> bool {
    matches!(kind, 0..=5 | 10 | 11)
}

fn read_int_as_u64<R: Read>(r: &mut R, kind: u32) -> Result<u64, GgufError> {
    match kind {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(u64::from(b[0]))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok((b[0] as i8).max(0) as u64)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u64::from(u16::from_le_bytes(b)))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(i16::from_le_bytes(b).max(0) as u64)
        }
        4 => Ok(u64::from(read_u32(r)?)),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(i32::from_le_bytes(b).max(0) as u64)
        }
        10 => read_u64(r),
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(i64::from_le_bytes(b).max(0) as u64)
        }
        _ => Err(GgufError::UnsupportedValueType(kind)),
    }
}

fn scalar_width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1), // uint8, int8, bool
        2 | 3 => Some(2),     // uint16, int16
        4..=6 => Some(4),     // uint32, int32, float32
        10..=12 => Some(8),   // uint64, int64, float64
        _ => None,
    }
}

fn read_meta_value<R: Read + Seek>(
    r: &mut R,
    kind: u32,
    keep: bool,
) -> Result<MetaValue, GgufError> {
    if kind == 8 {
        if keep {
            return Ok(MetaValue::String(read_string(r)?));
        }
        let len = read_u64(r)? as i64;
        r.seek(SeekFrom::Current(len))?;
        return Ok(MetaValue::Other);
    }
    if kind == 9 {
        let elem_kind = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(w) = scalar_width(elem_kind) {
            if keep && count <= 4096 && is_int_scalar(elem_kind) {
                let mut vals = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    vals.push(read_int_as_u64(r, elem_kind)?);
                }
                return Ok(MetaValue::UintArray(vals));
            }
            r.seek(SeekFrom::Current((w.saturating_mul(count)) as i64))?;
        } else {
            for _ in 0..count {
                read_meta_value(r, elem_kind, false)?;
            }
        }
        return Ok(MetaValue::Other);
    }
    if keep {
        return match kind {
            0 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                Ok(MetaValue::Uint(u64::from(b[0])))
            }
            2 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                Ok(MetaValue::Uint(u64::from(u16::from_le_bytes(b))))
            }
            4 => Ok(MetaValue::Uint(u64::from(read_u32(r)?))),
            10 => Ok(MetaValue::Uint(read_u64(r)?)),
            _ => {
                let w = scalar_width(kind).ok_or(GgufError::UnsupportedValueType(kind))?;
                r.seek(SeekFrom::Current(w as i64))?;
                Ok(MetaValue::Other)
            }
        };
    }
    let w = scalar_width(kind).ok_or(GgufError::UnsupportedValueType(kind))?;
    r.seek(SeekFrom::Current(w as i64))?;
    Ok(MetaValue::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_expert_ranges_excludes_gpu_and_ple_tensors() {
        let mut t0 = TensorEntry {
            name: "blk.0.ffn_gate_exps.weight".to_string(),
            shard_path: PathBuf::from("shard1.gguf"),
            ggml_type: 18,
            n_elements: 0,
            byte_offset: 100,
            byte_len: 100,
            layer_index: None,
            is_routed_expert: false,
            is_shared_expert: false,
            is_ple_table: false,
            is_mtp_head: false,
            is_output_or_embed: false,
        };
        let mut t39 = TensorEntry {
            name: "blk.39.ffn_gate_exps.weight".to_string(),
            byte_offset: 200,
            byte_len: 200,
            ..t0.clone()
        };
        let mut ple = TensorEntry {
            name: "ple_table.weight".to_string(),
            byte_offset: 400,
            byte_len: 1000,
            ..t0.clone()
        };
        let empty_mtp = std::collections::HashSet::new();
        classify_tensor(&mut t0, 40, &empty_mtp);
        classify_tensor(&mut t39, 40, &empty_mtp);
        classify_tensor(&mut ple, 40, &empty_mtp);

        let map = MoeTensorMap {
            primary_path: PathBuf::from("shard1.gguf"),
            shards: vec![PathBuf::from("shard1.gguf")],
            arch_name: "qwen4exp".to_string(),
            classification: ModelArchitecture::Moe,
            layer_count: 40,
            expert_count: 256,
            active_experts: 8,
            head_count_kv: 2,
            kv_layer_count: None,
            key_length: 128,
            value_length: 128,
            max_context_length: 262144,
            has_mtp_head: true,
            total_file_bytes: 1400,
            total_trunk_bytes: 0,
            total_shared_expert_bytes: 0,
            total_routed_expert_bytes: 300,
            total_ple_bytes: 1000,
            total_mtp_bytes: 0,
            total_output_embed_bytes: 0,
            routed_bytes_per_layer: vec![],
            layer_bytes_per_layer: vec![],
            has_mixed_gate_up_types: false,
            tensors: vec![t0, t39, ple],
        };
        assert_eq!(
            map.cpu_expert_ranges(39),
            vec![(PathBuf::from("shard1.gguf"), 100, 100)]
        );
    }

    #[test]
    fn parse_minimal_synthetic_gguf_v3() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count

        // kv 1: general.architecture = "qwen4exp"
        let k1 = b"general.architecture";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&8u32.to_le_bytes());
        let v1 = b"qwen4exp";
        buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        buf.extend_from_slice(v1);

        // kv 2: qwen4exp.expert_count = 128
        let k2 = b"qwen4exp.expert_count";
        buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        buf.extend_from_slice(k2);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());

        // tensor 1
        let tn1 = b"blk.0.ffn_gate_exps.weight";
        buf.extend_from_slice(&(tn1.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn1);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // tensor 2
        let tn2 = b"output.weight";
        buf.extend_from_slice(&(tn2.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn2);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());

        // align to 32 + 384 bytes of data
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + 384, 0);

        let tmp = std::env::temp_dir().join("yttrium_test_minimal.gguf");
        std::fs::write(&tmp, &buf).unwrap();
        let map = inspect_gguf_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(map.arch_name, "qwen4exp");
        assert_eq!(map.classification, ModelArchitecture::Moe);
        assert_eq!(map.expert_count, 128);
        assert_eq!(map.total_routed_expert_bytes, 256);
        assert_eq!(map.total_output_embed_bytes, 128);
    }

    #[test]
    fn inspect_header_slice_handles_truncated_trailing_array() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&128u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count

        // kv 1: general.architecture = "qwen4exp"
        let k1 = b"general.architecture";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&8u32.to_le_bytes());
        let v1 = b"qwen4exp";
        buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        buf.extend_from_slice(v1);

        // kv 2: qwen4exp.block_count = 40
        let k2 = b"qwen4exp.block_count";
        buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        buf.extend_from_slice(k2);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());

        // kv 3: qwen4exp.expert_count = 256
        let k3 = b"qwen4exp.expert_count";
        buf.extend_from_slice(&(k3.len() as u64).to_le_bytes());
        buf.extend_from_slice(k3);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());

        // kv 4: tokenizer.ggml.tokens = string array claiming 100000 items (truncated)
        let k4 = b"tokenizer.ggml.tokens";
        buf.extend_from_slice(&(k4.len() as u64).to_le_bytes());
        buf.extend_from_slice(k4);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // string element
        buf.extend_from_slice(&100_000u64.to_le_bytes());
        // partial string entry
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(b"he");

        let header = inspect_gguf_header_slice(&buf).unwrap();
        assert_eq!(header.arch_name, "qwen4exp");
        assert_eq!(header.classification, ModelArchitecture::Moe);
        assert_eq!(header.layer_count, 40);
        assert_eq!(header.expert_count, 256);
        assert_eq!(header.tensor_count, 128);
    }

    #[test]
    fn parse_nemochonk_array_head_count_kv_and_ungated_experts() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&5u64.to_le_bytes()); // kv_count

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        // kv 1: general.architecture = "nemochonk"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "nemochonk");

        // kv 2: nemochonk.block_count = 40
        push_str(&mut buf, "nemochonk.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());

        // kv 3: nemochonk.expert_count = 512
        push_str(&mut buf, "nemochonk.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&512u32.to_le_bytes());

        // kv 4: nemochonk.expert_used_count = 10
        push_str(&mut buf, "nemochonk.expert_used_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());

        // kv 5: nemochonk.attention.head_count_kv = [0,0,0,0,1,...] (40 ints: 32 GDP, 8 attn)
        push_str(&mut buf, "nemochonk.attention.head_count_kv");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&4u32.to_le_bytes()); // uint32
        buf.extend_from_slice(&40u64.to_le_bytes());
        for i in 0..40 {
            let v: u32 = if (i + 1) % 5 == 0 { 1 } else { 0 };
            buf.extend_from_slice(&v.to_le_bytes());
        }

        // tensor 1: ungated routed expert (no ffn_gate_exps in NemoChonk)
        push_str(&mut buf, "blk.4.ffn_up_exps.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // tensor 2: shared expert
        push_str(&mut buf, "blk.4.ffn_up_shexp.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + 384, 0);

        let header = inspect_gguf_header_slice(&buf).unwrap();
        assert_eq!(header.arch_name, "nemochonk");
        assert_eq!(header.classification, ModelArchitecture::Moe);
        assert_eq!(header.layer_count, 40);
        assert_eq!(header.expert_count, 512);
        assert_eq!(header.active_experts, 10);
        assert_eq!(header.head_count_kv, 1);
        assert_eq!(header.kv_layer_count, Some(8));
        assert!(is_polystrata_supported_arch(&header.arch_name));
        assert!(supports_q8_kv(&header.arch_name));
        assert!(!supports_kv_block_cache(&header.arch_name));
        assert_eq!(server_arch_key(&header.arch_name), None);

        let tmp = std::env::temp_dir().join("yttrium_test_nemochonk.gguf");
        std::fs::write(&tmp, &buf).unwrap();
        let map = inspect_gguf_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(map.arch_name, "nemochonk");
        assert_eq!(map.head_count_kv, 1);
        assert_eq!(map.kv_layer_count, Some(8));
        assert_eq!(map.total_routed_expert_bytes, 256);
        assert_eq!(map.total_shared_expert_bytes, 128);
        assert!(!map.has_mixed_gate_up_types);
    }
}
