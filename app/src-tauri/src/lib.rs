mod updater;

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager};
use tokio::sync::Mutex;
use updater::{
    AppUpdateProgress, AppUpdateStatus, check_for_app_update, download_verified_installer,
    launch_installer,
};
use yttrium_gateway::{
    EndpointProtocol, GatewayServers, KeyStore, generate_api_key, normalize_model_override,
};
use yttrium_gguf::{MoeTensorMap, discover_shards, inspect_gguf_file};
use yttrium_hub::{
    DownloadResult, HfFileInfo, HfModelSummary, RemoteFitReport, check_remote_fit,
    download_file_resumable, fetch_hf_gguf_files, load_profile, load_profiles, save_profile,
    search_hf_models,
};
use yttrium_hw::{
    HardwareProfile, init_nvml, probe_gpu, probe_hardware, probe_memory, sample_gpu_dynamic,
};
use yttrium_planner::{ExecutionPlan, ModelProfile, plan_execution};
use yttrium_supervisor::{
    ManagedWorker, PolyStrataRuntime, RuntimeStatus, WorkerConfig, default_app_data_dir,
    default_models_dir, inspect_runtime_status, install_polystrata_runtime,
};
use yttrium_telemetry::{
    CollectorConfig, GatewayCounters, GatewayStats, PlanAllocationSeed, TelemetryHub,
};

struct ActiveRuntime {
    collector: tokio::task::JoinHandle<()>,
    servers: GatewayServers,
    worker: ManagedWorker,
}

#[derive(Default)]
struct AppState {
    runtime: Arc<Mutex<Option<ActiveRuntime>>>,
    startup_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    starting: Arc<AtomicBool>,
}

async fn teardown_runtime(existing: ActiveRuntime) {
    existing.collector.abort();
    // Kill the PolyStrata process tree FIRST so GPU VRAM and RAM release immediately,
    // before shutting down local HTTP/SSE gateways.
    let mut w = existing.worker;
    let _ = tokio::task::spawn_blocking(move || {
        w.stop();
    })
    .await;
    existing.servers.stop().await;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LocalLiveSample {
    vram_total_mib: u64,
    vram_free_mib: u64,
    gpu_temp_c: u32,
    gpu_power_w: f32,
    gpu_clock_mhz: u32,
    gpu_mem_clock_mhz: u32,
    gpu_util_pct: u32,
    gpu_mem_ctrl_util_pct: u32,
    pcie_tx_mb_s: f64,
    pcie_rx_mb_s: f64,
    ram_total_mib: u64,
    ram_available_mib: u64,
    commit_used_mib: u64,
    commit_limit_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LocalModelEntry {
    name: String,
    path: String,
    size_bytes: u64,
    shard_count: usize,
    sibling_mmprojs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HubDownloadProgressEvent {
    file_index: usize,
    file_count: usize,
    file_path: String,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    resumed_from_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineLaunchInfo {
    model_alias: String,
    openai_url: String,
    anthropic_url: String,
    control_url: String,
    plan: ExecutionPlan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AppPathsInfo {
    app_data_dir: String,
    models_dir: String,
    profiles_dir: String,
}

#[tauri::command]
fn get_app_paths() -> AppPathsInfo {
    AppPathsInfo {
        app_data_dir: clean_win_path(&yttrium_app_data_dir()),
        models_dir: clean_win_path(&default_models_dir()),
        profiles_dir: clean_win_path(&user_profiles_dir()),
    }
}

#[tauri::command]
fn check_runtime_status() -> RuntimeStatus {
    inspect_runtime_status()
}

#[tauri::command]
async fn install_runtime(app: tauri::AppHandle) -> Result<RuntimeStatus, String> {
    let target = yttrium_app_data_dir();
    let app_handle = app.clone();
    install_polystrata_runtime(&target, |progress| {
        let _ = app_handle.emit("runtime-setup-progress", progress);
    })
    .await
    .map_err(|e| e.to_string())?;
    Ok(inspect_runtime_status())
}

#[tauri::command]
async fn check_app_update() -> Result<AppUpdateStatus, String> {
    check_for_app_update(env!("CARGO_PKG_VERSION")).await
}

#[tauri::command]
async fn install_app_update(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    let status = check_for_app_update(env!("CARGO_PKG_VERSION")).await?;
    if !status.update_available {
        return Err(format!(
            "Yttrium {} is already up to date.",
            status.current_version
        ));
    }

    let updates_dir = yttrium_app_data_dir().join("updates");
    let app_handle = app.clone();
    let installer_path = download_verified_installer(&status, &updates_dir, |progress| {
        let _ = app_handle.emit("app-update-progress", progress);
    })
    .await?;

    // Cancel any in-flight engine startup and cleanly tear down any running worker
    // so GPU VRAM is freed and nothing locks files before the installer runs.
    if let Some(cancel) = state.startup_cancel.lock().await.as_ref() {
        cancel.store(true, Ordering::SeqCst);
    }
    let existing = state.runtime.lock().await.take();
    if let Some(rt) = existing {
        teardown_runtime(rt).await;
    }

    let _ = app.emit(
        "app-update-progress",
        AppUpdateProgress {
            stage: "launching".to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            detail: "Launching verified installer...".to_string(),
        },
    );

    launch_installer(&installer_path)?;

    let app_for_exit = app.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(450)).await;
        app_for_exit.exit(0);
    });

    Ok(clean_win_path(&installer_path))
}

#[tauri::command]
async fn pick_model_file() -> Option<String> {
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_title("Select PolyStrata GGUF Model (Shard 1)")
        .add_filter("GGUF Model", &["gguf"]);
    let models_dir = default_models_dir();
    if models_dir.is_dir() {
        dialog = dialog.set_directory(&models_dir);
    }
    dialog.pick_file().await.map(|h| clean_win_path(h.path()))
}

#[tauri::command]
async fn pick_directory(initial: Option<String>) -> Option<String> {
    let mut dialog = rfd::AsyncFileDialog::new().set_title("Select Models Folder");
    if let Some(dir) = initial.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            dialog = dialog.set_directory(&p);
        }
    }
    dialog.pick_folder().await.map(|h| clean_win_path(h.path()))
}

#[tauri::command]
fn probe_local_hardware(gpu: Option<u32>) -> Result<HardwareProfile, String> {
    probe_hardware(gpu.unwrap_or(0), false).map_err(|e| e.to_string())
}

#[tauri::command]
fn sample_local_hardware(gpu: Option<u32>) -> Result<LocalLiveSample, String> {
    let idx = gpu.unwrap_or(0);
    let mem = probe_memory().map_err(|e| e.to_string())?;
    let gpu_total = probe_gpu(idx).map(|g| g.vram_total_mib).unwrap_or(0);
    if let Ok(nvml) = init_nvml()
        && let Ok(g) = sample_gpu_dynamic(&nvml, idx)
    {
        return Ok(LocalLiveSample {
            vram_total_mib: gpu_total,
            vram_free_mib: g.vram_free_mib,
            gpu_temp_c: g.temperature_c,
            gpu_power_w: g.power_w,
            gpu_clock_mhz: g.graphics_clock_mhz,
            gpu_mem_clock_mhz: g.memory_clock_mhz,
            gpu_util_pct: g.gpu_util_pct,
            gpu_mem_ctrl_util_pct: g.mem_ctrl_util_pct,
            pcie_tx_mb_s: g.pcie_tx_kb_s as f64 / 1024.0,
            pcie_rx_mb_s: g.pcie_rx_kb_s as f64 / 1024.0,
            ram_total_mib: mem.ram_total_mib,
            ram_available_mib: mem.ram_available_mib,
            commit_used_mib: mem.commit_used_mib,
            commit_limit_mib: mem.commit_limit_mib,
        });
    }
    let hw = probe_hardware(idx, false).map_err(|e| e.to_string())?;
    Ok(LocalLiveSample {
        vram_total_mib: hw.gpu.vram_total_mib,
        vram_free_mib: hw.gpu.vram_free_mib,
        gpu_temp_c: 0,
        gpu_power_w: 0.0,
        gpu_clock_mhz: 0,
        gpu_mem_clock_mhz: 0,
        gpu_util_pct: 0,
        gpu_mem_ctrl_util_pct: 0,
        pcie_tx_mb_s: 0.0,
        pcie_rx_mb_s: 0.0,
        ram_total_mib: mem.ram_total_mib,
        ram_available_mib: mem.ram_available_mib,
        commit_used_mib: mem.commit_used_mib,
        commit_limit_mib: mem.commit_limit_mib,
    })
}

#[tauri::command]
fn list_local_models(extra_dir: Option<String>) -> Vec<LocalModelEntry> {
    let mut candidates = vec![
        default_models_dir(),
        PathBuf::from("models"),
        PathBuf::from("../../models"),
    ];
    if let Some(extra) = extra_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        candidates.insert(0, PathBuf::from(extra));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                candidates.push(dir.join("models"));
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    for root in candidates {
        if !root.is_dir() {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(&root) else {
            continue;
        };
        if seen.insert(canon.clone()) {
            collect_local_models(&canon, &mut found, 0);
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

fn collect_local_models(dir: &Path, out: &mut Vec<LocalModelEntry>, depth: usize) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut ggufs = Vec::new();
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            subdirs.push(p);
        } else if p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            ggufs.push(p);
        }
    }

    let sibling_mmprojs: Vec<String> = ggufs
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("mmproj"))
        })
        .map(|p| clean_win_path(p))
        .collect();

    for p in ggufs {
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if fname.contains("mmproj") || fname.contains("lora") {
            continue;
        }
        // Skip secondary split shards (`-00002-of-`, `-00003-of-`, etc.)
        if let Some(pos) = fname.rfind("-of-")
            && pos >= 5
        {
            let prefix = &fname[..pos];
            if let Some(dash) = prefix.rfind('-') {
                let idx_str = &prefix[dash + 1..];
                if let Ok(idx) = idx_str.parse::<u32>()
                    && idx > 1
                {
                    continue;
                }
            }
        }
        let shards = discover_shards(&p);
        let size_bytes: u64 = shards
            .iter()
            .filter_map(|s| std::fs::metadata(s).ok().map(|m| m.len()))
            .sum();
        let display_name =
            strip_shard_suffix(p.file_stem().and_then(|s| s.to_str()).unwrap_or("model"));
        out.push(LocalModelEntry {
            name: display_name,
            path: clean_win_path(&p),
            size_bytes,
            shard_count: shards.len(),
            sibling_mmprojs: sibling_mmprojs.clone(),
        });
    }

    for sub in subdirs {
        collect_local_models(&sub, out, depth + 1);
    }
}

fn strip_shard_suffix(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("-of-")
        && pos >= 6
        && lower[pos + 4..].chars().all(|c| c.is_ascii_digit())
    {
        let before = &lower[..pos];
        if let Some(dash) = before.rfind('-')
            && !before[dash + 1..].is_empty()
            && before[dash + 1..].chars().all(|c| c.is_ascii_digit())
        {
            return name[..dash].to_string();
        }
    }
    name.to_string()
}

fn clean_win_path(p: &Path) -> String {
    let s = p.display().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn yttrium_app_data_dir() -> PathBuf {
    default_app_data_dir()
}

fn endpoints_keystore_path() -> PathBuf {
    yttrium_app_data_dir().join("yttrium-endpoints.json")
}

fn user_profiles_dir() -> PathBuf {
    yttrium_app_data_dir().join("profiles")
}

fn last_session_path() -> PathBuf {
    yttrium_app_data_dir().join("last-session.toml")
}

fn sanitize_profile_slug(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            slug.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_whitespace() || ch == '.' || ch == '/' || ch == '\\' {
            slug.push('-');
        }
    }
    let cleaned = slug.trim_matches('-').to_string();
    if cleaned.is_empty() {
        "default-profile".to_string()
    } else {
        cleaned
    }
}

#[tauri::command]
fn save_user_profile(mut profile: ModelProfile) -> Result<String, String> {
    let slug = sanitize_profile_slug(&profile.id);
    profile.id = slug.clone();
    let dir = user_profiles_dir();
    let path = dir.join(format!("{slug}.toml"));
    save_profile(&path, &profile).map_err(|e| e.to_string())?;
    let _ = save_profile(&last_session_path(), &profile);
    Ok(clean_win_path(&path))
}

#[tauri::command]
fn list_user_profiles() -> Vec<ModelProfile> {
    let mut out = Vec::new();
    let dir = user_profiles_dir();
    if dir.is_dir() {
        collect_toml_profiles(&dir, &mut out);
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

#[tauri::command]
fn delete_user_profile(id: String) -> Result<(), String> {
    let slug = sanitize_profile_slug(&id);
    let path = user_profiles_dir().join(format!("{slug}.toml"));
    if path.is_file() {
        std::fs::remove_file(&path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn load_last_session() -> Option<ModelProfile> {
    let path = last_session_path();
    if path.is_file() {
        load_profile(&path).ok()
    } else {
        None
    }
}

#[tauri::command]
fn save_last_session(profile: ModelProfile) -> Result<(), String> {
    save_profile(&last_session_path(), &profile).map_err(|e| e.to_string())
}

#[tauri::command]
fn list_saved_profiles() -> Vec<ModelProfile> {
    let mut found = Vec::new();
    let mut candidates = vec![
        user_profiles_dir(),
        PathBuf::from("profiles"),
        PathBuf::from("../../profiles"),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("profiles"));
    }
    for root in candidates {
        if !root.is_dir() {
            continue;
        }
        collect_toml_profiles(&root, &mut found);
        if !found.is_empty() {
            break;
        }
    }
    found
}

fn collect_toml_profiles(dir: &Path, out: &mut Vec<ModelProfile>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_toml_profiles(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("toml")
            && let Ok(profiles) = load_profiles(&path)
        {
            out.extend(profiles);
        }
    }
}

#[tauri::command]
fn inspect_local_model(path: String) -> Result<MoeTensorMap, String> {
    inspect_gguf_file(Path::new(&path)).map_err(|e| e.to_string())
}

#[tauri::command]
fn compute_execution_plan(
    profile: ModelProfile,
    gpu: Option<u32>,
) -> Result<ExecutionPlan, String> {
    let hw = probe_hardware(gpu.unwrap_or(0), false).map_err(|e| e.to_string())?;
    let gguf = inspect_gguf_file(Path::new(&profile.gguf_path)).map_err(|e| e.to_string())?;
    plan_execution(&hw, &gguf, &profile).map_err(|e| e.to_string())
}

#[tauri::command]
async fn hf_search_models(
    query: String,
    sort: Option<String>,
    limit: Option<usize>,
    hf_token: Option<String>,
) -> Result<Vec<HfModelSummary>, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| e.to_string())?;
    search_hf_models(
        &client,
        &query,
        sort.as_deref().unwrap_or("downloads"),
        limit.unwrap_or(24),
        hf_token.as_deref(),
    )
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn hf_list_gguf(
    repo_id: String,
    revision: Option<String>,
    hf_token: Option<String>,
) -> Result<Vec<HfFileInfo>, String> {
    let rev = revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("main");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    fetch_hf_gguf_files(&client, repo_id.trim(), rev, hf_token.as_deref())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn hf_check_fit(
    url: String,
    total_bytes: u64,
    hf_token: Option<String>,
    gpu: Option<u32>,
) -> Result<RemoteFitReport, String> {
    let hw = probe_hardware(gpu.unwrap_or(0), false).map_err(|e| e.to_string())?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    check_remote_fit(&client, &url, total_bytes, &hw, hf_token.as_deref())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn hf_download_files(
    app: tauri::AppHandle,
    files: Vec<HfFileInfo>,
    dest_dir: String,
    hf_token: Option<String>,
) -> Result<Vec<DownloadResult>, String> {
    if files.is_empty() {
        return Err("No files selected for download.".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(7200))
        .build()
        .map_err(|e| e.to_string())?;

    // Mandatory pre-download GGUF v3 header verification: guarantees no model can be
    // downloaded through Yttrium that PolyStrata (`strata-poly`) would refuse at load.
    let primary = files
        .iter()
        .find(|f| {
            let p = f.path.to_ascii_lowercase();
            !p.contains("mmproj") && !p.contains("lora") && !p.contains("mtp")
        })
        .ok_or_else(|| "Selected bundle contains no runnable PolyStrata base GGUF.".to_string())?;
    let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
    let hw = probe_hardware(0, false).map_err(|e| e.to_string())?;
    let fit = check_remote_fit(
        &client,
        &primary.download_url,
        total_bytes,
        &hw,
        hf_token.as_deref(),
    )
    .await
    .map_err(|e| format!("Pre-download PolyStrata GGUF header check failed: {e}"))?;
    if !fit.polystrata_supported {
        let reason = if fit.advisories.is_empty() {
            format!(
                "Architecture '{}' ({:?}) is not supported by PolyStrata strata-poly.",
                fit.arch_name, fit.classification
            )
        } else {
            fit.advisories.join(" ")
        };
        return Err(format!("Download blocked: {reason}"));
    }

    let file_count = files.len();
    let mut results = Vec::with_capacity(file_count);
    let base_dir = PathBuf::from(&dest_dir);

    for (idx, file) in files.into_iter().enumerate() {
        let dest_path = base_dir.join(&file.path);
        let file_path = file.path.clone();
        let app_handle = app.clone();
        let mut last_emit = Instant::now() - Duration::from_secs(1);

        let res = download_file_resumable(
            &client,
            &file.download_url,
            &dest_path,
            file.sha256.as_deref(),
            hf_token.as_deref(),
            |p| {
                let is_done = p.total_bytes.is_some_and(|t| p.downloaded_bytes >= t);
                if is_done || last_emit.elapsed() >= Duration::from_millis(120) {
                    last_emit = Instant::now();
                    let _ = app_handle.emit(
                        "hub-download-progress",
                        HubDownloadProgressEvent {
                            file_index: idx,
                            file_count,
                            file_path: file_path.clone(),
                            downloaded_bytes: p.downloaded_bytes,
                            total_bytes: p.total_bytes,
                            resumed_from_bytes: p.resumed_from_bytes,
                        },
                    );
                }
            },
        )
        .await
        .map_err(|e| e.to_string())?;
        results.push(res);
    }

    Ok(results)
}

#[tauri::command]
async fn start_engine(
    state: tauri::State<'_, AppState>,
    profile: ModelProfile,
    gpu: Option<u32>,
    worker_binary: Option<String>,
) -> Result<EngineLaunchInfo, String> {
    // Cancel any previous in-flight load and stop any existing runtime WITHOUT holding
    // `state.runtime` across the long weight-loading phase.
    {
        let mut cancel_guard = state.startup_cancel.lock().await;
        if let Some(prev_cancel) = cancel_guard.take() {
            prev_cancel.store(true, Ordering::SeqCst);
        }
    }
    let existing = { state.runtime.lock().await.take() };
    if let Some(rt) = existing {
        teardown_runtime(rt).await;
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut cancel_guard = state.startup_cancel.lock().await;
        *cancel_guard = Some(cancel.clone());
    }
    state.starting.store(true, Ordering::SeqCst);

    let launch_res: Result<EngineLaunchInfo, String> = async {
        let gpu_index = gpu.unwrap_or(0);
        let runtime = PolyStrataRuntime::discover(
            worker_binary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(Path::new),
        )
        .map_err(|e| e.to_string())?;
        let model_path = PathBuf::from(&profile.gguf_path);
        if !model_path.is_file() {
            return Err(format!("Model file not found: {}", model_path.display()));
        }

        let hw = probe_hardware(gpu_index, false).map_err(|e| e.to_string())?;
        let gguf = inspect_gguf_file(&model_path).map_err(|e| e.to_string())?;
        let plan = plan_execution(&hw, &gguf, &profile).map_err(|e| e.to_string())?;
        let internal_key = generate_api_key("sk-yt-int-").map_err(|e| e.to_string())?;
        let ks_path = endpoints_keystore_path();
        let alias = strip_shard_suffix(if profile.id.trim().is_empty() {
            &gguf.arch_name
        } else {
            profile.id.trim()
        });
        let ks =
            KeyStore::load_or_create(&ks_path, 8787, 8788, &alias).map_err(|e| e.to_string())?;
        let _ = ks.save();

        let worker_cfg = WorkerConfig {
            runtime,
            model_path,
            model_alias: alias.clone(),
            display_name: profile.name.clone(),
            loopback_port: 8080,
            gpu_index,
            mmproj_path: profile
                .mmproj_path
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from),
            mmproj_cpu_only: profile.mmproj_cpu_only,
            internal_api_key: internal_key.clone(),
            log_path: None,
            plan: plan.clone(),
        };

        let mut worker = ManagedWorker::spawn_cancellable(
            &worker_cfg,
            &gguf,
            Duration::from_secs(180),
            cancel.clone(),
        )
        .await
        .map_err(|e| e.to_string())?;

        if cancel.load(Ordering::SeqCst) {
            worker.stop();
            return Err("Startup cancelled by user".to_string());
        }

        let counters = GatewayCounters::default();
        let alloc_seed = PlanAllocationSeed {
            dense_trunk_mib: plan.vram_breakdown.dense_trunk_mib,
            output_embed_mib: plan.vram_breakdown.output_embed_mib,
            estimated_expert_cache_mib: plan.vram_breakdown.estimated_expert_cache_mib,
            kv_cache_mib: plan.vram_breakdown.kv_cache_mib,
            draft_overhead_mib: plan.vram_breakdown.draft_overhead_mib,
            vram_reserve_mib: plan.vram_reserve_mib,
            ram_cold_experts_mib: plan.ram_cold_experts_mib,
            ram_ple_mib: plan.ram_ple_mib,
            ram_kv_pinned_mib: plan.ram_kv_pinned_mib,
            total_experts: plan.total_experts,
        };
        let plan_json = serde_json::to_value(&plan).ok();
        let telemetry = TelemetryHub::new(1500);
        let collector = telemetry.spawn_collector(CollectorConfig {
            gpu_index,
            vram_total_mib: hw.gpu.vram_total_mib,
            worker_base_url: worker.base_url(),
            worker_api_key: internal_key.clone(),
            context_limit: plan.context_size,
            kv_mode: plan.resolved_kv_mode,
            drafting_mode: plan.resolved_drafting,
            interval_ms: 200,
            gateway_stats: GatewayStats {
                openai_listening: true,
                openai_port: 8787,
                anthropic_listening: true,
                anthropic_port: 8788,
                total_requests: 0,
                active_requests: 0,
            },
            allocation_seed: Some(alloc_seed),
            gateway_counters: Some(counters.clone()),
        });

        let servers = match GatewayServers::start(
            &ks,
            7860,
            worker.base_url(),
            internal_key,
            hw,
            telemetry,
            plan_json,
            counters,
        )
        .await
        {
            Ok(s) => s,
            Err(e) => {
                collector.abort();
                worker.stop();
                return Err(e.to_string());
            }
        };

        if cancel.load(Ordering::SeqCst) {
            teardown_runtime(ActiveRuntime {
                collector,
                servers,
                worker,
            })
            .await;
            return Err("Startup cancelled by user".to_string());
        }

        let prev = {
            let mut guard = state.runtime.lock().await;
            guard.replace(ActiveRuntime {
                collector,
                servers,
                worker,
            })
        };
        if let Some(old) = prev {
            teardown_runtime(old).await;
        }
        let _ = save_profile(&last_session_path(), &profile);

        Ok(EngineLaunchInfo {
            model_alias: alias,
            openai_url: "http://127.0.0.1:8787/v1".to_string(),
            anthropic_url: "http://127.0.0.1:8788".to_string(),
            control_url: "http://127.0.0.1:7860".to_string(),
            plan,
        })
    }
    .await;

    state.starting.store(false, Ordering::SeqCst);
    {
        let mut cancel_guard = state.startup_cancel.lock().await;
        if cancel_guard
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, &cancel))
        {
            *cancel_guard = None;
        }
    }

    launch_res
}

#[tauri::command]
async fn stop_engine(state: tauri::State<'_, AppState>) -> Result<(), String> {
    // 1. Interrupt any in-flight model weight load immediately (never waits on runtime lock).
    {
        let cancel_guard = state.startup_cancel.lock().await;
        if let Some(ref c) = *cancel_guard {
            c.store(true, Ordering::SeqCst);
        }
    }

    // Wait briefly for an in-flight `start_engine` task to terminate its PolyStrata Job Object
    // before returning so VRAM/RAM are already released when the UI transitions back to Idle.
    let deadline = Instant::now() + Duration::from_secs(5);
    while state.starting.load(Ordering::SeqCst) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 2. Stop any active loaded runtime, killing the PolyStrata worker tree FIRST.
    let existing = { state.runtime.lock().await.take() };
    if let Some(rt) = existing {
        teardown_runtime(rt).await;
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
struct EndpointKeys {
    openai_key: String,
    anthropic_key: String,
    openai_base_url: String,
    anthropic_base_url: String,
    require_api_key: bool,
    openai_model_override: Option<String>,
    anthropic_model_override: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct EndpointModelOverrides {
    openai_model_override: Option<String>,
    anthropic_model_override: Option<String>,
    openai_effective_model: String,
    anthropic_effective_model: String,
}

#[derive(Debug, Clone, Serialize)]
struct EndpointTestResult {
    ok: bool,
    status: u16,
    latency_ms: u64,
    reply: String,
    model: Option<String>,
    error: Option<String>,
}

#[tauri::command]
fn get_endpoint_keys() -> Result<EndpointKeys, String> {
    let ks_path = endpoints_keystore_path();
    let ks = KeyStore::load_or_create_preserving_alias(&ks_path, 8787, 8788, "default")
        .map_err(|e| e.to_string())?;
    Ok(EndpointKeys {
        openai_key: ks.openai_key,
        anthropic_key: ks.anthropic_key,
        openai_base_url: format!("http://127.0.0.1:{}/v1", ks.openai_cfg.port),
        anthropic_base_url: format!("http://127.0.0.1:{}", ks.anthropic_cfg.port),
        require_api_key: ks.require_api_key,
        openai_model_override: ks.openai_cfg.model_id_override,
        anthropic_model_override: ks.anthropic_cfg.model_id_override,
    })
}

#[tauri::command]
async fn set_gateway_auth(
    state: tauri::State<'_, AppState>,
    require_api_key: bool,
) -> Result<bool, String> {
    let ks_path = endpoints_keystore_path();
    let mut ks = KeyStore::load_or_create_preserving_alias(&ks_path, 8787, 8788, "default")
        .map_err(|e| e.to_string())?;
    ks.require_api_key = require_api_key;
    ks.save().map_err(|e| e.to_string())?;
    let guard = state.runtime.lock().await;
    if let Some(ref rt) = *guard {
        rt.servers.set_require_api_key(require_api_key);
    }
    Ok(require_api_key)
}

#[tauri::command]
async fn set_endpoint_model_override(
    state: tauri::State<'_, AppState>,
    protocol: String,
    model_id: Option<String>,
) -> Result<EndpointModelOverrides, String> {
    let normalized = normalize_model_override(model_id.as_deref());
    let target = protocol.trim().to_ascii_lowercase();
    let ks_path = endpoints_keystore_path();
    let mut ks = KeyStore::load_or_create_preserving_alias(&ks_path, 8787, 8788, "default")
        .map_err(|e| e.to_string())?;

    let (update_oai, update_ant) = match target.as_str() {
        "openai" => (true, false),
        "anthropic" => (false, true),
        "both" => (true, true),
        other => return Err(format!("Unsupported endpoint protocol: {other}")),
    };

    if update_oai {
        ks.openai_cfg.model_id_override = normalized.clone();
    }
    if update_ant {
        ks.anthropic_cfg.model_id_override = normalized.clone();
    }
    ks.save().map_err(|e| e.to_string())?;

    let (openai_effective_model, anthropic_effective_model) = {
        let guard = state.runtime.lock().await;
        if let Some(ref rt) = *guard {
            if update_oai {
                rt.servers
                    .set_model_id_override(EndpointProtocol::OpenAi, normalized.clone());
            }
            if update_ant {
                rt.servers
                    .set_model_id_override(EndpointProtocol::Anthropic, normalized.clone());
            }
            (
                rt.servers.effective_model_id(EndpointProtocol::OpenAi),
                rt.servers.effective_model_id(EndpointProtocol::Anthropic),
            )
        } else {
            (
                ks.openai_cfg
                    .model_id_override
                    .clone()
                    .unwrap_or_else(|| "—".to_string()),
                ks.anthropic_cfg
                    .model_id_override
                    .clone()
                    .unwrap_or_else(|| "—".to_string()),
            )
        }
    };

    Ok(EndpointModelOverrides {
        openai_model_override: ks.openai_cfg.model_id_override,
        anthropic_model_override: ks.anthropic_cfg.model_id_override,
        openai_effective_model,
        anthropic_effective_model,
    })
}

#[tauri::command]
async fn test_endpoint(
    state: tauri::State<'_, AppState>,
    protocol: String,
) -> Result<EndpointTestResult, String> {
    let ks_path = endpoints_keystore_path();
    let ks = KeyStore::load_or_create_preserving_alias(&ks_path, 8787, 8788, "default")
        .map_err(|e| e.to_string())?;
    let is_anthropic = protocol.eq_ignore_ascii_case("anthropic");
    let proto_enum = if is_anthropic {
        EndpointProtocol::Anthropic
    } else {
        EndpointProtocol::OpenAi
    };
    let request_model = {
        let guard = state.runtime.lock().await;
        if let Some(ref rt) = *guard {
            rt.servers.effective_model_id(proto_enum)
        } else if is_anthropic {
            ks.anthropic_cfg.effective_model_id().to_string()
        } else {
            ks.openai_cfg.effective_model_id().to_string()
        }
    };
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    let resp_res = if is_anthropic {
        let url = format!("http://127.0.0.1:{}/v1/messages", ks.anthropic_cfg.port);
        client
            .post(&url)
            .header("x-api-key", &ks.anthropic_key)
            .header("anthropic-version", "2023-06-01")
            .json(&serde_json::json!({
                "model": request_model,
                "max_tokens": 16,
                "temperature": 0,
                "messages": [{ "role": "user", "content": "Reply with OK only." }]
            }))
            .send()
            .await
    } else {
        let url = format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            ks.openai_cfg.port
        );
        client
            .post(&url)
            .header("authorization", format!("Bearer {}", ks.openai_key))
            .json(&serde_json::json!({
                "model": request_model,
                "max_tokens": 16,
                "temperature": 0,
                "messages": [{ "role": "user", "content": "Reply with OK only." }]
            }))
            .send()
            .await
    };
    let latency_ms = started.elapsed().as_millis() as u64;
    let resp = match resp_res {
        Ok(r) => r,
        Err(e) => {
            return Ok(EndpointTestResult {
                ok: false,
                status: 0,
                latency_ms,
                reply: String::new(),
                model: None,
                error: Some(e.to_string()),
            });
        }
    };
    let status = resp.status().as_u16();
    let ok = resp.status().is_success();
    let text = resp.text().await.unwrap_or_default();
    if !ok {
        return Ok(EndpointTestResult {
            ok: false,
            status,
            latency_ms,
            reply: String::new(),
            model: None,
            error: Some(text.chars().take(240).collect()),
        });
    }
    let parsed = serde_json::from_str::<serde_json::Value>(&text).ok();
    let model = parsed
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(|m| m.as_str())
        .map(str::to_string);
    let reply = parsed
        .as_ref()
        .and_then(|v| {
            if is_anthropic {
                v.get("content")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|b| b.get("text"))
                    .and_then(|t| t.as_str())
                    .map(str::to_string)
            } else {
                v.get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("message"))
                    .and_then(|m| {
                        m.get("content")
                            .and_then(|t| t.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| m.get("reasoning_content").and_then(|t| t.as_str()))
                    })
                    .map(str::to_string)
            }
        })
        .unwrap_or_else(|| "200 OK".to_string());
    Ok(EndpointTestResult {
        ok: true,
        status,
        latency_ms,
        reply: reply.trim().to_string(),
        model,
        error: None,
    })
}

#[tauri::command]
async fn engine_runtime_status(state: tauri::State<'_, AppState>) -> Result<bool, String> {
    let mut guard = state.runtime.lock().await;
    if let Some(ref mut rt) = *guard {
        if rt.worker.is_running() {
            return Ok(true);
        }
        let dead = guard.take();
        if let Some(d) = dead {
            d.collector.abort();
            d.servers.stop().await;
        }
    }
    Ok(false)
}

pub fn run() {
    let app_state = AppState::default();
    let runtime_for_exit = app_state.runtime.clone();
    let cancel_for_exit = app_state.startup_cancel.clone();

    tauri::Builder::default()
        .manage(app_state)
        .setup(|app| {
            let show_item = MenuItem::with_id(app, "show", "Show / Hide Deck", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit Yttrium", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &quit_item])?;

            if let Some(icon) = app.default_window_icon().cloned() {
                TrayIconBuilder::new()
                    .icon(icon)
                    .menu(&menu)
                    .show_menu_on_left_click(false)
                    .on_menu_event(|app, event| match event.id.as_ref() {
                        "show" => {
                            if let Some(win) = app.get_webview_window("main") {
                                if win.is_visible().unwrap_or(false) {
                                    let _ = win.hide();
                                } else {
                                    let _ = win.show();
                                    let _ = win.set_focus();
                                }
                            }
                        }
                        "quit" => {
                            app.exit(0);
                        }
                        _ => {}
                    })
                    .on_tray_icon_event(|tray, event| {
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        } = event
                            && let Some(win) = tray.app_handle().get_webview_window("main")
                        {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    })
                    .build(app)?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_app_paths,
            check_runtime_status,
            install_runtime,
            check_app_update,
            install_app_update,
            pick_model_file,
            pick_directory,
            probe_local_hardware,
            sample_local_hardware,
            list_local_models,
            list_saved_profiles,
            save_user_profile,
            list_user_profiles,
            delete_user_profile,
            load_last_session,
            save_last_session,
            inspect_local_model,
            compute_execution_plan,
            hf_search_models,
            hf_list_gguf,
            hf_check_fit,
            hf_download_files,
            start_engine,
            stop_engine,
            engine_runtime_status,
            get_endpoint_keys,
            set_gateway_auth,
            set_endpoint_model_override,
            test_endpoint
        ])
        .build(tauri::generate_context!())
        .expect("error while building Yttrium Telemetry Deck")
        .run(move |_app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                if let Ok(guard) = cancel_for_exit.try_lock()
                    && let Some(ref c) = *guard
                {
                    c.store(true, Ordering::SeqCst);
                }
                if let Ok(mut guard) = runtime_for_exit.try_lock()
                    && let Some(mut rt) = guard.take()
                {
                    rt.collector.abort();
                    rt.worker.stop();
                }
            }
        });
}
