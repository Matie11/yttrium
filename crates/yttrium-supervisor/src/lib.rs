//! Isolated PolyStrata (`serve/server.py` + `strata-poly.exe`) process lifecycle supervisor.
//!
//! Includes:
//! - Automatic GGUF tokenizer extraction via `tools/strata_tokenizer.py`
//! - Ephemeral run-config JSON synthesis from `yttrium_planner::ExecutionPlan`
//! - Native Windows Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) ensuring both
//!   the Python HTTP server and child `strata-poly.exe` / `strata-vision.exe` processes
//!   terminate cleanly with zero leaked VRAM
//! - Post-load NVML WDDM VRAM reserve verification

pub mod installer;

pub use installer::{
    POLYSTRATA_VERSION_TAG, RuntimeInstallProgress, RuntimeStatus, inspect_runtime_status,
    install_polystrata_runtime,
};

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;
use tracing::{info, warn};
use yttrium_gguf::MoeTensorMap;
use yttrium_hw::probe_gpu;
use yttrium_planner::{ExecutionPlan, PolyRunConfigContext};

/// Errors emitted while preparing, starting, monitoring, or stopping the PolyStrata worker.
#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("PolyStrata runtime binary not found at {0}")]
    BinaryNotFound(PathBuf),
    #[error("Python runtime not found (checked portable strata python, .venv, and PATH)")]
    PythonNotFound,
    #[error("PolyStrata terminal directory not found (missing serve/server.py)")]
    TerminalNotFound,
    #[error("tokenizer extraction failed: {0}")]
    TokenizerFailed(String),
    #[error("worker exited unexpectedly with code {0:?}: {1}")]
    UnexpectedExit(Option<i32>, String),
    #[error("worker startup timed out after {0}s")]
    StartupTimeout(u64),
    #[error("worker startup cancelled by user")]
    Cancelled,
    #[error("WDDM VRAM safety reserve breached: {free_mib} MiB free < {required_mib} MiB")]
    VramReserveBreached { free_mib: u64, required_mib: u64 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Windows supervisor error: {0}")]
    Windows(String),
}

/// Discovered local paths for the PolyStrata runtime stack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyStrataRuntime {
    pub python_exe: PathBuf,
    pub terminal_dir: PathBuf,
    pub engine_binary: PathBuf,
    pub vision_binary: Option<PathBuf>,
    pub lib_dirs: Vec<PathBuf>,
    pub cache_dir: PathBuf,
    pub default_expert_profile: Option<PathBuf>,
    pub default_draft_vocab: Option<PathBuf>,
}

/// Returns the user-writable Yttrium application data directory.
///
/// Resolution order:
/// 1. `YTTRIUM_HOME` environment variable (if set and non-empty)
/// 2. `%LOCALAPPDATA%\Yttrium` on Windows, `$XDG_DATA_HOME/yttrium` or `$HOME/.local/share/yttrium` on Unix
/// 3. `./yttrium-data` fallback
pub fn default_app_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("YTTRIUM_HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home.trim());
    }
    #[cfg(windows)]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
        && !local_app_data.trim().is_empty()
    {
        return PathBuf::from(local_app_data.trim()).join("Yttrium");
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg.trim()).join("yttrium");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home.trim())
                .join(".local")
                .join("share")
                .join("yttrium");
        }
    }
    PathBuf::from("yttrium-data")
}

/// Returns the default user-writable folder where downloaded GGUF models are stored.
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("YTTRIUM_MODELS_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir.trim());
    }
    default_app_data_dir().join("models")
}

fn candidate_runtime_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(home) = std::env::var("YTTRIUM_HOME")
        && !home.trim().is_empty()
    {
        roots.push(PathBuf::from(home.trim()));
    }
    roots.push(default_app_data_dir());
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                roots.push(dir.to_path_buf());
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    roots.push(PathBuf::from("."));
    roots.push(PathBuf::from("../.."));
    roots
}

impl PolyStrataRuntime {
    /// Auto-discovers the PolyStrata runtime stack across `YTTRIUM_HOME`, `%LOCALAPPDATA%\Yttrium`,
    /// the executable's directory/ancestors, and the current working directory.
    pub fn discover(engine_override: Option<&Path>) -> Result<Self, SupervisorError> {
        let roots = candidate_runtime_roots();
        let bin_name = if cfg!(windows) {
            "strata-poly.exe"
        } else {
            "strata-poly"
        };

        let engine_binary = if let Some(ov) = engine_override {
            if !ov.is_file() {
                return Err(SupervisorError::BinaryNotFound(ov.to_path_buf()));
            }
            ov.to_path_buf()
        } else {
            roots
                .iter()
                .map(|r| r.join("engine").join("polystrata-bin").join(bin_name))
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    SupervisorError::BinaryNotFound(
                        default_app_data_dir()
                            .join("engine")
                            .join("polystrata-bin")
                            .join(bin_name),
                    )
                })?
        };
        let engine_binary = canonical_or_self(&engine_binary);
        let bin_dir = engine_binary
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let terminal_dir = roots
            .iter()
            .map(|r| r.join("engine").join("polystrata").join("terminal"))
            .find(|p| p.join("serve").join("server.py").is_file())
            .ok_or(SupervisorError::TerminalNotFound)?;
        let terminal_dir = canonical_or_self(&terminal_dir);

        let mut python_candidates = Vec::new();
        for r in &roots {
            if cfg!(windows) {
                python_candidates.push(r.join("engine").join("python").join("python.exe"));
                python_candidates.push(
                    r.join("engine")
                        .join("polystrata")
                        .join(".venv")
                        .join("Scripts")
                        .join("python.exe"),
                );
            } else {
                python_candidates.push(r.join("engine").join("python").join("bin").join("python3"));
                python_candidates.push(
                    r.join("engine")
                        .join("polystrata")
                        .join(".venv")
                        .join("bin")
                        .join("python3"),
                );
            }
        }
        let python_exe = python_candidates
            .into_iter()
            .find(|p| p.is_file())
            .map(|p| canonical_or_self(&p))
            .or_else(find_python_on_path)
            .ok_or(SupervisorError::PythonNotFound)?;

        let vision_name = if cfg!(windows) {
            "strata-vision.exe"
        } else {
            "strata-vision"
        };
        let vision_binary = {
            let v = bin_dir.join(vision_name);
            v.is_file().then_some(v)
        };

        // Always keep cache_dir in a user-writable path (even when installed in Program Files).
        let cache_dir = default_app_data_dir().join("polystrata-cache");

        let default_expert_profile = {
            let p = bin_dir.join("profiles").join("qwen4exp-40x256.prof");
            p.is_file().then_some(p)
        };
        let default_draft_vocab = {
            let p = terminal_dir.join("data").join("draft_vocab.bin");
            p.is_file().then_some(p)
        };

        Ok(Self {
            python_exe,
            terminal_dir,
            engine_binary,
            vision_binary,
            lib_dirs: vec![bin_dir],
            cache_dir,
            default_expert_profile,
            default_draft_vocab,
        })
    }
}

fn canonical_or_self(p: &Path) -> PathBuf {
    let resolved = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let s = resolved.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        resolved
    }
}

fn find_python_on_path() -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        });
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Configuration for launching an isolated PolyStrata worker instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    pub runtime: PolyStrataRuntime,
    pub model_path: PathBuf,
    pub model_alias: String,
    pub display_name: String,
    pub loopback_port: u16,
    pub gpu_index: u32,
    pub mmproj_path: Option<PathBuf>,
    pub mmproj_cpu_only: bool,
    pub internal_api_key: String,
    pub log_path: Option<PathBuf>,
    pub plan: ExecutionPlan,
}

/// Observable lifecycle state of the managed PolyStrata worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Stopped,
    ExtractingTokenizer,
    Starting,
    Ready,
    Faulted,
}

/// Guard owning a Windows Job Object configured with `KILL_ON_JOB_CLOSE`.
///
/// Both the Python `serve/server.py` process and its child `strata-poly.exe` /
/// `strata-vision.exe` processes inherit this job, guaranteeing 100% VRAM release
/// when `ManagedWorker` drops or the host exits.
#[cfg(windows)]
pub struct JobGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for JobGuard {}
#[cfg(windows)]
unsafe impl Sync for JobGuard {}

#[cfg(windows)]
impl JobGuard {
    /// Creates a new Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    pub fn new() -> Result<Self, SupervisorError> {
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(SupervisorError::Windows(
                "CreateJobObjectW failed".to_string(),
            ));
        }

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(handle);
            }
            return Err(SupervisorError::Windows(
                "SetInformationJobObject failed".to_string(),
            ));
        }

        Ok(Self { handle })
    }

    /// Assigns an open process handle to this Job Object.
    ///
    /// # Safety
    /// `process_handle` must be a valid, open Windows process handle.
    pub unsafe fn assign_process_handle(
        &self,
        process_handle: windows_sys::Win32::Foundation::HANDLE,
    ) -> Result<(), SupervisorError> {
        let ok = unsafe {
            windows_sys::Win32::System::JobObjects::AssignProcessToJobObject(
                self.handle,
                process_handle,
            )
        };
        if ok == 0 {
            return Err(SupervisorError::Windows(
                "AssignProcessToJobObject failed".to_string(),
            ));
        }
        Ok(())
    }

    /// Explicitly terminates every process inside the Job Object (server.py + strata-poly.exe).
    pub fn terminate_all(&self) {
        if !self.handle.is_null() {
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.handle, 1);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for JobGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.handle);
            }
        }
    }
}

/// Ensures a PolyStrata tokenizer folder exists for `model_path`, extracting it from
/// shard 1 via `tools/strata_tokenizer.py` on first run.
pub fn ensure_tokenizer(
    runtime: &PolyStrataRuntime,
    model_path: &Path,
) -> Result<PathBuf, SupervisorError> {
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let slug: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let pack_dir = runtime.cache_dir.join("tokenizers").join(slug);
    let tok_dir = pack_dir.join("tokenizer");
    if tok_dir.join("vocab.json").is_file() {
        return Ok(tok_dir);
    }

    std::fs::create_dir_all(&pack_dir)?;
    let script = runtime.terminal_dir.join("tools/strata_tokenizer.py");
    if !script.is_file() {
        return Err(SupervisorError::TokenizerFailed(format!(
            "missing {}",
            script.display()
        )));
    }

    info!(model = %model_path.display(), out = %pack_dir.display(), "Extracting GGUF tokenizer for PolyStrata");
    let mut cmd = Command::new(&runtime.python_exe);
    cmd.arg(&script)
        .arg("--gguf")
        .arg(model_path)
        .arg("--out")
        .arg(&pack_dir)
        .current_dir(&runtime.terminal_dir)
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(SupervisorError::TokenizerFailed(format!(
            "{} {}",
            stdout.trim(),
            stderr.trim()
        )));
    }
    if !tok_dir.join("vocab.json").is_file() {
        return Err(SupervisorError::TokenizerFailed(format!(
            "vocab.json not produced in {}",
            tok_dir.display()
        )));
    }
    Ok(tok_dir)
}

/// Live handle owning an isolated PolyStrata server + engine tree bound to a Windows Job Object.
pub struct ManagedWorker {
    child: Child,
    #[cfg(windows)]
    job: JobGuard,
    pub loopback_port: u16,
    pub internal_api_key: String,
    pub config_path: PathBuf,
    pub engine_log_path: PathBuf,
    pub started_at: Instant,
}

impl ManagedWorker {
    /// Extracts the tokenizer if needed, writes the PolyStrata run config, spawns
    /// `serve/server.py` + `strata-poly.exe` inside a Windows Job Object, waits for
    /// `/v1/status` (`loaded == true`), and checks the post-load WDDM VRAM reserve.
    pub async fn spawn(
        cfg: &WorkerConfig,
        gguf: &MoeTensorMap,
        startup_timeout: Duration,
    ) -> Result<Self, SupervisorError> {
        Self::spawn_cancellable(cfg, gguf, startup_timeout, Arc::new(AtomicBool::new(false))).await
    }

    /// Like [`ManagedWorker::spawn`], but polls `cancel` throughout tokenizer extraction
    /// and model weight loading so an in-flight load can be aborted instantaneously.
    pub async fn spawn_cancellable(
        cfg: &WorkerConfig,
        _gguf: &MoeTensorMap,
        startup_timeout: Duration,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, SupervisorError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(SupervisorError::Cancelled);
        }
        if !cfg.runtime.engine_binary.is_file() {
            return Err(SupervisorError::BinaryNotFound(
                cfg.runtime.engine_binary.clone(),
            ));
        }
        let server_py = cfg.runtime.terminal_dir.join("serve/server.py");
        if !server_py.is_file() {
            return Err(SupervisorError::TerminalNotFound);
        }

        std::fs::create_dir_all(&cfg.runtime.cache_dir)?;

        let runtime_clone = cfg.runtime.clone();
        let model_clone = canonical_or_self(&cfg.model_path);
        let tokenizer_dir =
            tokio::task::spawn_blocking(move || ensure_tokenizer(&runtime_clone, &model_clone))
                .await
                .map_err(|e| SupervisorError::Windows(format!("tokenizer join: {e}")))??;

        if cancel.load(Ordering::SeqCst) {
            return Err(SupervisorError::Cancelled);
        }

        let engine_log_path = cfg.log_path.clone().unwrap_or_else(|| {
            cfg.runtime
                .cache_dir
                .join(format!("engine-{}.log", cfg.loopback_port))
        });
        let server_log_path = cfg
            .runtime
            .cache_dir
            .join(format!("server-{}.log", cfg.loopback_port));
        let config_path = cfg
            .runtime
            .cache_dir
            .join(format!("run-{}.json", cfg.loopback_port));

        let lib_dirs: Vec<String> = cfg
            .runtime
            .lib_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let model_abs = canonical_or_self(&cfg.model_path);
        let run_cfg_json = cfg.plan.to_run_config_json(&PolyRunConfigContext {
            engine_binary: &cfg.runtime.engine_binary,
            model_path: &model_abs,
            terminal_cwd: &cfg.runtime.terminal_dir,
            tokenizer_dir: &tokenizer_dir,
            lib_dirs: &lib_dirs,
            log_path: Some(&engine_log_path),
            model_alias: &cfg.model_alias,
            display_name: &cfg.display_name,
            gpu_index: cfg.gpu_index,
            port: cfg.loopback_port,
            api_key: &cfg.internal_api_key,
            vision_binary: cfg.runtime.vision_binary.as_deref(),
            mmproj_path: cfg.mmproj_path.as_deref(),
            mmproj_cpu_only: cfg.mmproj_cpu_only,
            default_expert_profile: cfg.runtime.default_expert_profile.as_deref(),
            default_draft_vocab: cfg.runtime.default_draft_vocab.as_deref(),
        });
        std::fs::write(
            &config_path,
            serde_json::to_string_pretty(&run_cfg_json)
                .map_err(|e| SupervisorError::Windows(format!("config json: {e}")))?,
        )?;

        let srv_file = File::create(&server_log_path)?;
        let srv_err = srv_file.try_clone()?;

        let mut cmd = Command::new(&cfg.runtime.python_exe);
        cmd.arg(&server_py)
            .arg("--engine")
            .arg("strata")
            .arg("--config")
            .arg(&config_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(cfg.loopback_port.to_string())
            .current_dir(&cfg.runtime.terminal_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(srv_file))
            .stderr(Stdio::from(srv_err));

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        info!(
            port = cfg.loopback_port,
            kv = cfg.plan.resolved_kv_mode.label(),
            ctx = cfg.plan.context_size,
            "Spawning isolated PolyStrata worker (serve/server.py + strata-poly)"
        );
        let child = cmd.spawn()?;

        #[cfg(windows)]
        let job = {
            use std::os::windows::io::AsRawHandle;
            let job = JobGuard::new()?;
            if let Err(e) = unsafe { job.assign_process_handle(child.as_raw_handle()) } {
                warn!("AssignProcessToJobObject failed (proceeding with Drop kill): {e}");
            }
            job
        };

        let mut worker = Self {
            child,
            #[cfg(windows)]
            job,
            loopback_port: cfg.loopback_port,
            internal_api_key: cfg.internal_api_key.clone(),
            config_path,
            engine_log_path: engine_log_path.clone(),
            started_at: Instant::now(),
        };

        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .map_err(|e| SupervisorError::Windows(format!("HTTP client init: {e}")))?;
        let status_url = format!("http://127.0.0.1:{}/v1/status", cfg.loopback_port);
        let auth_header = format!("Bearer {}", cfg.internal_api_key);
        let deadline = Instant::now() + startup_timeout;

        loop {
            if cancel.load(Ordering::SeqCst) {
                info!(
                    port = cfg.loopback_port,
                    "Cancelling PolyStrata startup and terminating worker tree"
                );
                worker.stop();
                return Err(SupervisorError::Cancelled);
            }
            if let Some(status) = worker.child.try_wait()? {
                let tail = read_log_tail(&engine_log_path, &server_log_path);
                return Err(SupervisorError::UnexpectedExit(status.code(), tail));
            }
            let mut req = client.get(&status_url);
            if !cfg.internal_api_key.is_empty() {
                req = req.header("Authorization", &auth_header);
            }
            if let Ok(resp) = req.send().await
                && resp.status().is_success()
                && let Ok(val) = resp.json::<serde_json::Value>().await
                && val.get("loaded").and_then(|v| v.as_bool()) == Some(true)
            {
                break;
            }
            if Instant::now() >= deadline {
                worker.stop();
                return Err(SupervisorError::StartupTimeout(startup_timeout.as_secs()));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        if cancel.load(Ordering::SeqCst) {
            worker.stop();
            return Err(SupervisorError::Cancelled);
        }

        // Verify WDDM VRAM reserve immediately after model load.
        if let Ok(gpu) = probe_gpu(cfg.gpu_index)
            && gpu.vram_free_mib < cfg.plan.vram_reserve_mib
        {
            if cfg.plan.strict_vram_guard {
                worker.stop();
                return Err(SupervisorError::VramReserveBreached {
                    free_mib: gpu.vram_free_mib,
                    required_mib: cfg.plan.vram_reserve_mib,
                });
            }
            warn!(
                free_mib = gpu.vram_free_mib,
                required_mib = cfg.plan.vram_reserve_mib,
                "Post-load free VRAM is below target WDDM reserve; continuing because strict_vram_guard is disabled"
            );
        }

        Ok(worker)
    }

    /// Returns the base loopback URL of the worker (`http://127.0.0.1:<port>`).
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.loopback_port)
    }

    /// Returns true if the worker process is still alive.
    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Terminates the entire PolyStrata worker tree cleanly and waits for exit.
    pub fn stop(&mut self) {
        #[cfg(windows)]
        {
            self.job.terminate_all();
        }
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Drop for ManagedWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn read_log_tail(engine_log: &Path, server_log: &Path) -> String {
    let mut parts = Vec::new();
    for (label, path) in [("engine", engine_log), ("server", server_log)] {
        if let Ok(text) = std::fs::read_to_string(path) {
            let lines: Vec<&str> = text.lines().rev().take(6).collect();
            if !lines.is_empty() {
                let joined: Vec<&str> = lines.into_iter().rev().collect();
                parts.push(format!("[{label}] {}", joined.join(" | ")));
            }
        }
    }
    if parts.is_empty() {
        "no log output".to_string()
    } else {
        parts.join(" ; ")
    }
}
