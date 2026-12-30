//! Built-in, zero-admin PolyStrata runtime bootstrapper for end users.
//!
//! Downloads and installs the pinned PolyStrata `v0.2.20-poly.19` terminal server,
//! `strata-poly` CUDA 13 binary, official NVIDIA CUDA 13 runtime DLL wheels, and a
//! self-contained portable CPython 3.12 runtime under the user's app data directory
//! (never requiring Git, admin privileges, or global Python installs).

use crate::{PolyStrataRuntime, SupervisorError, default_app_data_dir};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

/// Pinned PolyStrata release tag installed by Yttrium.
pub const POLYSTRATA_VERSION_TAG: &str = "v0.2.20-poly.19";
/// GitHub archive containing PolyStrata's `terminal/` server, tokenizer extractor, and draft vocab.
pub const POLYSTRATA_SOURCE_ZIP_URL: &str =
    "https://github.com/simplexai-labs/PolyStrata/archive/refs/tags/v0.2.20-poly.19.zip";
/// Pinned Windows x64 CUDA 13 binary archive (`strata-poly.exe`, `strata-vision.exe`, profiles).
pub const STRATA_POLY_WIN_ZIP_URL: &str = "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.19/strata-poly-windows-x64-48f533fef5ea3daa.zip";
/// Official PyPI wheel supplying `cublas64_13.dll` and `cublasLt64_13.dll`.
pub const CUDA_CUBLAS_WIN_WHL_URL: &str = "https://files.pythonhosted.org/packages/f3/91/bda39230b7a4c102bb724c21b50823efc63544490a885fea0b604911c0ab/nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl";
/// Official PyPI wheel supplying `cudart64_13.dll`.
pub const CUDA_RUNTIME_WIN_WHL_URL: &str = "https://files.pythonhosted.org/packages/b7/94/6b867483bec07da24ffa32736c79fabb94ef3a7af4d787a9d4a974868576/nvidia_cuda_runtime-13.0.96-py3-none-win_amd64.whl";
/// Portable CPython 3.12.16 Windows x64 standalone runtime (`python-build-standalone`, includes pip).
pub const PORTABLE_PYTHON_WIN_TAR_GZ_URL: &str = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz";

const REQUIRED_CUDA_DLLS: &[&str] = &["cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"];
const POLYSTRATA_VERSION_MARKER: &str = ".yttrium-polystrata-version";

/// Health snapshot of the local PolyStrata runtime stack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub ready: bool,
    pub polystrata_version: String,
    #[serde(default)]
    pub installed_version: Option<String>,
    #[serde(default)]
    pub update_available: bool,
    pub install_root: String,
    pub engine_binary: Option<String>,
    pub terminal_dir: Option<String>,
    pub python_exe: Option<String>,
    pub cuda_dlls_ready: bool,
    pub missing: Vec<String>,
}

/// Live progress update emitted during 1-click PolyStrata runtime setup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInstallProgress {
    pub step_index: usize,
    pub step_count: usize,
    pub step_label: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub detail: String,
}

fn read_version_marker(dir: &Path) -> Option<String> {
    fs::read_to_string(dir.join(POLYSTRATA_VERSION_MARKER))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Checks whether the PolyStrata engine, terminal server, CUDA 13 DLLs, and Python runtime are ready.
pub fn inspect_runtime_status() -> RuntimeStatus {
    let install_root = default_app_data_dir();
    match PolyStrataRuntime::discover(None) {
        Ok(rt) => {
            let cuda_dlls_ready = if cfg!(windows) {
                rt.lib_dirs
                    .iter()
                    .any(|dir| REQUIRED_CUDA_DLLS.iter().all(|dll| dir.join(dll).is_file()))
                    || cuda_dlls_on_system_path()
            } else {
                true
            };
            let bin_dir = rt.engine_binary.parent();
            let bin_ver = bin_dir.and_then(read_version_marker);
            let term_ver = read_version_marker(&rt.terminal_dir);
            let is_current = bin_ver.as_deref() == Some(POLYSTRATA_VERSION_TAG)
                && term_ver.as_deref() == Some(POLYSTRATA_VERSION_TAG);
            let installed_version = if is_current {
                Some(POLYSTRATA_VERSION_TAG.to_string())
            } else {
                bin_ver.or(term_ver)
            };
            let update_available = !is_current;
            let mut missing = Vec::new();
            if !cuda_dlls_ready {
                missing.push(
                    "NVIDIA CUDA 13 runtime DLLs (cublas64_13.dll, cudart64_13.dll)".to_string(),
                );
            }
            if update_available {
                missing.push(format!(
                    "PolyStrata runtime update available (installed: {}, target: {POLYSTRATA_VERSION_TAG})",
                    installed_version.as_deref().unwrap_or("unversioned / older")
                ));
            }
            RuntimeStatus {
                ready: cuda_dlls_ready,
                polystrata_version: POLYSTRATA_VERSION_TAG.to_string(),
                installed_version,
                update_available,
                install_root: install_root.display().to_string(),
                engine_binary: Some(rt.engine_binary.display().to_string()),
                terminal_dir: Some(rt.terminal_dir.display().to_string()),
                python_exe: Some(rt.python_exe.display().to_string()),
                cuda_dlls_ready,
                missing,
            }
        }
        Err(err) => RuntimeStatus {
            ready: false,
            polystrata_version: POLYSTRATA_VERSION_TAG.to_string(),
            installed_version: None,
            update_available: false,
            install_root: install_root.display().to_string(),
            engine_binary: None,
            terminal_dir: None,
            python_exe: None,
            cuda_dlls_ready: false,
            missing: vec![err.to_string()],
        },
    }
}

fn cuda_dlls_on_system_path() -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
    REQUIRED_CUDA_DLLS
        .iter()
        .all(|dll| dirs.iter().any(|d| d.join(dll).is_file()))
}

/// Downloads and installs the complete PolyStrata runtime stack into `target_root`.
pub async fn install_polystrata_runtime<F>(
    target_root: &Path,
    mut on_progress: F,
) -> Result<PolyStrataRuntime, SupervisorError>
where
    F: FnMut(RuntimeInstallProgress),
{
    if !cfg!(windows) {
        return Err(SupervisorError::Windows(
            "1-click runtime installer currently targets Windows x64 CUDA 13; on Linux/macOS run PolyStrata's ./setup.sh and set YTTRIUM_HOME."
                .to_string(),
        ));
    }

    let step_count = 5;
    let engine_root = target_root.join("engine");
    let terminal_dir = engine_root.join("polystrata").join("terminal");
    let bin_dir = engine_root.join("polystrata-bin");
    let python_dir = engine_root.join("python");
    let tmp_dir = engine_root.join(".setup-tmp");
    fs::create_dir_all(&terminal_dir)?;
    fs::create_dir_all(&bin_dir)?;
    fs::create_dir_all(&tmp_dir)?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(1800))
        .user_agent("Yttrium-Setup/0.2")
        .build()
        .map_err(|e| SupervisorError::Windows(format!("HTTP client init: {e}")))?;

    // Step 1: PolyStrata terminal server & tokenizer tools
    let terminal_current =
        read_version_marker(&terminal_dir).as_deref() == Some(POLYSTRATA_VERSION_TAG);
    if !terminal_dir.join("serve").join("server.py").is_file() || !terminal_current {
        let zip_path = tmp_dir.join("polystrata-src.zip");
        download_with_progress(
            &client,
            POLYSTRATA_SOURCE_ZIP_URL,
            &zip_path,
            0,
            step_count,
            "PolyStrata Terminal Server",
            "Downloading serve/server.py, tokenizer tools & draft_vocab.bin...",
            &mut on_progress,
        )
        .await?;

        on_progress(RuntimeInstallProgress {
            step_index: 0,
            step_count,
            step_label: "PolyStrata Terminal Server".to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            detail: "Extracting terminal/ files...".to_string(),
        });
        let zp = zip_path.clone();
        let td = terminal_dir.clone();
        tokio::task::spawn_blocking(move || extract_zip_subdir(&zp, "terminal/", &td))
            .await
            .map_err(|e| SupervisorError::Windows(format!("extract join: {e}")))??;
        let _ = fs::remove_file(&zip_path);
        let _ = fs::write(
            terminal_dir.join(POLYSTRATA_VERSION_MARKER),
            POLYSTRATA_VERSION_TAG,
        );
    }

    // Step 2: PolyStrata CUDA 13 engine binaries (`strata-poly.exe`, `strata-vision.exe`, profiles)
    let bin_current = read_version_marker(&bin_dir).as_deref() == Some(POLYSTRATA_VERSION_TAG);
    if !bin_dir.join("strata-poly.exe").is_file() || !bin_current {
        let zip_path = tmp_dir.join("strata-poly-win-x64.zip");
        download_with_progress(
            &client,
            STRATA_POLY_WIN_ZIP_URL,
            &zip_path,
            1,
            step_count,
            "PolyStrata CUDA 13 Engine",
            "Downloading strata-poly.exe & expert profiles (~157 MB)...",
            &mut on_progress,
        )
        .await?;

        on_progress(RuntimeInstallProgress {
            step_index: 1,
            step_count,
            step_label: "PolyStrata CUDA 13 Engine".to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            detail: "Extracting strata-poly.exe and profiles...".to_string(),
        });
        let zp = zip_path.clone();
        let bd = bin_dir.clone();
        tokio::task::spawn_blocking(move || extract_zip_all(&zp, &bd))
            .await
            .map_err(|e| SupervisorError::Windows(format!("extract join: {e}")))??;
        let _ = fs::remove_file(&zip_path);
        let _ = fs::write(
            bin_dir.join(POLYSTRATA_VERSION_MARKER),
            POLYSTRATA_VERSION_TAG,
        );
    }

    // Step 3: Official NVIDIA CUDA 13 runtime DLL wheels (cublas64_13.dll, cudart64_13.dll)
    let missing_cuda = REQUIRED_CUDA_DLLS
        .iter()
        .any(|dll| !bin_dir.join(dll).is_file());
    if missing_cuda {
        for (name, url) in [
            ("nvidia-cublas 13.0", CUDA_CUBLAS_WIN_WHL_URL),
            ("nvidia-cuda-runtime 13.0", CUDA_RUNTIME_WIN_WHL_URL),
        ] {
            let whl_path = tmp_dir.join(format!("{}.whl", name.replace(' ', "_")));
            download_with_progress(
                &client,
                url,
                &whl_path,
                2,
                step_count,
                "NVIDIA CUDA 13 DLLs",
                &format!("Downloading {name}..."),
                &mut on_progress,
            )
            .await?;

            let wp = whl_path.clone();
            let bd = bin_dir.clone();
            tokio::task::spawn_blocking(move || extract_wheel_dlls(&wp, &bd))
                .await
                .map_err(|e| SupervisorError::Windows(format!("wheel extract join: {e}")))??;
            let _ = fs::remove_file(&whl_path);
        }
    }

    // Step 4: Self-contained portable CPython 3.12 runtime
    let python_exe = python_dir.join("python.exe");
    if !python_exe.is_file() {
        let tgz_path = tmp_dir.join("cpython-3.12-win64.tar.gz");
        download_with_progress(
            &client,
            PORTABLE_PYTHON_WIN_TAR_GZ_URL,
            &tgz_path,
            3,
            step_count,
            "Portable Python 3.12 Runtime",
            "Downloading isolated CPython 3.12 (~47 MB)...",
            &mut on_progress,
        )
        .await?;

        on_progress(RuntimeInstallProgress {
            step_index: 3,
            step_count,
            step_label: "Portable Python 3.12 Runtime".to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            detail: "Extracting isolated Python 3.12 runtime...".to_string(),
        });
        let tp = tgz_path.clone();
        let pd = python_dir.clone();
        tokio::task::spawn_blocking(move || extract_python_tar_gz(&tp, &pd))
            .await
            .map_err(|e| SupervisorError::Windows(format!("python extract join: {e}")))??;
        let _ = fs::remove_file(&tgz_path);
    }

    // Step 5: Install PolyStrata server Python dependencies into the isolated runtime
    let deps_marker = python_dir.join(".yttrium-deps-v0220-poly19");
    let reqs_path = terminal_dir.join("requirements.txt");
    if !deps_marker.is_file() && reqs_path.is_file() {
        on_progress(RuntimeInstallProgress {
            step_index: 4,
            step_count,
            step_label: "Python Server Dependencies".to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            detail: "Installing jinja2, numpy, regex, requests, pillow, psutil...".to_string(),
        });
        let py = python_exe.clone();
        let rp = reqs_path.clone();
        let out = tokio::task::spawn_blocking(move || {
            let mut cmd = Command::new(&py);
            cmd.arg("-m")
                .arg("pip")
                .arg("install")
                .arg("--no-input")
                .arg("--no-warn-script-location")
                .arg("--quiet")
                .arg("-r")
                .arg(&rp)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            cmd.output()
        })
        .await
        .map_err(|e| SupervisorError::Windows(format!("pip join: {e}")))??;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            return Err(SupervisorError::Windows(format!(
                "pip install failed (code {:?}): {} {}",
                out.status.code(),
                stderr.trim(),
                stdout.trim()
            )));
        }
        let _ = fs::write(&deps_marker, POLYSTRATA_VERSION_TAG);
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    on_progress(RuntimeInstallProgress {
        step_index: step_count,
        step_count,
        step_label: "PolyStrata Runtime Ready".to_string(),
        downloaded_bytes: 0,
        total_bytes: None,
        detail: format!("Installed {POLYSTRATA_VERSION_TAG} cleanly."),
    });

    PolyStrataRuntime::discover(Some(&bin_dir.join("strata-poly.exe")))
}

#[allow(clippy::too_many_arguments)]
async fn download_with_progress<F>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    step_index: usize,
    step_count: usize,
    step_label: &str,
    detail: &str,
    on_progress: &mut F,
) -> Result<(), SupervisorError>
where
    F: FnMut(RuntimeInstallProgress),
{
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| SupervisorError::Windows(format!("download failed ({url}): {e}")))?;
    if !resp.status().is_success() {
        return Err(SupervisorError::Windows(format!(
            "HTTP {} while downloading {}",
            resp.status(),
            url
        )));
    }
    let total = resp.content_length();
    let mut file = tokio::fs::File::create(dest).await?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);

    while let Some(chunk) = stream.next().await {
        let bytes = chunk
            .map_err(|e| SupervisorError::Windows(format!("stream read error ({url}): {e}")))?;
        file.write_all(&bytes).await?;
        downloaded = downloaded.saturating_add(bytes.len() as u64);
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            on_progress(RuntimeInstallProgress {
                step_index,
                step_count,
                step_label: step_label.to_string(),
                downloaded_bytes: downloaded,
                total_bytes: total,
                detail: detail.to_string(),
            });
        }
    }
    file.flush().await?;
    on_progress(RuntimeInstallProgress {
        step_index,
        step_count,
        step_label: step_label.to_string(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        detail: detail.to_string(),
    });
    Ok(())
}

fn safe_relative_path(raw: &str) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(c) => out.push(c),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if out.as_os_str().is_empty() {
        None
    } else {
        Some(out)
    }
}

fn extract_zip_subdir(
    zip_path: &Path,
    marker: &str,
    dest_dir: &Path,
) -> Result<(), SupervisorError> {
    let file = File::open(zip_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        SupervisorError::Windows(format!("invalid zip {}: {e}", zip_path.display()))
    })?;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| SupervisorError::Windows(format!("zip entry error: {e}")))?;
        let name = entry.name().replace('\\', "/");
        let Some(pos) = name.find(marker) else {
            continue;
        };
        let rel_str = &name[pos + marker.len()..];
        if rel_str.is_empty() || entry.is_dir() {
            continue;
        }
        let Some(rel) = safe_relative_path(rel_str) else {
            continue;
        };
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
    }
    Ok(())
}

fn extract_zip_all(zip_path: &Path, dest_dir: &Path) -> Result<(), SupervisorError> {
    let file = File::open(zip_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        SupervisorError::Windows(format!("invalid zip {}: {e}", zip_path.display()))
    })?;

    // Detect if all entries share a single top-level wrapper folder.
    let mut common_root: Option<String> = None;
    let mut all_nested = true;
    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index(i) {
            let name = entry.name().replace('\\', "/");
            if let Some((first, rest)) = name.split_once('/') {
                if rest.is_empty() {
                    continue;
                }
                match &common_root {
                    None => common_root = Some(first.to_string()),
                    Some(prev) if prev == first => {}
                    Some(_) => {
                        all_nested = false;
                        break;
                    }
                }
            } else {
                all_nested = false;
                break;
            }
        }
    }
    let strip_prefix = if all_nested {
        common_root.map(|r| format!("{r}/"))
    } else {
        None
    };

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| SupervisorError::Windows(format!("zip entry error: {e}")))?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().replace('\\', "/");
        let trimmed = match &strip_prefix {
            Some(pref) => name.strip_prefix(pref.as_str()).unwrap_or(&name),
            None => &name,
        };
        let Some(rel) = safe_relative_path(trimmed) else {
            continue;
        };
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
    }
    Ok(())
}

fn extract_wheel_dlls(whl_path: &Path, dest_dir: &Path) -> Result<(), SupervisorError> {
    let file = File::open(whl_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        SupervisorError::Windows(format!("invalid wheel {}: {e}", whl_path.display()))
    })?;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| SupervisorError::Windows(format!("wheel entry error: {e}")))?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().replace('\\', "/");
        if !name.to_ascii_lowercase().ends_with(".dll") {
            continue;
        }
        let Some(fname) = Path::new(&name).file_name() else {
            continue;
        };
        let out_path = dest_dir.join(fname);
        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
        out_file.flush()?;
    }
    Ok(())
}

fn extract_python_tar_gz(tgz_path: &Path, dest_dir: &Path) -> Result<(), SupervisorError> {
    let file = File::open(tgz_path)?;
    let gz = flate2::read::GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);
    fs::create_dir_all(dest_dir)?;
    for item in archive.entries()? {
        let mut entry = item?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?.into_owned();
        let raw = path.to_string_lossy().replace('\\', "/");
        let trimmed = raw.strip_prefix("python/").unwrap_or(&raw);
        let Some(rel) = safe_relative_path(trimmed) else {
            continue;
        };
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
    }
    Ok(())
}
