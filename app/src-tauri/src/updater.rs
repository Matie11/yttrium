//! In-app GitHub Releases updater for Yttrium desktop (`yttrium-deck`).
//!
//! Queries `releases/latest` on `Matie11/yttrium`, compares strict semver tuples,
//! downloads the matching Windows installer strictly from the repository's GitHub
//! Releases download origin, verifies SHA-256 against `SHA256SUMS.txt` (failing
//! closed if missing or mismatched), and launches the installer cleanly.

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

/// GitHub API endpoint returning the latest published Yttrium release.
pub const GITHUB_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/Matie11/yttrium/releases/latest";

const ALLOWED_DOWNLOAD_PREFIX: &str = "https://github.com/Matie11/yttrium/releases/download/";

/// Snapshot describing the latest published GitHub Release relative to this build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppUpdateStatus {
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub update_available: bool,
    pub release_name: String,
    pub release_notes: String,
    pub release_url: String,
    pub published_at: Option<String>,
    pub installer_name: Option<String>,
    pub installer_url: Option<String>,
    pub installer_size_bytes: Option<u64>,
    pub sha256_sums_url: Option<String>,
}

/// Progress update emitted while downloading, verifying, and launching an app update.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppUpdateProgress {
    pub stage: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub detail: String,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

/// Parses a `major.minor.patch` version string (with optional leading `v`/`V`,
/// `-prerelease`, or `+build` metadata).
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64, bool)> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let no_build = stripped.split('+').next().unwrap_or(stripped);
    let (core, is_prerelease) = match no_build.split_once('-') {
        Some((c, _)) => (c, true),
        None => (no_build, false),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch, is_prerelease))
}

/// Returns `true` when `latest` is a non-prerelease version strictly newer than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    let (Some((cmaj, cmin, cpat, _)), Some((lmaj, lmin, lpat, lpre))) =
        (parse_semver(current), parse_semver(latest))
    else {
        return false;
    };
    if lpre {
        return false;
    }
    (lmaj, lmin, lpat) > (cmaj, cmin, cpat)
}

/// Extracts the lowercase 64-char SHA-256 hex digest for `filename` from `SHA256SUMS.txt`.
pub fn parse_sha256_for_asset(sums_text: &str, filename: &str) -> Option<String> {
    let needle = filename.trim();
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let hash = parts.next()?.trim();
        let rest = parts.next()?.trim();
        let name = rest.strip_prefix('*').unwrap_or(rest).trim();
        if name.eq_ignore_ascii_case(needle)
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Strictly restricts update downloads to the official `Matie11/yttrium` GitHub Releases origin.
pub fn is_allowed_release_url(url: &str) -> bool {
    url.starts_with(ALLOWED_DOWNLOAD_PREFIX)
}

fn sanitize_filename(name: &str) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return None;
    }
    Some(trimmed.to_string())
}

fn normalize_version_label(tag: &str) -> String {
    let trimmed = tag.trim();
    trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed)
        .to_string()
}

/// Queries GitHub Releases for the latest published version of Yttrium.
pub async fn check_for_app_update(current_version: &str) -> Result<AppUpdateStatus, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .user_agent(format!("Yttrium/{current_version}"))
        .build()
        .map_err(|e| format!("HTTP client init failed: {e}"))?;

    let resp = client
        .get(GITHUB_LATEST_RELEASE_URL)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Failed to reach GitHub Releases: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "GitHub Releases returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let release: GithubRelease = resp
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub Release payload: {e}"))?;

    let nsis_asset = release
        .assets
        .iter()
        .find(|a| {
            a.name.to_ascii_lowercase().ends_with("-setup.exe")
                && is_allowed_release_url(&a.browser_download_url)
        })
        .or_else(|| {
            release.assets.iter().find(|a| {
                a.name.to_ascii_lowercase().ends_with(".msi")
                    && is_allowed_release_url(&a.browser_download_url)
            })
        });

    let sha256_sums_url = release
        .assets
        .iter()
        .find(|a| {
            a.name.eq_ignore_ascii_case("SHA256SUMS.txt")
                && is_allowed_release_url(&a.browser_download_url)
        })
        .map(|a| a.browser_download_url.clone());

    let latest_version = normalize_version_label(&release.tag_name);
    let update_available = !release.draft
        && !release.prerelease
        && is_newer_version(current_version, &release.tag_name);

    Ok(AppUpdateStatus {
        current_version: current_version.to_string(),
        latest_version,
        latest_tag: release.tag_name.clone(),
        update_available,
        release_name: release
            .name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| release.tag_name.clone()),
        release_notes: release.body.unwrap_or_default(),
        release_url: release.html_url.unwrap_or_else(|| {
            format!(
                "https://github.com/Matie11/yttrium/releases/tag/{}",
                release.tag_name
            )
        }),
        published_at: release.published_at,
        installer_name: nsis_asset.map(|a| a.name.clone()),
        installer_url: nsis_asset.map(|a| a.browser_download_url.clone()),
        installer_size_bytes: nsis_asset.map(|a| a.size),
        sha256_sums_url,
    })
}

/// Downloads the Windows installer from GitHub Releases and verifies its SHA-256
/// digest against `SHA256SUMS.txt`. Fails closed if checksum metadata is absent
/// or mismatched.
pub async fn download_verified_installer<F>(
    status: &AppUpdateStatus,
    updates_dir: &Path,
    mut on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(AppUpdateProgress),
{
    let raw_name = status
        .installer_name
        .as_deref()
        .ok_or_else(|| "Latest GitHub Release has no Windows installer asset.".to_string())?;
    let safe_name = sanitize_filename(raw_name)
        .ok_or_else(|| format!("Refusing unsafe installer filename: {raw_name}"))?;
    let installer_url = status
        .installer_url
        .as_deref()
        .ok_or_else(|| "Latest GitHub Release has no installer download URL.".to_string())?;
    if !is_allowed_release_url(installer_url) {
        return Err("Refusing to download installer from untrusted origin.".to_string());
    }
    let sums_url = status.sha256_sums_url.as_deref().ok_or_else(|| {
        "Release is missing SHA256SUMS.txt; refusing unverified update.".to_string()
    })?;
    if !is_allowed_release_url(sums_url) {
        return Err("Refusing to fetch SHA256SUMS.txt from untrusted origin.".to_string());
    }

    fs::create_dir_all(updates_dir).map_err(|e| {
        format!(
            "Failed to create updates directory {}: {e}",
            updates_dir.display()
        )
    })?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .user_agent(format!("Yttrium/{}", status.current_version))
        .build()
        .map_err(|e| format!("HTTP client init failed: {e}"))?;

    let sums_resp = client
        .get(sums_url)
        .send()
        .await
        .map_err(|e| format!("Failed to download SHA256SUMS.txt: {e}"))?;
    if !sums_resp.status().is_success() {
        return Err(format!(
            "Failed to download SHA256SUMS.txt (HTTP {})",
            sums_resp.status().as_u16()
        ));
    }
    let sums_text = sums_resp
        .text()
        .await
        .map_err(|e| format!("Failed to read SHA256SUMS.txt: {e}"))?;
    let expected_sha = parse_sha256_for_asset(&sums_text, &safe_name).ok_or_else(|| {
        format!("SHA256SUMS.txt does not contain a valid SHA-256 entry for {safe_name}.")
    })?;

    let final_path = updates_dir.join(&safe_name);
    let part_path = updates_dir.join(format!("{safe_name}.part"));

    let resp = client
        .get(installer_url)
        .send()
        .await
        .map_err(|e| format!("Failed to download installer: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Installer download failed with HTTP {}",
            resp.status().as_u16()
        ));
    }
    let total = resp.content_length().or(status.installer_size_bytes);

    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Failed to create temp installer file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);

    while let Some(chunk) = stream.next().await {
        let data = chunk.map_err(|e| format!("Installer download interrupted: {e}"))?;
        hasher.update(&data);
        file.write_all(&data)
            .await
            .map_err(|e| format!("Failed writing installer chunk: {e}"))?;
        downloaded = downloaded.saturating_add(data.len() as u64);
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            on_progress(AppUpdateProgress {
                stage: "downloading".to_string(),
                downloaded_bytes: downloaded,
                total_bytes: total,
                detail: format!("Downloading {safe_name}..."),
            });
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Failed flushing installer file: {e}"))?;
    drop(file);

    on_progress(AppUpdateProgress {
        stage: "verifying".to_string(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        detail: "Verifying SHA-256 against SHA256SUMS.txt...".to_string(),
    });

    let actual_sha = format!("{:x}", hasher.finalize());
    if actual_sha != expected_sha {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "SHA-256 verification failed for {safe_name}: expected {expected_sha}, got {actual_sha}"
        ));
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&part_path, &final_path)
        .map_err(|e| format!("Failed finalizing installer path: {e}"))?;

    Ok(final_path)
}

/// Launches the verified Windows installer detached from the current process.
pub fn launch_installer(installer_path: &Path) -> Result<(), String> {
    if !cfg!(windows) {
        return Err(
            "Automatic installer launch is only supported on Windows; download the release manually from GitHub."
                .to_string(),
        );
    }
    let is_msi = installer_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("msi"));

    let mut cmd = if is_msi {
        let mut c = Command::new("msiexec");
        c.arg("/i").arg(installer_path);
        c
    } else {
        Command::new(installer_path)
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            format!(
                "Failed to launch installer {}: {e}",
                installer_path.display()
            )
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_v_prefix_and_prereleases() {
        assert_eq!(parse_semver("0.2.0"), Some((0, 2, 0, false)));
        assert_eq!(parse_semver("v0.2.1"), Some((0, 2, 1, false)));
        assert_eq!(parse_semver("v0.2.2-rc.1"), Some((0, 2, 2, true)));
        assert!(is_newer_version("0.2.0", "v0.2.1"));
        assert!(is_newer_version("v0.2.1", "0.3.0"));
        assert!(!is_newer_version("0.2.1", "v0.2.1"));
        assert!(!is_newer_version("0.2.1", "v0.2.0"));
        assert!(!is_newer_version("0.2.0", "v0.2.1-beta.1"));
    }

    #[test]
    fn parse_sha256_sums_extracts_exact_installer_hash() {
        let hash = "a".repeat(64);
        let sums = format!(
            "{}  Yttrium_0.2.1_x64-setup.exe\n{} *yttrium-cli-windows-x64.zip\n",
            hash.to_ascii_uppercase(),
            "b".repeat(64)
        );
        assert_eq!(
            parse_sha256_for_asset(&sums, "Yttrium_0.2.1_x64-setup.exe"),
            Some(hash)
        );
        assert_eq!(
            parse_sha256_for_asset(&sums, "yttrium-cli-windows-x64.zip"),
            Some("b".repeat(64))
        );
        assert_eq!(parse_sha256_for_asset(&sums, "missing.exe"), None);
    }

    #[test]
    fn allowed_release_url_rejects_foreign_hosts() {
        assert!(is_allowed_release_url(
            "https://github.com/Matie11/yttrium/releases/download/v0.2.1/Yttrium_0.2.1_x64-setup.exe"
        ));
        assert!(!is_allowed_release_url(
            "https://evil.example/Matie11/yttrium/releases/download/v0.2.1/Yttrium_0.2.1_x64-setup.exe"
        ));
        assert!(!is_allowed_release_url(
            "https://github.com/OtherUser/yttrium/releases/download/v0.2.1/setup.exe"
        ));
        assert_eq!(sanitize_filename("../evil.exe"), None);
        assert_eq!(sanitize_filename("dir/setup.exe"), None);
        assert_eq!(
            sanitize_filename("Yttrium_0.2.1_x64-setup.exe"),
            Some("Yttrium_0.2.1_x64-setup.exe".to_string())
        );
    }
}
