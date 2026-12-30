#Requires -Version 5.1
<#
.SYNOPSIS
    Bootstraps the pinned PolyStrata (v0.2.20-poly.19 / strata-poly 0.1.66 CUDA 13)
    runtime, NVIDIA CUDA 13 DLLs, and isolated portable Python 3.12 runtime for Yttrium.
.PARAMETER TargetRoot
    Root directory where `engine/` will be installed. Defaults to `$env:LOCALAPPDATA\Yttrium`
    (or pass `.` to install into the repository root).
#>
param(
    [string]$TargetRoot = $(if ($env:YTTRIUM_HOME) { $env:YTTRIUM_HOME } else { Join-Path $env:LOCALAPPDATA "Yttrium" })
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$PolyTag = "v0.2.20-poly.19"
$SourceZipUrl = "https://github.com/simplexai-labs/PolyStrata/archive/refs/tags/$PolyTag.zip"
$BinZipUrl = "https://github.com/simplexai-labs/PolyStrata/releases/download/$PolyTag/strata-poly-windows-x64-48f533fef5ea3daa.zip"
$VersionMarkerName = ".yttrium-polystrata-version"
$CublasWhlUrl = "https://files.pythonhosted.org/packages/f3/91/bda39230b7a4c102bb724c21b50823efc63544490a885fea0b604911c0ab/nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl"
$CudartWhlUrl = "https://files.pythonhosted.org/packages/b7/94/6b867483bec07da24ffa32736c79fabb94ef3a7af4d787a9d4a974868576/nvidia_cuda_runtime-13.0.96-py3-none-win_amd64.whl"
$PythonTarGzUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz"

$EngineRoot = Join-Path $TargetRoot "engine"
$TerminalDir = Join-Path $EngineRoot "polystrata\terminal"
$BinDir = Join-Path $EngineRoot "polystrata-bin"
$PythonDir = Join-Path $EngineRoot "python"
$TmpDir = Join-Path $EngineRoot ".setup-tmp"

New-Item -ItemType Directory -Force -Path $TerminalDir, $BinDir, $TmpDir | Out-Null
Write-Host "==> Installing PolyStrata $PolyTag runtime into: $TargetRoot" -ForegroundColor Cyan

# 1. PolyStrata terminal server & tools
$TermMarker = Join-Path $TerminalDir $VersionMarkerName
$TermVersion = if (Test-Path $TermMarker) { (Get-Content $TermMarker -Raw).Trim() } else { "" }
if (-not (Test-Path (Join-Path $TerminalDir "serve\server.py")) -or ($TermVersion -ne $PolyTag)) {
    Write-Host "[1/5] Downloading PolyStrata $PolyTag terminal server..."
    $srcZip = Join-Path $TmpDir "polystrata-src.zip"
    Invoke-WebRequest -Uri $SourceZipUrl -OutFile $srcZip
    $srcUnpack = Join-Path $TmpDir "src-unpack"
    if (Test-Path $srcUnpack) { Remove-Item -Path $srcUnpack -Recurse -Force }
    Expand-Archive -Path $srcZip -DestinationPath $srcUnpack -Force
    $extractedTerm = Get-ChildItem -Path $srcUnpack -Directory | Select-Object -First 1 | ForEach-Object { Join-Path $_.FullName "terminal" }
    Copy-Item -Path (Join-Path $extractedTerm "*") -Destination $TerminalDir -Recurse -Force
    Set-Content -Path $TermMarker -Value $PolyTag -NoNewline
} else {
    Write-Host "[1/5] PolyStrata terminal $PolyTag already installed."
}

# 2. strata-poly CUDA 13 Windows x64 binaries
$BinMarker = Join-Path $BinDir $VersionMarkerName
$BinVersion = if (Test-Path $BinMarker) { (Get-Content $BinMarker -Raw).Trim() } else { "" }
if (-not (Test-Path (Join-Path $BinDir "strata-poly.exe")) -or ($BinVersion -ne $PolyTag)) {
    Write-Host "[2/5] Downloading strata-poly CUDA 13 Windows x64 (~157 MB)..."
    $binZip = Join-Path $TmpDir "strata-poly-win-x64.zip"
    Invoke-WebRequest -Uri $BinZipUrl -OutFile $binZip
    $binUnpack = Join-Path $TmpDir "bin-unpack"
    if (Test-Path $binUnpack) { Remove-Item -Path $binUnpack -Recurse -Force }
    Expand-Archive -Path $binZip -DestinationPath $binUnpack -Force
    $topDirs = @(Get-ChildItem -Path $binUnpack -Directory)
    $topFiles = @(Get-ChildItem -Path $binUnpack -File)
    if ($topDirs.Count -eq 1 -and $topFiles.Count -eq 0) {
        Copy-Item -Path (Join-Path $topDirs[0].FullName "*") -Destination $BinDir -Recurse -Force
    } else {
        Copy-Item -Path (Join-Path $binUnpack "*") -Destination $BinDir -Recurse -Force
    }
    Set-Content -Path $BinMarker -Value $PolyTag -NoNewline
} else {
    Write-Host "[2/5] strata-poly.exe $PolyTag already installed."
}

# 3. NVIDIA CUDA 13 runtime DLLs
if (-not (Test-Path (Join-Path $BinDir "cublas64_13.dll")) -or -not (Test-Path (Join-Path $BinDir "cudart64_13.dll"))) {
    Write-Host "[3/5] Downloading NVIDIA CUDA 13 runtime DLL wheels..."
    foreach ($pair in @(@("cublas", $CublasWhlUrl), @("cudart", $CudartWhlUrl))) {
        $whlZip = Join-Path $TmpDir "$($pair[0]).zip"
        $whlOut = Join-Path $TmpDir "$($pair[0])-out"
        Invoke-WebRequest -Uri $pair[1] -OutFile $whlZip
        Expand-Archive -Path $whlZip -DestinationPath $whlOut -Force
        Get-ChildItem -Path $whlOut -Recurse -Filter "*.dll" | Copy-Item -Destination $BinDir -Force
    }
} else {
    Write-Host "[3/5] CUDA 13 DLLs already installed."
}

# 4. Isolated portable Python 3.12
$PythonExe = Join-Path $PythonDir "python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "[4/5] Downloading isolated portable Python 3.12 (~47 MB)..."
    $pyTgz = Join-Path $TmpDir "cpython-3.12-win64.tar.gz"
    Invoke-WebRequest -Uri $PythonTarGzUrl -OutFile $pyTgz
    $pyUnpack = Join-Path $TmpDir "py-unpack"
    New-Item -ItemType Directory -Force -Path $pyUnpack | Out-Null
    tar -xzf $pyTgz -C $pyUnpack
    New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
    Copy-Item -Path (Join-Path $pyUnpack "python\*") -Destination $PythonDir -Recurse -Force
} else {
    Write-Host "[4/5] Portable Python 3.12 already installed."
}

# 5. Python server dependencies
$Reqs = Join-Path $TerminalDir "requirements.txt"
$Marker = Join-Path $PythonDir ".yttrium-deps-v0220-poly19"
if ((Test-Path $Reqs) -and -not (Test-Path $Marker)) {
    Write-Host "[5/5] Installing Python server dependencies..."
    & $PythonExe -m pip install --no-input --no-warn-script-location --quiet -r $Reqs
    if ($LASTEXITCODE -ne 0) { throw "pip install failed with exit code $LASTEXITCODE" }
    Set-Content -Path $Marker -Value $PolyTag
} else {
    Write-Host "[5/5] Python server dependencies already installed."
}

Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "==> PolyStrata $PolyTag runtime ready at $TargetRoot" -ForegroundColor Green
