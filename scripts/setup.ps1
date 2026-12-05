#Requires -Version 5.1
<#
.SYNOPSIS
  Download the pinned llama.cpp Windows x64 CUDA build and check Python.

.DESCRIPTION
  Messages are English so Windows PowerShell 5.1 does not depend on a UTF-8 BOM.
  The Chinese guide is README.md. This script targets native Windows x86_64.
  It does not set up WSL.

  The default package is the CUDA 12.4 build of llama.cpp tag b13007 (keep this
  tag identical to src/fitvram/upstream.py). The zip already contains the CUDA
  runtime DLLs. A full CUDA Toolkit install is not required. nvidia-smi must
  report a CUDA Version of at least 12.4, or 13.5 if you pass -Cuda 13.5.
#>
[CmdletBinding()]
param(
    [string]$Tag = "b13007",
    [ValidateSet("Auto", "12.4", "13.5")]
    [string]$Cuda = "Auto",
    [string]$InstallDir = "",
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Get-RepoRoot {
    return (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}

if (-not $InstallDir) {
    $InstallDir = Join-Path (Get-RepoRoot) "runtime"
}

if ($env:OS -ne "Windows_NT") {
    throw "setup.ps1 is for native Windows x86_64. WSL is not a supported path."
}

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "This llama.cpp package is the Windows x64 build. A 32-bit operating system cannot load it."
}

$smiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smiCmd) {
    $smiPath = $smiCmd.Source
} else {
    $smiPath = Join-Path $env:SystemRoot "System32\nvidia-smi.exe"
    if (-not (Test-Path $smiPath)) {
        throw "nvidia-smi was not found. Install the NVIDIA driver, then open a new PowerShell window."
    }
}

$raw = & $smiPath
if ($LASTEXITCODE -ne 0) {
    throw "nvidia-smi failed with exit code $LASTEXITCODE."
}
$text = $raw | Out-String
if ($text -notmatch "CUDA Version:\s*([0-9]+)\.([0-9]+)") {
    throw "Could not read 'CUDA Version' from nvidia-smi. Expected a line like CUDA Version: 12.6."
}
$driverCuda = [version]::new([int]$Matches[1], [int]$Matches[2])

$selected = $Cuda
if ($Cuda -eq "Auto") {
    if ($driverCuda -ge [version]::new(13, 5)) {
        $selected = "13.5"
    } elseif ($driverCuda -ge [version]::new(12, 4)) {
        $selected = "12.4"
    } else {
        throw "Driver CUDA version $driverCuda is older than 12.4. Update the NVIDIA driver. The default zip is built with CUDA 12.4 and does not need a separate CUDA Toolkit."
    }
} else {
    $need = [version]$Cuda
    if ($driverCuda -lt $need) {
        throw "Requested CUDA $Cuda but nvidia-smi reports CUDA Version $driverCuda."
    }
}

$asset = "llama-$Tag-bin-win-cuda-$selected-x64.zip"
$url = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/$asset"
Write-Host "Driver CUDA version: $driverCuda"
Write-Host "Package: $url"

if ($DryRun) {
    Write-Host "Dry run: not downloading."
    exit 0
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$existing = Get-ChildItem -Path $InstallDir -Recurse -Filter "llama-cli.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($existing -and -not $Force) {
    Write-Host "llama-cli.exe already exists at $($existing.FullName). Pass -Force to download again."
} else {
    $zip = Join-Path $InstallDir $asset
    Write-Host "Downloading to $zip"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -o $zip $url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed with exit code $LASTEXITCODE."
        }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    }
    $dest = Join-Path $InstallDir "llama.cpp"
    if (Test-Path $dest) {
        Remove-Item -Recurse -Force $dest
    }
    Expand-Archive -Path $zip -DestinationPath $dest -Force
    Remove-Item -Force $zip
}

$exe = Get-ChildItem -Path $InstallDir -Recurse -Filter "llama-cli.exe" | Select-Object -First 1
if (-not $exe) {
    throw "The archive did not contain llama-cli.exe."
}
Write-Host "llama-cli: $($exe.FullName)"

$python = $null
$prefix = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $python = "py"
    $prefix = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} else {
    throw "Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/windows/ and enable the py launcher."
}

& $python @prefix -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "Python is older than 3.10."
}

Write-Host ""
Write-Host "Next: point launch.ps1 at a local GGUF file. This script does not download model weights."
Write-Host "  .\scripts\launch.ps1 -Model D:\models\your-model.gguf -Context 4096"
Write-Host "Print the plan without starting the model:"
Write-Host "  .\scripts\launch.ps1 -Model D:\models\your-model.gguf -DryRun"
