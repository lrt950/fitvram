#Requires -Version 5.1
<#
.SYNOPSIS
  Plan VRAM / RAM / SSD offload and start llama.cpp.

.DESCRIPTION
  Extra arguments after the PowerShell parameters are passed through to
  llama.cpp. Example:

    .\scripts\launch.ps1 -Model D:\models\model.gguf -Context 4096 -- --temp 0.7

  -DryRun prints the plan and the llama.cpp command without starting it.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [int]$Context = 4096,
    [string]$LlamaBin = "",
    [switch]$Server,
    [switch]$DryRun,
    [switch]$Force,
    [int]$Port = 8080,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Passthrough
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:FITVRAM_ROOT = $Root
$src = Join-Path $Root "src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$src;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $src
}

$pyArgs = @("-m", "fitvram", "run", "--model", $Model, "--ctx", "$Context")
if ($Server) { $pyArgs += "--server" }
if ($DryRun) { $pyArgs += "--dry-run" }
if ($Force) { $pyArgs += "--force" }
if ($Port -ne 8080) { $pyArgs += @("--port", "$Port") }
if ($LlamaBin) { $pyArgs += @("--llama-bin", $LlamaBin) }
if ($Passthrough -and $Passthrough.Count -gt 0) {
    $pyArgs += "--"
    $pyArgs += $Passthrough
}

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 @pyArgs
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python @pyArgs
} else {
    throw "Python 3.10 or newer was not found."
}
exit $LASTEXITCODE
