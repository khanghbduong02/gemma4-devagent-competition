# Downloads/extracts the Gemma 4 31B QAT (w4a16, compressed-tensors) checkpoint
# into a shared workspace folder alongside this repo, so it works regardless
# of where the repo is cloned.
param(
    [string]$ModelDir
)

$ErrorActionPreference = "Stop"

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot   = Split-Path -Parent $ScriptDir
$Workspace  = Join-Path (Split-Path -Parent $RepoRoot) "gemma4-workspace"
$ModelName  = "gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2"

if (-not $ModelDir) {
    $ModelDir = Join-Path $Workspace "models\$ModelName"
}

$KaggleUrl = "https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct"

Write-Host "=== Gemma 4 31B QAT model setup ==="
Write-Host "Target directory: $ModelDir"
Write-Host ""

if (Test-Path (Join-Path $ModelDir "model.safetensors")) {
    Write-Host "Model already present at $ModelDir -- skipping download."
    exit 0
}

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

$kaggleCmd = Get-Command kaggle -ErrorAction SilentlyContinue
if ($kaggleCmd) {
    Write-Host "Downloading via Kaggle CLI..."
    kaggle models instances versions download `
        google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 `
        -p "$ModelDir" --unzip
} else {
    Write-Host "Kaggle CLI not found."
    Write-Host "Install it with: pip install kaggle"
    Write-Host "Then configure your API token at `$env:USERPROFILE\.kaggle\kaggle.json"
    Write-Host "Or download manually from:"
    Write-Host "  $KaggleUrl"
    Write-Host "and extract the archive into: $ModelDir"
    exit 1
}

Write-Host ""
Write-Host "Verifying expected files..."
$expected = @(
    "chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors", "processor_config.json",
    "tokenizer.json", "tokenizer_config.json"
)
foreach ($f in $expected) {
    $path = Join-Path $ModelDir $f
    if (Test-Path $path) {
        Write-Host "  OK: $f"
    } else {
        Write-Host "  MISSING: $f"
    }
}

Write-Host ""
Write-Host "Done. Model available at: $ModelDir"