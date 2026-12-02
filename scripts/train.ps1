<#
.SYNOPSIS
    Runs chronological training, Isolation Forest meta-feature, and calibration inside the Python 3.11 Docker image.
    All CLI arguments are forwarded verbatim to `python -m src.models.train`.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$image = if ($env:FRAUD_IMAGE) { $env:FRAUD_IMAGE } else { "fraud-engine:py311" }
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

& docker image inspect $image *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Building Docker image $image..." -ForegroundColor Cyan
    & docker build -t $image $repoRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$dockerArgs = @(
    "run", "--rm",
    "-v", "${repoRoot}:/app",
    "-w", "/app",
    "-e", "PYTHONPATH=/app",
    $image,
    "python", "-m", "src.models.train"
) + $args

& docker @dockerArgs
exit $LASTEXITCODE
