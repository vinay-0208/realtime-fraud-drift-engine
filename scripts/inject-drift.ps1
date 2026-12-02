<#
.SYNOPSIS
    Streams covariate-shifted transactions inside the Python 3.11 Docker image to trigger PSI > 0.25 drift alerts.
    Automatically rewrites localhost/127.0.0.1 URLs to host.docker.internal so host-exposed API ports work from inside the container.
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

$forwarded = @()
foreach ($a in $args) {
    if ($a -is [string] -and $a -match '^https?://(localhost|127\.0\.0\.1)(:|/|$)') {
        $forwarded += ($a -replace '^(https?://)(localhost|127\.0\.0\.1)', '$1host.docker.internal')
    } else {
        $forwarded += $a
    }
}

$dockerArgs = @(
    "run", "--rm",
    "--add-host=host.docker.internal:host-gateway",
    "-v", "${repoRoot}:/app",
    "-w", "/app",
    "-e", "PYTHONPATH=/app",
    $image,
    "python", "scripts/simulate_drift.py"
) + $forwarded

& docker @dockerArgs
exit $LASTEXITCODE
