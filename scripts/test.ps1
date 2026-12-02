<#
.SYNOPSIS
    Runs pytest verification suite inside the Python 3.11 Docker image with workspace mounted.
#>
[CmdletBinding()]
param(
    [string]$Target = "tests",
    [switch]$Build,
    [string]$Image = "fraud-engine:py311"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($Build -or -not (& docker image inspect $Image 2>$null)) {
    Write-Host "Building Docker image $Image..." -ForegroundColor Cyan
    & docker build -t $Image $repoRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& docker run --rm `
    -v "${repoRoot}:/app" `
    -w /app `
    -e PYTHONPATH=/app `
    $Image `
    pytest $Target -v

exit $LASTEXITCODE
