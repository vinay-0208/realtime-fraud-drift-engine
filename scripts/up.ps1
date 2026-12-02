<#
.SYNOPSIS
    Bootstraps .env (if missing) and launches the full Docker Compose stack.
#>
[CmdletBinding()]
param(
    [switch]$NoBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (update credentials for non-local use)." -ForegroundColor Yellow
}

$argsList = @("compose", "up", "-d")
if (-not $NoBuild) {
    $argsList += "--build"
}

& docker @argsList
exit $LASTEXITCODE
