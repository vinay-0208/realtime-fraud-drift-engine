<#
.SYNOPSIS
    Validates docker-compose.yml configuration syntax.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$envFile = if (Test-Path ".env") { ".env" } else { ".env.example" }
& docker compose --env-file $envFile config --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "docker-compose.yml syntax is valid." -ForegroundColor Green
}
exit $LASTEXITCODE
