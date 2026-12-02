<#
.SYNOPSIS
    Validates docker-compose.yml configuration syntax.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

& docker compose config --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "docker-compose.yml syntax is valid." -ForegroundColor Green
}
exit $LASTEXITCODE
