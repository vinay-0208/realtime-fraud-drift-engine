<#
.SYNOPSIS
    Stops and removes containers for realtime-fraud-drift-engine.
#>
[CmdletBinding()]
param(
    [switch]$Volumes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$argsList = @("compose", "down")
if ($Volumes) {
    $argsList += "-v"
}

& docker @argsList
exit $LASTEXITCODE
