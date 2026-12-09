$ErrorActionPreference = 'Stop'

& (Join-Path $PSScriptRoot 'start.ps1')
$dashboardHealth = Invoke-RestMethod -Uri 'http://127.0.0.1:8770/api/health' -TimeoutSec 5
if (-not ($dashboardHealth.ok -and $dashboardHealth.read_only)) {
    throw 'UXO dashboard health check failed.'
}
& (Join-Path $PSScriptRoot 'start-public.ps1')
