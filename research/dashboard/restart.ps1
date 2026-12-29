$ErrorActionPreference = 'Stop'
$dashboardRoot = $PSScriptRoot
$serverPath = Join-Path $dashboardRoot 'server.py'
$listeners = @(Get-NetTCPConnection -State Listen -LocalPort 8770 -ErrorAction SilentlyContinue)
$owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
foreach ($serverOwner in $owners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$serverOwner"
    if (-not $process -or $process.CommandLine -notmatch [regex]::Escape($serverPath)) {
        throw "Port 8770 belongs to an unverified process ($serverOwner). Nothing was stopped."
    }
    Stop-Process -Id $serverOwner -ErrorAction Stop
}
& (Join-Path $dashboardRoot 'start.ps1')
& (Join-Path $dashboardRoot 'start-public.ps1')
Write-Host 'Updated dashboard is available at http://dashboard.example.invalid:8420/#aux_kd_a0_s8'
