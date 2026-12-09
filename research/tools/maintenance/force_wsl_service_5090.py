"""Force-restart the unresponsive 5090 WSL service process (VM already stopped)."""
import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'

PS = r"""
$ErrorActionPreference = 'Continue'
'BEFORE'
Get-Service WSLService | Select-Object Name, Status, StartType | Format-Table -AutoSize
Get-Process wslservice -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize
Get-Process wsl -ErrorAction SilentlyContinue | Stop-Process -Force
$svc = Get-Process wslservice -ErrorAction SilentlyContinue
if ($svc) { $svc | Stop-Process -Force }
Start-Sleep -Seconds 6
'AFTER_KILL'
Get-Service WSLService | Select-Object Name, Status, StartType | Format-Table -AutoSize
$s = Get-Service WSLService
if ($s.Status -ne 'Running') {
  Start-Service WSLService -ErrorAction Continue
  Start-Sleep -Seconds 5
}
'FINAL'
Get-Service WSLService | Select-Object Name, Status, StartType | Format-Table -AutoSize
Get-Process wslservice -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize
"""


def main():
    encoded = base64.b64encode(PS.encode('utf-16le')).decode()
    subprocess.run(
        ['ssh', '-F', str(CONFIG), '5090-training',
         'powershell -NoProfile -EncodedCommand ' + encoded],
        check=True, timeout=90,
    )


if __name__ == '__main__':
    main()
