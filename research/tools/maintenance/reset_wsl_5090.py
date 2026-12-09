"""Recover the 5090 WSL VM (no new B training is deployed)."""
import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'

PS = r"""
$ErrorActionPreference = 'Continue'
'BEFORE'
@(Get-Process wsl -ErrorAction SilentlyContinue).Count
Get-Process wsl -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 3
'AFTER_KILL_CLIENTS'
@(Get-Process wsl -ErrorAction SilentlyContinue).Count
Restart-Service WSLService -Force -ErrorAction Continue
Start-Sleep -Seconds 8
'SERVICE'
Get-Service WSLService, LxssManager, vmcompute |
  Select-Object Name, Status, StartType | Format-Table -AutoSize
'AFTER_RESTART'
@(Get-Process wsl -ErrorAction SilentlyContinue).Count
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -in @('vmwp.exe', 'vmmem') } |
  Select-Object ProcessId, Name, WorkingSetSize | Format-Table -AutoSize
"""


def main():
    encoded = base64.b64encode(PS.encode('utf-16le')).decode()
    subprocess.run(
        ['ssh', '-F', str(CONFIG), '5090-training',
         'powershell -NoProfile -EncodedCommand ' + encoded],
        check=True, timeout=120,
    )


if __name__ == '__main__':
    main()
