"""Read-only diagnostics for the 5090 Windows host and its WSL VM."""
import base64
import sys
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'


def ssh(command, timeout=45):
    return subprocess.run(
        ['ssh', '-F', str(CONFIG), '5090-training', command],
        capture_output=True, timeout=timeout, check=True,
    ).stdout.decode('utf-8', 'replace')


def powershell(script, timeout=45):
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    return ssh('powershell -NoProfile -EncodedCommand ' + encoded, timeout)


DIAGNOSTIC = r"""
$ErrorActionPreference = 'Continue'
$p = Get-CimInstance Win32_Process
'VM_AND_GPU'
$p | Where-Object { $_.Name -match 'vmmem|vmwp|wslhost|wslservice|nvidia' } |
    Select-Object ProcessId, Name, WorkingSetSize | Format-Table -AutoSize
'WSL_CLIENTS'
@($p | Where-Object Name -eq 'wsl.exe').Count
'SERVICES'
Get-Service LxssManager, vmcompute | Select-Object Name, Status, StartType | Format-Table -AutoSize
'DISK'
Get-PSDrive C, D -ErrorAction SilentlyContinue | Select-Object Name, Used, Free | Format-Table -AutoSize
"""


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if mode == 'status':
        print(powershell(DIAGNOSTIC))
    elif mode == 'reset-wsl':
        # Recovery for a wedged WSL VM. The new B run is not deployed yet, so
        # no training process exists here; do not use this once B is running.
        print(powershell(r"""
Get-Process wsl -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
wsl.exe --shutdown
Start-Sleep -Seconds 5
Get-Service LxssManager, vmcompute | Select-Object Name, Status | Format-Table -AutoSize
@(Get-Process wsl -ErrorAction SilentlyContinue).Count
""", timeout=90))
    else:
        raise SystemExit('status | reset-wsl')


if __name__ == '__main__':
    main()
