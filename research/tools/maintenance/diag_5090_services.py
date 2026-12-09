"""Inspect 5090 WSL processes and services without calling wsl."""
import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'

PS = r"""
$ErrorActionPreference = 'Continue'
'===WSL_RELATED_SERVICES==='
Get-CimInstance Win32_Service |
  Where-Object { $_.Name -match 'wsl|lxss|vmcompute' -or $_.DisplayName -match 'Linux|Subsystem' } |
  Select-Object Name, State, StartMode, StartName, PathName | Format-List
'===WSL_AND_SHUTDOWN_PROCESSES==='
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -eq 'wsl.exe' -or $_.Name -eq 'wslservice.exe' -or $_.CommandLine -match 'shutdown' } |
  Select-Object ProcessId, ParentProcessId, Name, CreationDate, CommandLine |
  Format-List
'===WSL_CLIENT_COUNT==='
@(Get-Process wsl -ErrorAction SilentlyContinue).Count
'===VM==='
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -in @('vmwp.exe', 'vmmem') } |
  Select-Object ProcessId, Name, WorkingSetSize | Format-Table -AutoSize
"""


def ssh(command, timeout=60):
    return subprocess.run(
        ['ssh', '-F', str(CONFIG), '5090-training', command],
        capture_output=True, timeout=timeout, check=True,
    ).stdout.decode('utf-8', 'replace')


def main():
    encoded = base64.b64encode(PS.encode('utf-16le')).decode()
    print(ssh('powershell -NoProfile -EncodedCommand ' + encoded))


if __name__ == '__main__':
    main()
