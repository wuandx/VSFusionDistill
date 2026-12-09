"""Run `wsl --status` detached on 5090 and read its output/errors."""
import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'

PS = r"""
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path C:\Temp | Out-Null
$out = 'C:\Temp\wsl-status.out'
$err = 'C:\Temp\wsl-status.err'
Remove-Item $out, $err -ErrorAction SilentlyContinue
$p = Start-Process -FilePath 'C:\Windows\System32\wsl.exe' -ArgumentList '--status' `
  -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
$done = $p.WaitForExit(15000)
"PROCESS_DONE=$done"
if (-not $done) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
"EXIT=$($p.ExitCode)"
'STDOUT'
if (Test-Path $out) { Get-Content $out -Raw }
'STDERR'
if (Test-Path $err) { Get-Content $err -Raw }
'PROCESSES'
Get-Process wsl -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize
"""


def main():
    encoded = base64.b64encode(PS.encode('utf-16le')).decode()
    subprocess.run(
        ['ssh', '-F', str(CONFIG), '5090-training',
         'powershell -NoProfile -EncodedCommand ' + encoded],
        check=True, timeout=60,
    )


if __name__ == '__main__':
    main()
