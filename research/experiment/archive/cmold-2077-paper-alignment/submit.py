"""Submit the experiment to the same WSL GPU and task principal as Train2091."""
from remote import REMOTE
from deploy_sonar_students_2655 import powershell
import sys
stage=sys.argv[1]
assert stage in ('bootstrap','students')
name = 'CMOLD2077Paper'+stage.title()
action = f'-d Ubuntu-22.04 -u root -e bash {REMOTE}/{stage}.sh'
print(powershell(f"""
$ErrorActionPreference='Stop'
$t=Get-ScheduledTask -TaskName '{name}' -ErrorAction SilentlyContinue
if ($null -eq $t) {{
  $p=(Get-ScheduledTask -TaskName 'UXOSonarAP50Flyby').Principal
  $a=New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '{action}'
  $s=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 15) -MultipleInstances IgnoreNew
  Register-ScheduledTask -TaskName '{name}' -Principal $p -Action $a -Settings $s | Out-Null
}}
$t=Get-ScheduledTask -TaskName '{name}'
if ($t.Actions.Arguments -ne '{action}') {{throw 'unexpected task action'}}
if ($t.State -ne 'Running') {{Start-ScheduledTask -TaskName '{name}'}}
(Get-ScheduledTask -TaskName '{name}').State
"""))
