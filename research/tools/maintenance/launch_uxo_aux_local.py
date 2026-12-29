"""Launch the local-only locked queue detached from the terminal."""
from pathlib import Path
import subprocess,json,time
root=Path('/mnt/d/agent_workspace/水下/声呐目标检测_workflow')
out=root/'runs/uxo-sonar-regime-aux-kd'
with (out/'local-launch.log').open('ab') as log:
    p=subprocess.Popen(['bash',str(root/'tools/baselines/run_uxo_sonar_regime_aux_kd_local.sh')],
        stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
time.sleep(1)
assert p.poll() is None, f'Launcher exited {p.returncode}; read local-launch.log'
data={'state':'started','pid':p.pid,'observed_at':time.time(),'gpu':'RTX 5060 Ti 16GB',
      'reason':'本机WSL队列已启动；实时状态以进程采集为准。A0/s8仅恢复验证，训练末态来自5090。'}
(out/'local-launch-status.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
print(json.dumps(data,ensure_ascii=False))
