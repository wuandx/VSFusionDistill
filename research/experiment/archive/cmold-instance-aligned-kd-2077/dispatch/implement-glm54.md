Claude Code doesn't recognize the model "glm-5.4", so it assumes a context window of 200k tokens. Update Claude Code, or see https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id to set the window.
[claude-code:unrecognized_model] {"model":"glm-5.4","query_source":"sdk"}
WSL 命令目前被权限拦住了，我需要你批准一次，否则我无法实现和核验。

**现状**

- 已读完协议、`objective.py`、`run.py`、`common.py`、`verify_loss.py`、`rank_kd_runtime.py`、`sonar_2655_combinations_runtime.py`，`handoff.md` 按要求没读。
- 两个新文件还没写。
- 挑了一条最简单的 WSL 命令（列出运行目录）试探，`Bash` 和 `PowerShell` 两个工具里都被拒：`This command requires approval`。我没有重试，也没有改动任何已有文件。

**需要你做的事**

1. 允许 `wsl -d Ubuntu-22.04 -- bash -lc '...'` 这类命令运行，或者在弹出的权限提示里放行。
2. 同时请确认主窗口已把 `kd_instance.py` 以外的事情做完（`run.py` 的 d/e 分支），这步不阻塞我写代码，但影响后续联调。

**放行后的顺序**

1. 读 WSL 里实际安装的 `YOLOXHead.loss` 源码，确认正样本 mask 在 `loss_obj` 前向钩子处的形状和展开顺序。这是任务里要求用断言核对的点，必须看真实代码而不是凭记忆写。
2. 新增 `kd_instance.py` 和 `verify_instance.py`。
3. 在 WSL 跑 `verify_instance.py`，把真实命令和输出贴进报告。

如果 WSL 暂时不方便放行，也可以先只让我看源码：告诉我 mmdet 在 WSL 里的安装路径能否换一种方式读取，否则正样本顺序这块我只能写成未验证。
