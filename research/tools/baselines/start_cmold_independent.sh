#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ -n ${1:-} && $1 != --resume ]]; then
    printf '用法：bash %s [--resume]\n' "$0" >&2
    exit 2
fi

workflow_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
paper="$workflow_dir/related_work/cmold/paper.pdf"
research_dir=$(realpath -m -- "$workflow_dir/../声呐目标检测")
work_dir=$(realpath -m -- "${CMOLD_WORK_DIR:-$HOME/cmold-independent-main}")

if [[ ! -r $paper ]]; then
    printf '找不到论文原文：%s\n' "$paper" >&2
    exit 1
fi

if [[ $work_dir == "$workflow_dir" || $work_dir == "$workflow_dir/"* ||
      $work_dir == "$research_dir" || $work_dir == "$research_dir/"* ]]; then
    printf '请选择现有工作流和原研究目录之外的独立目录。\n' >&2
    exit 1
fi

mkdir -p -- "$work_dir"
cd -- "$work_dir"

if [[ ${1:-} != --resume && -n $(find . -mindepth 1 -maxdepth 1 ! -name CMOLD.pdf -print -quit) ]]; then
    printf '启动新主会话需使用干净目录：%s。继续已有独立会话请加 --resume。\n' "$work_dir" >&2
    exit 1
fi

if [[ ! -e CMOLD.pdf ]]; then
    install -m 0444 -- "$paper" CMOLD.pdf
elif ! cmp -s -- "$paper" CMOLD.pdf; then
    printf '独立目录的 CMOLD.pdf 与论文原件不一致：%s\n' "$work_dir" >&2
    exit 1
fi

if command -v codex >/dev/null; then
    codex_command=(codex)
elif command -v npx >/dev/null; then
    codex_command=(npx --yes --package=@openai/codex@latest -- codex)
else
    printf '需要本机的 Codex CLI 或 npx。\n' >&2
    exit 1
fi

session_flags=(--sandbox workspace-write --ask-for-approval on-request
    --disable multi_agent --disable multi_agent_v2
    -c 'sandbox_workspace_write.network_access=true')

if [[ ${1:-} == --resume ]]; then
    exec "${codex_command[@]}" resume --last "${session_flags[@]}"
fi

prompt=$(cat <<'PROMPT'
你是这项 CMOLD 独立复现的主 agent，全部步骤由你在本会话完成，不开子 agent。研究输入仅为当前目录的 CMOLD.pdf、用户授权的 phy 原始数据及随附原厂说明。只在独立目录保存本轮产物。不要读取旧项目的代码、标注、划分、报告、权重、结果或历史会话。

1. 先执行 ssh -i ~/.ssh/id_ed25519_win -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 asus@winhost.example.invalid hostname。确认登录后，从 Windows 侧只读定位 phy 原始数据，核对来源、录音、配对索引和原始标注，检查到同局域网 workstation.example.invalid 的 5090 工作站是否可达。记录入口、核验结果和阻塞到 access-check.md。先做所有可独立推进的只读清点和论文预审。
2. 按论文逐项列出数据准备、相机教师、声呐标注与伪标签、纯声呐基线、CMOLD、Table 5 同模态对照、Table 6 消融和可视化。区分论文明确披露、原始数据支持和待选实现。清点后汇总需要用户决定的划分、标注及质检、实现、评估、训练预算和停止条件，一次性请用户确认整套方案。正式训练只在批准后启动；test 样本仅在专项协议冻结且获得明确授权后使用。
3. 用户确认后，在本会话按冻结方案负责实施、调度和验收。由你执行需要判断的标注和质检，记录输入范围、规则、来源和不确定项，明确标注和复核是否由同一执行者完成。新歧义按已经冻结的规则处理，无法据此裁定时暂停对应分支并保留证据。使用 5090 时给本轮运行单独建目录，排队等待可用资源。用工作站已有的持久作业管理方式运行训练，记录作业标识、日志和可续跑检查点，重连时先核对原作业状态，避免重复启动。监控到各项达到验收或有明确阻塞，最后按冻结协议报告论文值、本轮实测值、差值和适用范围。
PROMPT
)

exec "${codex_command[@]}" "${session_flags[@]}" "$prompt"
