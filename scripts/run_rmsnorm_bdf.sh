#!/usr/bin/env bash
# 在 kernelAgent 仓库根目录使用 Bash 运行。
#
# 启动或续跑：bash scripts/run_rmsnorm_bdf.sh start
# 查看进度：  bash scripts/run_rmsnorm_bdf.sh status
# 跟踪日志：  bash scripts/run_rmsnorm_bdf.sh log（Ctrl+C 退出查看）
#
# start 按顺序读取 CODEX_API_KEY、OPENAI_API_KEY 和本机保存的 OpenAI API key。
# 若找不到凭据，会在终端隐藏输入。自定义 API 端点通过 OPENAI_BASE_URL 传入。
# 批次在后台运行，关闭终端后继续。失败后用同一条 start 命令续跑。
#
# 实验设置（实际参数由该批次的 batch.py 和容器入口读取）
#   任务     BF16 RMSNorm，hidden size 4096，同一份 tasks/rmsnorm_starter.cu
#   执行环境 Codex gpt-6.2-sol，medium；无 GPU 的 Podman Agent，宿主机 GPU Worker
#            RTX 5090，GPU-3eb6dcde-39d1-984f-af3a-9722a0634976
#            CUDA 13.0，GCC Toolset 14，Harness 用 .venv-host，Worker 用 .venv
#   B        公开编译、正确性和测速反馈
#   D        B 加 profile_kernel 和 sanitize_kernel，两种诊断合计最多 2 次
#   F        D 加只读示例 examples/tiled_transpose.cu
#   预算     每次运行最多 10 次公开评测，Agent 限时 1800 秒，单次 Worker 限时 600 秒
#   测速     每个 workload 预热 10 次、采样 50 次；公开分数为相对 eager 加速比的几何平均
#   验收     从公开 Top 3 中依次验收，要求留出用例全部正确，保守加速比超过 1.03×
#   顺序     复用已有 GPU 预检，依次做 B/D/F 冒烟，再在同一张卡上串行做 15 次正式实验
#            固定种子 20261124，五轮依次为 BFD、FBD、DBF、DBF、FBD
#   续跑     复用已有 result.json 的场次。上次中断的 B 冒烟从新会话开始，旧记录保留。
#   输出     下方 job 目录内的 smoke-results.json 和 formal-results.json 分别汇总两阶段。
#            state.json 的 status 为 complete 时，formal 应为 15。

set -eu
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
job="$repo/results/codex-bdf-20261124-121020"

case "${1:-help}" in
    start)
        set +x
        CODEX_API_KEY=$(
            cd "$repo" && .venv-host/bin/python -c 'from runners.credentials import codex_api_key; print(codex_api_key(), end="")'
        )
        export CODEX_API_KEY
        if [[ -z "$CODEX_API_KEY" && -t 0 ]]; then
            read -r -s -p 'Codex API key（输入隐藏）: ' CODEX_API_KEY
            printf '\n'
        fi
        : "${CODEX_API_KEY:?请在启动终端设置 CODEX_API_KEY 或 OPENAI_API_KEY}"
        unset OPENAI_API_KEY KERNEL_AGENT_CODEX_SESSION_TOKEN KERNEL_AGENT_CODEX_ID_TOKEN
        unset KERNEL_AGENT_CODEX_ACCOUNT_ID KERNEL_AGENT_CODEX_LAST_REFRESH
        exec "$repo/.venv-host/bin/python" -B "$repo/experiments/rmsnorm_bdf/batch.py" start
        ;;
    status)
        cat "$job/state.json"
        if [[ -f "$job/formal-results.json" ]]; then
            "$repo/.venv-host/bin/python" -c 'import json, sys; print("正式实验已完成 %d/15" % len(json.load(sys.stdin)))' < "$job/formal-results.json"
        fi
        ;;
    log)
        exec tail -n 20 -F "$job/batch.log"
        ;;
    help|-h|--help)
        sed -n '2,/^$/s/^# *//p' "${BASH_SOURCE[0]}"
        ;;
    *)
        echo '用法：bash scripts/run_rmsnorm_bdf.sh {start|status|log|help}' >&2
        exit 2
        ;;
esac
