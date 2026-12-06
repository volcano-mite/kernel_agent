# 用 API key 运行 Codex 的 RMSNorm 实验

本项目由 Python 启动 **Codex CLI 的 `codex exec` 子进程**。CLI 在 Podman 容器内向模型发请求、修改工作区里的 `rmsnorm.cu`，并通过 MCP 调用 `evaluate_kernel`。宿主机 GPU Worker 负责编译、校验和测速。Codex 收到评测结果后可以继续改代码，最后由实验框架独立验收候选内核。[Runner 实现](../runners/agent.py)

## 启动或续跑

在实验宿主机的 Bash 终端执行：

```bash
cd /home/ryanhou/kernelAgent
bash scripts/run_rmsnorm_bdf.sh start
```

脚本优先读取当前终端的 `CODEX_API_KEY`，其次读取 `OPENAI_API_KEY`。如果两者都为空，脚本会尝试读取本机为 OpenAI 官方端点保存的凭据。你可以先运行 `.venv-host/bin/python -m runners.credentials`，隐藏输入一次。未找到凭据时，批次脚本也会在交互终端提示输入。脚本将选中的密钥以 `CODEX_API_KEY` 传给容器内的 CLI。使用自定义 API 端点时，在同一终端预先设置 `OPENAI_BASE_URL`。[启动脚本](../scripts/run_rmsnorm_bdf.sh)

上次 B 组冒烟测试触发了 ChatGPT 用量限制，因为直接启动的 `batch.py` 在缺少 API key 时会读取本机 ChatGPT 登录会话。上面的启动脚本会先检查密钥，再启动后台批次。中断后再次执行同一条 `start` 命令，批次会复用已完成的预检和场次，为未完成的场次创建新会话，并保留之前的尝试记录。[批处理逻辑](../experiments/rmsnorm_bdf/batch.py)

## 查看进度和结果

```bash
bash scripts/run_rmsnorm_bdf.sh status   # 查看当前阶段和已落盘的正式实验进度
bash scripts/run_rmsnorm_bdf.sh log      # 实时跟踪日志，按 Ctrl+C 退出查看
bash scripts/run_rmsnorm_bdf.sh help     # 查看实验参数和命令说明
```

批次目录为 `results/codex-bdf-20261124-121020/`。`smoke-results.json` 在三组冒烟测试结束后写入，`formal-results.json` 在每次正式实验结束后更新。整批完成时，`state.json` 会显示 `"status": "complete"` 和 `"formal": 15`。

## 本批实验设置

| 项目 | 设置 |
| --- | --- |
| 任务和环境 | BF16 RMSNorm，隐藏维度 4096。三组使用相同的 starter、RTX 5090 和 `gpt-6.2-sol`，推理强度为 `medium` |
| 三组对照 | B 使用公开评测反馈。D 增加 profiler 和 sanitizer。F 在 D 的基础上增加只读示例 `examples/tiled_transpose.cu` |
| 运行顺序 | 先做 B、D、F 各一次冒烟测试，再串行做 5 轮正式实验，每组共 5 次。随机种子为 `20261124` |
| 每次运行的预算 | 最多 10 次公开评测，D/F 的两种诊断合计最多 2 次。Agent 限时 1800 秒，单次 Worker 限时 600 秒 |
| 测速和验收 | 每个负载预热 10 次、采样 50 次。按公开成绩取前 3 个候选，依次在留出用例上独立验收。通过条件为全部正确，且相对 PyTorch eager 的保守加速比超过 1.03× |
