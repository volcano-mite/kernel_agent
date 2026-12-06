# Kernel Agent 评测反馈系统设计

每次 run 选用 Claude Code 或 Codex，在无 GPU 的工作区修改 CUDA C++ 候选。宿主机在单张 NVIDIA GPU 上完成公开评测和独立验收。当前 `harness init/run` 固定创建 `rmsnorm_h4096` 工作区，可选 `local` 或 `flashinfer-bench` 协议。两者回答不同的实验问题，报告加速比时须注明基线。 [CLI 入口](../harness/__main__.py)

## 系统架构

![无 GPU 的 Agent 容器经 MCP 提交候选源码，宿主机评测并回传结果，会话结束后执行独立验收。](figure/kernel-agent-framework-v9.png)

| 组件 | 职责 |
| --- | --- |
| [Run 启动器](../harness/__main__.py) | 创建工作区，保存 Agent、模型、后端、变体和预算。 |
| [Agent Runner](../runners/agent.py) | 在无 GPU 容器中启动 `claude -p` 或 `codex exec`。Agent 编辑 `rmsnorm.cu`，根据 MCP 反馈迭代。 |
| [Kernel Harness](../harness/evaluator.py) | 校验权限与配额，调度评测，管理快照、排名和验收。 |
| [GPU Worker](../harness/gpu_worker.py) | 每次评测启动独立进程，通过标准输入读取请求、标准输出返回结果 JSON。 |
| [只读看板](../dashboard/README.md) | 轮询 run 快照，展示 Agent 活动、公开排名、源码差异和验收决定，支持回放。 |

Agent 容器挂载本次工作区，并访问模型服务和带鉴权的 MCP。宿主机 MCP 仅监听回环地址，Runner 为容器将 MCP URL 中的回环地址改为 `host.containers.internal`，并注入 run 的 Bearer 令牌。两种 Agent 共用 Streamable HTTP 和评测协议。 [MCP 服务](../harness/mcp_server.py) · [Codex 非交互模式](https://learn.chatgpt.com/docs/non-interactive-mode) · [Claude Code 非交互模式](https://code.claude.com/docs/en/headless)

## 宿主机 Worker 模式

| Run 选项 | 执行方式 |
| --- | --- |
| `--backend mock` | CPU Mock，复用 MCP 和评测 JSON，用于无卡联调。 |
| `--backend gpu --gpu-worker host` | 宿主机子进程直接访问指定 UUID 的 GPU。 |
| `--backend gpu --gpu-worker podman` | 通过 Podman CDI 透传 GPU，由 `--gpu-image` 指定镜像。默认和旧 run 均使用此模式。 |

Worker 模式写入 run 配置，`serve`、`evaluate` 和 `accept` 都按该配置调度。同一宿主机账户下，公开评测、诊断和验收共用按 GPU UUID 建立的设备锁。 [Worker 启动器](../harness/worker.py)

宿主机模式用 Bubblewrap 启动 `python -m harness.gpu_worker`。Worker 在独立用户、PID 和网络命名空间内运行，使用映射到普通 Harness 账户的 UID/GID 65534、只读运行时、独立临时目录和环境变量白名单。启动器仅挂载所选 GPU 及必要驱动设备，并将卡映射为 `cuda:0`。私有用例清单与完整记录由宿主机管理。 [宿主机启动器](../harness/host_worker.py)

## 提交候选与返回反馈

`evaluate_kernel(run_id, source)` 接收完整的 UTF-8 CUDA 源码，上限 128 KiB。Harness 先按源码哈希归档不可变快照，再将快照与本次用例送入 Worker。 [快照存储](../harness/results.py)

GPU 和 CPU Mock 在同一次调用中返回公开 JSON，包含 `candidate_id`、`backend`、`status`、逐用例结果或失败摘要。正确且完成 GPU 实测的候选才获得分数，反馈可带上 `best_candidate_id`。完整记录保存在 `results/`。 [公开反馈字段](../harness/feedback.py)

### 本地协议的四阶段 GPU 评测

`rmsnorm_h4096` 使用 BF16 输入和输出，参考实现按 FP32 计算，`hidden_size=4096`，`eps=1e-5`。候选入口为 `rmsnorm.cu::run`，公开用例覆盖多种 batch 大小。 [任务定义](../tasks/rmsnorm.py)

1. **静态检查**校验源码、入口和依赖规则，拒绝调用现成算子。
2. **隔离编译**运行 `nvcc`，检查编译产物的符号，保存编译日志和 `ptxas` 的寄存器、spill、静态 shared memory 数据。
3. **正确性验证**检查形状、dtype 和数值容差，返回失败用例及误差摘要。
4. **性能测量**统一候选与基线的预分配、预热和缓存策略。计时前冲刷 L2，用 CUDA Event 采样并记录中位数和波动。公开排名按相对 PyTorch eager 加速比的几何平均值计算。

失败返回对应状态，例如 `rejected`、`compile_error`、`runtime_error` 或 `wrong_answer`。候选执行超时记为 `timeout`。`--worker-timeout` 从 Worker 启动起算，启动失败、失联或外层超时无结果时记为 `infrastructure_error` 并释放评测额度。超时后先回收任务和子进程，再检查设备健康。

## B/D/F 实验变体

| 变体 | Agent 可用资源 |
| --- | --- |
| B | `evaluate_kernel` 提供编译、正确性和测速反馈。 |
| D | B 加 `sanitize_kernel` 和 `profile_kernel`，对归档候选返回 Compute Sanitizer 与 Nsight Compute 摘要。 |
| F | D 加只读跨算子 CUDA 示例，人工筛选时排除目标算子实现。 |

Harness 按 run 授权，基础评测独立测量正式延迟。B/D/F 对照固定 Agent、模型、任务、起点和预算，分别记录模型用量、GPU 评测耗时和诊断耗时。

## 独立验收

搜索使用 5 个公开 batch。结束后，Harness 按公开分数冻结 Top-K（默认 3），依次用新 Worker 在 9 个留出 batch 上复测。分数是各用例「基线延迟 / 候选延迟」的几何平均。首个全部正确且保守加速比严格超过门槛（默认 1.03×）的候选交付；若全部落选，则交付该协议的基线。 [用例划分](../tasks/rmsnorm.py) · [排名与验收](../harness/evaluator.py)

| 当前 CLI 协议 | 公开排名与留出验收 |
| --- | --- |
| `local`（默认） | 与 PyTorch eager 比较。留出时每个用例用 eager 中位延迟减去两倍 MAD，除以候选中位延迟加上两倍 MAD，再聚合。留出记录同时提供同一 `eps` 的 FlashInfer 延迟。 |
| `flashinfer-bench`（GPU） | 创建 run 前在冻结的 workload 上将同一 FlashInfer 基线测两次（A/A），记录最大绝对对数速度比作为噪声。公开排名使用 FlashInfer 加速比，留出时将几何平均乘以 `exp(-aa_noise_log)`。每次请求校验输入、评测器和设备的比较标识 `comparison_id`。 |

FlashInfer-Bench 使用固定版本的任务定义、workload UUID 和写入预分配输出的 RMSNorm 基线。比较两次 run 时先核对协议、主基线和比较标识，再核对 Agent、starter 和预算。 [基线与比较标识](../tasks/flashinfer_bench.py) · [FlashInfer Worker](../harness/fib_worker.py)

### 与 FlashInfer-Bench 对接

把 FlashInfer-Bench 放在 GPU Worker 内。Agent 继续通过 MCP 提交源码，Harness 管理预算、诊断权限和私有验收。上游 Python API 负责执行每个 workload 并产出标准 Trace。这样，同一个候选既能参加 B/D/F 实验，也能用上游工具读回结果。 [上游数据规范](https://bench.flashinfer.ai/docs/flashinfer-trace) · [上游 Python 接口](https://bench.flashinfer.ai/docs/start/quickstart)

| 上游对象 | 在 Kernel Agent 中的用途 |
| --- | --- |
| Definition、Workload | 初始化时从固定的 FlashInfer-Trace 版本读取张量契约、参考实现、输入来源与 workload UUID。由 Harness 决定公开和留出的划分。 |
| Solution | Worker 将 Agent 的 CUDA 快照和 Harness 提供的 `binding.cpp::run` 封装为一个 Solution，将同契约的库实现封装为另一个 Solution。 |
| TraceSet、Benchmark | Worker 按阶段构造 TraceSet，在同一 workload 上测两个 Solution。当前固定版本使用 `Benchmark.run_all(dump_traces=False)`，原始 Trace 随 evaluation 归档。 |
| Trace | 用 workload UUID 和 Solution 名配对。上游延迟单位为 ms，反馈统一为 µs；本项目的库加速比取两条 Trace 的实测延迟之比。公开 Trace 可供离线分析，留出 Trace 归宿主机验收。 |

**互操作验证。** 使用固定版本 `15618a67` 的 `TraceSet.from_path`，从归档的 RMSNorm 公开评测临时还原了 1 个 Definition、5 个 Workload、2 个 Solution 和 10 条 Trace，逐项核对了全部 workload 与实现的组合。这验证了数据格式。下一项真机验证用同一份 Solution 在原生上游 runner 与本地 Worker 各跑一次，对齐设备、采样、数值容差和基线，核对正确性与逐 workload 延迟。当前 Worker 替换了上游隔离 runner 的私有入口，以接入编译审计和输出检查，升级依赖时需要重做这项验证。 [本地适配](../harness/fib_worker.py) · [验证所用评测](../results/8b7dd237e20d482da142ec2960c5c75b/evaluations/34f203cf5adc4de9a08483aa1104b952.json)

**扩算子前先核对契约。** RMSNorm 定义要求 `eps=1e-5`，固定数据集中的示例 wrapper 使用 `1e-6`，本地已适配 epsilon 和输出预分配。GEMM 的差异更大：早期本地模板 `gemm_n4096_k4096` 计算 `A @ B`，固定上游定义计算 `A @ B.T`。因为 N 和 K 都是 4096，仅检查形状无法发现这个差异。接入官方 GEMM 时应使用上游 reference、非对称 B 和相同存储布局验证候选，给历史本地数据保留原契约和基线。分页 GQA 还需把本阶段的页表文件按哈希挂入 Worker，并同时校验 output 和 LSE。 [本地任务契约](../tasks/catalog.py) · [上游 GEMM 定义](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/blob/da915083d4c7c5e61aa3005e3d17ae488e0fc71c/definitions/gemm/gemm_n4096_k4096.json) · [RMSNorm 原始 wrapper](../tasks/flashinfer_bench/flashinfer_wrapper_2e27cd.json)

## 代码结构

```text
kernel-agent/
├── tasks/
│   ├── rmsnorm.py           # 默认任务的工作区与公开、留出用例
│   ├── catalog.py           # 各算子的接口、用例划分和源码模板
│   └── flashinfer_bench.py  # 协议清单、基线适配与比较标识
├── harness/
│   ├── __main__.py           # 初始化 run、服务启动与 Worker 选择
│   ├── evaluator.py         # 规则检查、配额、Worker 调度与验收
│   ├── worker.py            # Worker 调度、设备锁和故障恢复
│   ├── host_worker.py       # 宿主机隔离启动、CUDA 环境和设备挂载
│   ├── gpu_worker.py        # 隔离编译、正确性检查与测速
│   ├── fib_worker.py        # 固定版本 FlashInfer-Bench 的执行与结果转换
│   ├── paired_worker.py     # benchmark-v1 配对测量，待接入主流程
│   ├── mock_worker.py       # CPU 模拟后端
│   ├── diagnostics.py       # sanitizer 与 ncu 摘要
│   ├── results.py           # 候选快照、请求状态与评测历史
│   ├── feedback.py          # 精简诊断与性能反馈
│   └── mcp_server.py        # MCP 鉴权、接单与反馈
├── runners/                 # Agent 启动、MCP 客户端配置与日志
├── examples/                # F 的跨算子 CUDA 示例
├── dashboard/               # 只读 HTTP 服务、快照和回放界面
└── results/                 # 每个 run 的源码快照、评测结果和最终交付
```

## 启动与验证

使用 `python -m harness run` 一键启动。 [依赖和镜像构建](../README.md#one-time-setup) · [GPU 运行命令](../README.md#run-an-agent-on-a-gpu)

分开联调时，先在宿主机创建 run，再将输出中的 `run_id` 设为 `RUN_ID` 后启动服务。

```bash
python -m harness init --agent codex --model "$MODEL" --backend gpu \
  --gpu-worker host --gpu-uuid "$GPU_UUID" --gpu-worker-python "$GPU_WORKER_PYTHON"
python -m harness serve "$RUN_ID" --port 8000
```

在另一终端设置同一个 `RUN_ID`，将 `init` 返回的 `token` 导出为 `KERNEL_AGENT_MCP_TOKEN`，然后启动 Agent。

```bash
python -m runners --backend codex --model "$MODEL" --image kernel-agent:local \
  --run-id "$RUN_ID" --mcp-url http://127.0.0.1:8000/mcp --timeout 900 \
  --workspace "results/$RUN_ID/workspace" --log-dir "results/$RUN_ID/agent"
```

会话结束后关闭 `serve`，再运行 `python -m harness accept "$RUN_ID"`。连接异常时检查 `host.containers.internal:8000/mcp` 和 run 令牌。Worker 初始化异常时检查 GPU UUID、账户权限和 CUDA 环境。

## 实验进展（2026-11-30）

- **诊断已在真机验证。** 宿主机 batch 1 的 Add 和 Host Worker batch 170 的 RMSNorm 都有对应 kernel 的 Nsight Compute 计数器。11 月 24 日的 RMSNorm B/D/F 批次已通过预检，最后保存的状态停在 B 组 smoke，Harness 未返回结果，批次尚无正式汇总。 [计数器](../results/ncu-smoke-20261124-122642/summary.json) · [预检决定](../results/evidence/codex-bdf-20261124-121020/preflight.done.json) · [批次状态](../results/evidence/codex-bdf-20261124-121020/state.json)
- **已有单次验收记录。** 一次本地 RMSNorm 相对 eager 的留出加速比为 6.98×，一次 FlashInfer-Bench RMSNorm 回退到 FlashInfer。另一次单输出 fused Add + RMSNorm 相对其 FlashInfer 适配基线通过验收，整体为 1.031×，最慢的相对表现仅为 0.495×。这说明汇总表需要同时显示几何平均和最差 workload。 [本地 RMSNorm](../results/e8c125d47fb84e75b7b61d602d0d79c3/acceptance/decision.json) · [FlashInfer RMSNorm](../results/8b7dd237e20d482da142ec2960c5c75b/acceptance/decision.json) · [fused 验收](../results/5368ea3c886542059d431ae3d7b549fe/acceptance/decision.json)
- **算子支持范围。** 当前 CLI 可启动 RMSNorm 和 MoE。分页 GQA 保留了历史验收记录。多宽度归一化与 GQA 的用例清单、基线及 `benchmark-v1` 独立计时组件可供检查。 [任务目录](../tasks/catalog.py) · [GQA 历史决定](../results/ab4f3cd3133f4504b748d04f938f19df/acceptance/decision.json) · [v1 回归测试](../tests/test_benchmark_v1.py)

### 从看板启动 MoE 实验

本地看板支持从目录选择 DeepSeek FP8 分块缩放 MoE。该定义包含 256 个全局专家和 32 个本地专家，每个 token 路由到 8 个专家。19 条官方 workload 按序列长度升序交替划分，10 条公开、9 条留出。操作者可选公开输入子集；同一 B/D/F 批次共享输入和基线。宿主机校验固定版本路由文件的 SHA-256，Worker 仅挂载本阶段所需文件。

官方 FlashInfer 实现面向 B200。RTX 5090 可选择 PyTorch FP32 参考实现作为主基线，运行记录保存实际基线名称。看板在预检期间显示批次状态，在创建 run 后打开对应详情。静态导出与网络公开部署用于只读浏览。 [看板操作](../dashboard/README.md#launch-a-moe-experiment)

## 下一步规划

| 顺序 | 工作 | 验收条件 |
| --- | --- | --- |
| 1a. 复现上游 RMSNorm | 先用现有 golden 和适配后的 FlashInfer 基线在两套 runner 上跑相同的 5 个公开 workload，无需启动 Agent。 | 每侧各有 10 条可读 Trace。核对同 UUID、同实现的正确性、延迟单位与基线，逐项记录超出 A/A 噪声的差异。 |
| 1b. 接通任务与协议 | 从任务目录生成工作区和用例，把所选任务、协议和绑定传到 Worker。为本项目的 v1 接入配对测量，按冻结的输入、顺序和采样参数执行。 | 现有 RMSNorm 默认入口和旧 run 仍可读取。v1 的 4 项回归全部通过，包括拒绝自定义采样、仅复测公开第一名，以及确认某 workload 低于 0.98× 时回退。看板排名与验收入围记录一致。 |
| 2. 恢复 RMSNorm B/D/F smoke | 保留失败尝试，核对批次清单与当前实现。版本相符时续跑，版本有变化时新建批次。在同一 GPU、同一 starter 和预算下按原实验计划使用 `local`，另存 v1 的 GPU 验证。 | B/D/F 各有 Agent 结果、公开评测和独立决定（交付或回退）。D/F 有可用诊断，F 的只读示例哈希可核对。v1 单独留存 A/A、逐 workload 速度比和最终决定。 |
| 3. 完成正式对照，再扩算子 | RMSNorm 按冻结顺序跑 5 轮 B/D/F。随后为 GEMM 和 GQA 分别验证 starter、golden、GPU 绑定和任务基线；GQA 额外核验页表、输出及 LSE。 | RMSNorm 有 15 条正式记录，逐组报告留出通过数/总数、加速比、用量和耗时。扩展任务各完成一轮端到端验证，注明协议与基线后，再执行 GEMM 15 次和 GQA 9 次的计划。 |

GPU 评测由一人负责协议接入、真机验证和批次执行；看板与报告可由另一人用已有 run 并行核对，重点展示主基线、最差 workload 与回退决定。正式统计按任务和协议分别汇总，分母只含该批次预定的正式场次。 [实验参数与汇报口径](experiment-plan.md) · [批次操作](codex-api-run.md)

## 后续扩展

### 队列与重试计划

- 按 run 建有界 FIFO。在鉴权后检查提交频率、总量和容量，原子入队并预留评测额度。一个消费者按序调度，验收前处理完已接收的请求。
- 持久化 `(run_id, request_id)`、队列顺序、状态和结果。相同 ID 和源码重试时等待原请求或取回结果，绑定不同源码时拒绝，省略 ID 时由服务生成。新 ID 可主动复测。公开反馈增加 `run_id`、`request_id` 和入队到调度的 `queue_wait_s`。
- 启动 Worker 前记录运行状态和任务标识。重启时复核并回收旧任务，将未确认完成的任务记为 `infrastructure_error`，继续处理排队请求。

### 其他扩展

- MCP 网络受限时，每个 run 可挂载可写的 `inbox/` 与只读的 `outbox/`。请求和结果通过原子重命名交接，宿主机拒绝链接与非普通文件，并校验长度、run 和令牌。
- 外层进化搜索维护 Top-K 和多条优化分支。支持 Agent 后端热插拔及 Triton、CUDA 候选混跑。
- 从硬件计数器生成 `actionable_hint`，并用 `query_idiom` 按瓶颈检索跨算子范式。
