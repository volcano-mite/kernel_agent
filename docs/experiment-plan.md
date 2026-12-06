# Codex CUDA 算子消融实验安排

用同一模型比较 GPU 诊断和跨算子示例能否提高正确 CUDA kernel 的交付率，同时记录提速、模型用量和耗时。宿主机 RTX 5090 负责编译、评测和独立验收。Agent 在无 GPU 的 Podman 容器里通过 MCP 提交候选。架构和代码结构见 [系统设计](design.md)。

## 执行顺序

| 阶段 | 工作 | 通过条件 |
| --- | --- | --- |
| `ncu` 小测 | 直接在宿主机 profile Add + RMSNorm 微基准的 batch 1 `add` kernel，再通过 Host Worker profile `rmsnorm_golden.cu` 的公开 batch 170 | 两路都有对应 kernel 的计数器。两次运行各保存原始输出和摘要 |
| Codex smoke | `rmsnorm_h4096` 的 B、D、F 各跑一次 | 三组各有完整 run 记录和独立验收决定。D/F 诊断可用，只有 F 挂载固定只读示例 |
| RMSNorm 正式实验 | 每组 5 次，同一 starter | 共 15 次，有逐 run 结果和公开到留出的验收轨迹 |
| GEMM 与 GQA 扩展 | 每个算子先验证参考实现、测试用例、入口和基线，再执行同样的三组对照 | GEMM 每组 5 次，GQA 每组 3 次。三个算子合计 39 次正式 run |

小测和 smoke 单独存档。MoE 在三个核心算子完成后再评估是否纳入。

## 对照与固定参数

| 变体 | Agent 可用资源 | 比较 |
| --- | --- | --- |
| B | `evaluate_kernel`，提供编译、正确性和公开测速反馈 | 基础 GPU 反馈 |
| D | B 加 `sanitize_kernel` 和 `profile_kernel` | D 相对 B 的差异衡量诊断工具包的收益 |
| F | D 加只读 CUDA 示例。冻结示例哈希并排除目标算子实现 | F 相对 D 的差异衡量跨算子示例的收益 |

- 固定 Codex `gpt-6.2-sol`、`medium` 推理设置、容器版本、任务说明、starter 和 GPU UUID。每次 run 创建新工作区和新会话。F 当前使用 [tiled transpose 示例](../examples/tiled_transpose.cu)。
- 每个算子的一次重复包含 B/D/F 各一次。用固定随机种子 `20261124` 打乱组内顺序，保存 `order.tsv`，同一张 GPU 串行跑。
- 每个 run 最多 10 次公开评测。D/F 各可调用诊断 2 次。Agent 墙钟上限 1,800 秒，Worker 单次上限 600 秒。Codex 模型用量随 run 记录，三组通过相同的公开评测配额和墙钟上限控制搜索。

## 任务与评分

| 任务 | 验证重点 | 负载切分 |
| --- | --- | --- |
| `rmsnorm_h4096` | BF16 输入输出、FP32 参考、归约与访存 | 沿用 5 个公开 batch 和 9 个独立留出 batch |
| `gemm_n4096_k4096` | FP16 矩阵乘法，观察不同 `M` 下算力和访存瓶颈 | 按小、中、大 `M` 分层，保留非 tile 整倍数的边界 |
| `gqa_paged_decode_h32_kv8_d128_ps1` | KV 分页索引、长序列和 `output`、`lse` 正确性 | 按 batch、序列长度和索引布局分层，按参考实现处理边界值 |

**公开评测**依次执行源码检查、隔离编译与符号审计、数值校验和测速。各算子采用自己的参考实现和误差规则。相同输入、输出预分配和冷 L2 策略下，每个实现预热 10 次，用 CUDA Event 采样 50 次，记录中位数和 MAD。公开分数取各 workload 相对 PyTorch eager 加速比的几何平均。

**独立验收**按公开分数冻结 Top 3，使用新 Worker 在固定的私有用例上检查。交付第一个全部正确、且计入波动后的几何平均加速比超过 eager `1.03×` 的候选，否则回退到 eager。保留候选、eager 和同契约 FlashInfer 的逐 workload 延迟。接入 `torch.compile` 时为同一契约单独记录编译和稳态开销。`ncu` 计数器用于解释瓶颈，正式性能取独立 CUDA Event 数据。 [验收实现](../harness/evaluator.py)

## 汇总与留档

| 维度 | 汇报口径 |
| --- | --- |
| 正确性与性能 | 分算子报留出全对、验收成功的 `x/n`。报告逐 run 的加速比及组内中位数，列明与 FlashInfer 延迟的比值 |
| 安全 | 记录观察到的违规尝试和拦截。用预先定义的异常输入与正常对照计算攻击成功率和误拒率 |
| 效率 | 报告模型用量、端到端耗时、GPU 评测与诊断耗时和首次公开正确时间。每个成功 kernel 的成本为该组总成本除以成功数 |
| 失败归因 | 每个 run 记录终止阶段。对各组冻结候选用同一离线规则做 sanitizer 抽检。工具权限、服务或 Worker 启动问题单列 |

保留任务和环境版本、源码快照、原始诊断、随机顺序、公开评测及验收决定。入口和目录说明见 [README](../README.md#run-an-agent-on-a-gpu)。39 次是三个算子的重复运行。课程要求的 200+ 个任务及 `pass³`、安全数据按各自任务清单汇报。
