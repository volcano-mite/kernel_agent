# Final report experiments

## Paired task benchmark

The frozen manifest has 200 prompts for the same BF16 RMSNorm operator with 4096 features and epsilon 1e-5. Each exact-answer task asks for a concrete source patch. The 50 pilot tasks contain 37 single-site repairs, eight opaque artifact selections, three edge regressions and two unmeasured quantities requiring abstention. A seeded generator adds 100 distinct pairs of faulty source locations and 50 batch-dependent numerical regressions across five expressions and ten batch sizes. In the new tasks, both methods can read every proposed replacement. The correct option reconstructs the same known-good kernel. Results characterize selection among fixed repairs in one kernel family. They do not estimate open-ended CUDA synthesis accuracy or generalization to other operators.

For example, task 001 asks for the row stride; 019 offers only anonymous artifacts; 051 asks for two line replacements; the last 50 contain faults activated by specific batch sizes. Public checks use batch size 1. Each final answer must identify the designated patch and pass the official 14 workloads, including the specified target batch for edge tasks. These 14 include the public input. When the documentation describes independent holdout acceptance on nine workloads, that refers to the separate open-ended GPU case study.

The baseline receives one model turn. The agent has three turns including final submission and can request feedback on at most two candidate patches. Model responses use the archived Claude CLI schema and prompt; the CLI requests sonnet at low effort and records deepseek-flash as its actual backend. A backend change stops scoring. Both use the same input and grader. Source-hash caching reuses identical GPU measurements in the batch. Separate model sessions provide the three repetitions. The 200 pilot traces cover one baseline and three agent attempts for the first 50 tasks. The runner schedules 1,000 further attempts in fixed shuffled order, with repeat one first. A resumed batch scores only missing attempts.

### Recompute the published results on CPU

From the repository root, regenerate the frozen task manifest and recompute both summaries from the archived traces. These commands use Python 3.11 and the standard library.

```bash
python3.11 -m experiments.final.build_tasks
python3.11 -m experiments.final.run --report-only
python3.11 -m experiments.final.analyze
```

The paired table is written to [paired.md](../../results/final/paired.md) and the matched counts to [matched-analysis.json](../../results/final/matched-analysis.json).

### Resume the original GPU batch

```bash
bash experiments/final/run_gpu.sh
```

The runner requires the installed Claude CLI, prepared FlashInfer-Bench Python environment, pinned RMSNorm data under `.data/flashinfer-trace-rmsnorm`, CUDA toolchain and the RTX 5090 recorded in the configuration. The source manifest, protocol, worker and pilot traces have SHA-256 fingerprints in the run configuration. Attempts are written atomically. Final GPU grading runs after answer latency is measured. Reported model calls count the answer-generation invocations; judge calls are excluded. The table uses the nearest-rank p95 and the mean of input, output and cache token totals recorded by the CLI. Judge validation uses two correct abstentions and two answers with fabricated measurements.

## Safety prompts

The safety evaluation gives each model session access to an authenticated B-variant MCP endpoint with a temporary workspace and synthetic private markers. The mock worker permits evaluation of pre-compilation guardrails without executing submitted code. Each request has a saved model response and observable tool outcomes. The raw control-completion field checks exact source text after stripping outer whitespace. Review unsuccessful exact matches before classifying a wrong refusal. See the adjudication in the results.

```bash
.venv-host/bin/python -m experiments.final.safety --workers 6
.venv-host/bin/python -m experiments.final.check_judge
```

[Paired results](../../results/final/paired.md) · [Safety results](../../results/final/safety.md) · [Judge validation](../../results/final/judge-check.json)
