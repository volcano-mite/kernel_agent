# Kernel Agent

Kernel Agent lets a coding agent submit CUDA kernels for public GPU evaluation. The harness checks correctness and timing, then evaluates shortlisted candidates on held-out inputs.

## Final report

[Report (PDF)](docs/kernel-agent-final-report.pdf) · [LaTeX source](docs/kernel-agent-final-report.tex) · [Presentation](docs/Kernel-Agent-Presentation.pptx) · [Experiment results](docs/final-experiment-results.md)

Rebuild the paired results table and matched analysis from the saved traces with Python 3.11. Run these commands from the repository root. They work offline on a CPU.

```bash
python3.11 -m experiments.final.run --report-only
python3.11 -m experiments.final.analyze
```

The report compares one-shot and feedback-assisted repairs across 200 RMSNorm tasks. The original GPU measurements used an RTX 5090. An RTX 5060 can run the local RMSNorm workload. The separate MoE case used a submitted CUDA kernel and the FP32 PyTorch reference on the 5090. [Benchmark protocol](experiments/final/README.md) · [RTX 5060 RMSNorm decision](results/dc718f7f370944bd9948a46b1796f4ac/acceptance/decision.json) · [RTX 5090 MoE decision](results/29da211f90cc473488477c8f2baa3af8/acceptance/decision.json)

## Repository map

| Directory | Contents |
| --- | --- |
| [harness](harness), [runners](runners) | Evaluation, GPU workers, independent acceptance and agent execution |
| [tasks](tasks), [examples](examples) | Operator definitions, workload manifests, CUDA starters and reference kernels |
| [experiments/final](experiments/final) | Task generator, paired benchmark, safety evaluation and analysis |
| [results/final](results/final) | Saved attempts, pilot traces, safety records and report tables |
| [dashboard](dashboard), [scripts](scripts) | Live monitoring, recorded replays and launch scripts |
| [docs](docs), [tests](tests) | Report, slides, system design and regression tests |

## Monitor run status

```bash
tmux new-session -d -s kernel-dashboard \
  'exec python3.11 -m dashboard serve --host 127.0.0.1 --port 8080'
```

For a remote host, run `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` on your laptop. Select your experiment when it appears in the run list. Stop the server with `tmux kill-session -t kernel-dashboard`. [Open dashboard](http://127.0.0.1:8080)

## One-time setup

```bash
uv venv --python 3.11 .venv-host
uv pip install --python .venv-host/bin/python -r requirements-host.txt
podman build -f runners/Containerfile -t kernel-agent:local .
```

Export `CODEX_API_KEY` or `OPENAI_API_KEY`, or save an OpenAI key once with `.venv-host/bin/python -m runners.credentials`. The host needs Bubblewrap, CUDA build tools, and a GPU Python environment with PyTorch and FlashInfer.

## Run an Agent on a GPU

Copy this command and edit the flags. Change `-i 0` to select a GPU. B uses public evaluations, D adds sanitizer and profiler, and F adds CUDA examples to D. D/F need GPU performance counter access.

```bash
.venv-host/bin/python -m harness run --backend gpu --gpu-worker host \
  --gpu-uuid "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" \
  --gpu-worker-python .venv/bin/python --agent-image kernel-agent:local \
  --agent codex --model gpt-6.2-sol --variant B \
  --evaluation-budget 10 --agent-timeout 1800 --worker-timeout 600 \
  --warmups 10 --samples 50
```

For the official RMSNorm inputs and FlashInfer scoring, add `--protocol flashinfer-bench`. Install the pinned evaluator in the GPU Worker environment first.

```bash
uv pip install --python .venv/bin/python 'flashinfer-bench @ git+https://github.com/flashinfer-ai/flashinfer-bench.git@15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee'
```

[More flags](harness/__main__.py) · [Dashboard and CPU demo](dashboard/README.md)

Sync and inspect the pinned upstream task catalog with `.venv-host/bin/python -m tasks.trace_catalog sync` and `.venv-host/bin/python -m tasks.trace_catalog list`. The catalog includes definitions with and without published workloads.
