# Kernel Agent Dashboard

A web dashboard over `results/<run_id>/`. It shows the agent's
conversation and commands, every public evaluation with per-case speedups and
`ptxas` stats, the public leaderboard, the independent hold-out acceptance
(candidate vs PyTorch eager vs FlashInfer), and a diff of each candidate against
the starter kernel. It also has a **step-by-step replay** for presenting a
finished run in class.

- **No dependencies.** Python 3.9+ standard library and one HTML file (no CDN), so
  it runs offline and on any platform.
- **Read-only, with a field whitelist.** Tokens, case seeds, hold-out case lists,
  host paths, worker environments and full tool-request sources never reach
  the browser (see `dashboard/data.py`; `tests/test_dashboard.py` checks this).
- **Live runs.** The run list refreshes every 2 s and the selected active run
  refreshes every 500 ms. ETags skip unchanged responses.
- **Operator catalog.** Use **Operator catalog** to browse official tensor shapes, dtypes, and workload parameters. Sync the source data with `.venv-host/bin/python -m tasks.trace_catalog sync`.

## Launch a MoE experiment

Open **New experiment** on the GPU host dashboard, or choose **Operator catalog → moe → With official inputs → Configure experiment**. The supported DeepSeek FP8 definition has 19 official workloads. The dashboard sorts them by sequence length and alternates them into 10 public inputs and 9 hold-outs. You can select a subset of the public inputs. A B/D/F comparison reuses the selection and runs the variants sequentially.

On RTX 5090 select **PyTorch reference · FP32**. The upstream FlashInfer solution targets B200. The run records its actual baseline, split, revision and timing. MoE defaults to one trial, one warmup and three samples. The host fetches and verifies the pinned routing tensors on first use. **Start experiment** runs the host Harness, then opens the run for monitoring. Preparation and launch errors appear above the run details.

Local launches use the host and GPU environments, agent image and saved Codex credentials described in the [repository setup](../README.md#one-time-setup). Host GPU discovery and submission are available on a loopback-bound server. Network-bound deployments and static exports support browsing and replay.

To evaluate the [native CUDA MoE implementation](../tasks/moe_golden.cu) directly on the project's RTX 5090 host, run the following from the repository root. The first command freezes the 10 public and 9 hold-out workloads and checks the FP32 baseline. The next two commands evaluate the CUDA source and perform independent acceptance.

```bash
export CC=/opt/rh/gcc-toolset-14/root/usr/bin/gcc
export CXX=/opt/rh/gcc-toolset-14/root/usr/bin/g++
moe_run=$(.venv-host/bin/python -m harness init \
  --task moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048 \
  --protocol flashinfer-bench --baseline pytorch_reference \
  --backend gpu --gpu-worker host --gpu-worker-python .venv/bin/python \
  --gpu-uuid GPU-3eb6dcde-39d1-984f-af3a-9722a0634976 \
  --warmups 1 --samples 3 --worker-timeout 1800 | jq -er .run_id)
.venv-host/bin/python -m harness evaluate "$moe_run" tasks/moe_golden.cu
.venv-host/bin/python -m harness accept "$moe_run"
```

## Run locally

```bash
python3 -m dashboard                 # http://localhost:8080, reads ./results
PORT=9000 python3 -m dashboard       # pick a port
python3 -m dashboard --results /path/to/results serve --port 8080
```

Open `http://localhost:8080/#run=<run_id>` to link straight to a run. Append
`&replay=1` to start the replay automatically.

### Test without an agent

You don't need an agent, a GPU or an API key:

1. **Recorded runs.** `results/` ships five real runs: a finished RTX 5090 run
   (6.98× hold-out), two CPU-mock CLI runs, an agent that failed at startup, and
   an interrupted session. Start the server and pick one from the dropdown.
2. **Simulated live run.** In a second terminal, replay the recorded GPU run into
   a new run directory in real time. The dashboard follows it live: agent
   messages and commands appear, evaluations go `pending` and then show their
   result, and acceptance runs after the agent exits.

   ```bash
   python3 -m dashboard                                  # terminal 1
   python3 -m dashboard.simulate --delay 1               # terminal 2, open the printed URL
   rm -r results/<simulated_run_id>                      # clean up afterwards
   ```

   Options: `--delay` (seconds between agent events), `--eval-seconds` (time an
   evaluation stays pending), `--source results/<run_id>` (which recording to
   replay), `--port` (only used for the printed URL).
3. **Real CPU Mock harness.** Each submission shows up as an `evaluate (CLI)` event.
   [CPU Mock commands](../docs/dashboard.md#从无卡环境开工)
4. **Tests:** `python3 -m unittest tests.test_dashboard`

### Presenting

| Key / control | Action |
| --- | --- |
| `space` or **▶ Replay** | play / pause the run from the first event |
| `→` / `←` | step forward / back one event |
| `1× 2× 4×` | replay speed |
| **⏭ Show all** / `Esc` | leave replay and show the final state |
| click a timeline event or a score dot | open its details |
| ◐ | light / dark theme |

KPIs, the score chart, the leaderboard and the acceptance panel only show what
had happened up to the current replay step.

## Deploy to a cloud platform

The dashboard image includes five recorded runs. To include another recording, add its reviewed files under `results/`, include its directory in the root `.dockerignore` allowlist and rebuild the image.

### A. Docker (Cloud Run, Render, Railway, Fly.io, Azure Container Apps, AWS App Runner)

The image honours the platform's `$PORT` and exposes `/healthz`.

```bash
docker build -f dashboard/Dockerfile -t kernel-agent-dashboard .
docker run --rm -p 8080:8080 kernel-agent-dashboard
```

**Google Cloud Run** (one command, builds remotely, no local Docker needed):

```bash
cp dashboard/Dockerfile Dockerfile      # Cloud Run's --source looks for ./Dockerfile
gcloud run deploy kernel-agent-dashboard --source . --region us-central1 --allow-unauthenticated
```

**Render**: push the repo to GitHub, then choose *New → Blueprint* and select
the repo. `render.yaml` at the repo root configures the Docker service on the
free plan.

**Fly.io**: `fly launch --dockerfile dashboard/Dockerfile --internal-port 8080`, then `fly deploy`.

### B. Static site (GitHub Pages, Netlify, Vercel, S3, Hugging Face static Space)

Recorded runs don't change, so you can also export a plain static site with
the same URL layout as the API:

```bash
python3 -m dashboard export dashboard-site
npx serve dashboard-site            # or: python3 -m http.server -d dashboard-site
```

Upload `dashboard-site/` to any static host. For GitHub Pages, push it to a
`gh-pages` branch. Netlify Drop also works: drag and drop the folder. Live
polling is not available in this mode.

## API

| Route | Returns |
| --- | --- |
| `GET /api/runs.json` | run summaries (newest first) |
| `GET /api/operator-catalog.json` | synced official tensor specs and workload parameters |
| `GET /api/runs/<run_id>.json` | whitelisted snapshot: config, agent activity, evaluations, ranking, acceptance |
| `GET /api/runs/<run_id>/source/<candidate_id>.cu` | archived candidate source (`starter.cu` = `tasks/rmsnorm_starter.cu`) |
| `GET /healthz` | `ok` |

Derived run status: `finished` (decision written or agent exited cleanly),
`failed` (agent exit ≠ 0), `running` (log changing and the run is younger than
its agent timeout), `interrupted` (log stopped without an exit summary), and
`cli` (evaluations submitted with `python -m harness evaluate`, no agent).
