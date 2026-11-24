# Kernel Agent Dashboard

A read-only web dashboard over `results/<run_id>/`. It shows the agent's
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
- **Live runs.** When a run is still `running`, the page polls the snapshot every
  2 s using ETags, so unchanged polls cost a 304.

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
3. **Real CPU Mock harness** (needs `pip install -r requirements-host.txt`): run
   `python -m harness init --backend mock` and `python -m harness evaluate …` from the
   top-level README. Each submission shows up as an `evaluate (CLI)` event.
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

Every option serves the runs committed under `results/`. To show new runs,
add them to `results/` and redeploy.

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
| `GET /api/runs/<run_id>.json` | whitelisted snapshot: config, agent activity, evaluations, ranking, acceptance |
| `GET /api/runs/<run_id>/source/<candidate_id>.cu` | archived candidate source (`starter.cu` = `tasks/rmsnorm_starter.cu`) |
| `GET /healthz` | `ok` |

Derived run status: `finished` (decision written or agent exited cleanly),
`failed` (agent exit ≠ 0), `running` (log changing and the run is younger than
its agent timeout), `interrupted` (log stopped without an exit summary), and
`cli` (evaluations submitted with `python -m harness evaluate`, no agent).
