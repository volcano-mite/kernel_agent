"""Simulate a live run without an agent, GPU or API key.

Re-plays a recorded run into a fresh ``results/<new_run_id>/`` directory in real
time, writing files in the same order the Harness and Runner do:

  run.json -> agent/agent.stdout.jsonl (line by line)
           -> evaluations/<id>.json as "pending", then the final record
           -> agent/result.json -> acceptance/shortlist.json, records, decision.json

Usage:
  python -m dashboard.simulate                      # 1.5 s between agent events
  python -m dashboard.simulate --delay 0.5 --source results/<run_id>
Then open the URL it prints while `python -m dashboard` is running.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "results" / "e8c125d47fb84e75b7b61d602d0d79c3"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)  # atomic, like the Harness


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dashboard.simulate")
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="recorded run to replay")
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="results directory the dashboard reads")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between agent events")
    ap.add_argument("--eval-seconds", type=float, default=4.0, help="how long an evaluation stays pending")
    ap.add_argument("--port", type=int, default=8080, help="dashboard port (only used to print the URL)")
    args = ap.parse_args()

    src = args.source.resolve()
    run_id = uuid.uuid4().hex
    out = args.results.resolve() / run_id
    (out / "agent").mkdir(parents=True)
    print(f"Simulating run {run_id} from {src.name}")
    print(f"Open http://localhost:{args.port}/#run={run_id}  (refresh the run list if it is already open)")

    run = json.loads((src / "run.json").read_text())
    run.update(run_id=run_id, created_at=now())
    run.pop("token_sha256", None)
    write_json(out / "run.json", run)
    shutil.copytree(src / "workspace", out / "workspace", dirs_exist_ok=True)

    # Public evaluations in submission order; matched to evaluate_kernel calls by order.
    evals = []
    for p in (src / "evaluations").glob("*.json"):
        rec = json.loads(p.read_text())
        evals.append((rec.get("started_at") or "", p.stem, rec))
    evals.sort()
    queue = list(evals)
    pending: dict[str, tuple[str, dict]] = {}  # tool item id -> (evaluation id, record)

    stdout = out / "agent" / "agent.stdout.jsonl"
    lines = [l for l in (src / "agent" / "agent.stdout.jsonl").read_text().splitlines() if l.strip()]
    started = time.time()
    with stdout.open("a", encoding="utf-8") as fh:
        for line in lines:
            ev = json.loads(line)
            item = ev.get("item") or {}
            is_eval = item.get("type") == "mcp_tool_call" and str(item.get("tool", "")).endswith("evaluate_kernel")
            if is_eval and ev["type"] == "item.started" and queue:
                _, eid, rec = queue.pop(0)
                pending[item["id"]] = (eid, rec)
                cid = rec["candidate_id"]
                cand = src / "candidates" / f"{cid}.cu"
                if cand.exists():
                    (out / "candidates").mkdir(exist_ok=True)
                    shutil.copy(cand, out / "candidates" / cand.name)
                write_json(out / "evaluations" / f"{eid}.json",
                           {"candidate_id": cid, "backend": rec.get("backend"), "operation": "evaluate",
                            "status": "pending", "started_at": now()})
                print(f"  evaluation {eid[:8]} pending")
            if is_eval and ev["type"] == "item.completed" and item["id"] in pending:
                eid, rec = pending.pop(item["id"])
                time.sleep(args.eval_seconds)
                rec = dict(rec, started_at=now(), finished_at=now())
                write_json(out / "evaluations" / f"{eid}.json", rec)
                print(f"  evaluation {eid[:8]} {rec['status']}")
            fh.write(line + "\n")
            fh.flush()
            print(f"  agent: {ev.get('type')} {item.get('type', '')}")
            time.sleep(args.delay)

    result = src / "agent" / "result.json"
    if result.exists():
        res = json.loads(result.read_text())
        res["duration_seconds"] = time.time() - started
        for k in ("stdout_path", "stderr_path"):
            res.pop(k, None)
        write_json(out / "agent" / "result.json", res)
        print("  agent finished")
    stderr = src / "agent" / "agent.stderr.log"
    if stderr.exists():
        shutil.copy(stderr, out / "agent" / "agent.stderr.log")

    acc = src / "acceptance"
    if acc.is_dir():
        time.sleep(args.delay)
        shortlist = json.loads((acc / "shortlist.json").read_text())
        shortlist["sealed_at"] = now()
        write_json(out / "acceptance" / "shortlist.json", shortlist)
        print("  acceptance: shortlist sealed")
        for p in sorted(acc.glob("*.json")):
            if p.name in ("shortlist.json", "decision.json"):
                continue
            time.sleep(args.eval_seconds)
            write_json(out / "acceptance" / p.name, json.loads(p.read_text()))
            print(f"  acceptance: re-ran {p.stem[:8]}")
        if (acc / "decision.json").exists():
            time.sleep(args.delay)
            decision = json.loads((acc / "decision.json").read_text())
            decision.update(run_id=run_id, decided_at=now())
            write_json(out / "acceptance" / "decision.json", decision)
            print(f"  decision: {decision['status']}")
    print(f"Done. Remove with: rm -r {out}")


if __name__ == "__main__":
    main()
