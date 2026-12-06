"""Run or resume the frozen 200-task paired evaluation on the pilot backend."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics

from harness.results import exclusive_lock, write_json
from .protocol import ROOT, BenchmarkTool, attempt, candidate

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/final"
ARCHIVE = OUT / "pilot"
GPU = "GPU-3eb6dcde-39d1-984f-af3a-9722a0634976"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load(tasks):
    rows = {}
    if digest(HERE / "pilot_tasks.jsonl") != json.loads((ARCHIVE / "config.json").read_text())["tasks_sha256"]:
        raise ValueError("Archived suite identity mismatch")
    if tasks[:50] != read_rows(HERE / "pilot_tasks.jsonl"):
        raise ValueError("First 50 tasks differ from pilot")
    for r in read_rows(ARCHIVE / "traces.jsonl"):
        trial = r.pop("trial")
        if not all(s["models"] == ["deepseek-flash"] for s in r["steps"]):
            raise ValueError("Unexpected archived model")
        r.update(method="agent" if trial else "baseline", repeat=trial or 1, origin="pilot")
        rows[r["id"],r["method"],r["repeat"]] = r
    expected = {(t["id"], m, n) for t in tasks[:50] for m, reps in
                [("agent", (1,2,3)), ("baseline",(1,))] for n in reps}
    if set(rows) != expected:
        raise ValueError("Incomplete archived pilot")
    for path in sorted((OUT / "attempts").glob("*.json")):
        r = json.loads(path.read_text())
        key = (r["id"], r["method"], r["repeat"])
        if key in rows:
            raise ValueError(f"Duplicate attempt {key}")
        rows[key] = r
    return rows


def report(tasks, rows):
    lines = ["# Paired CUDA patch-selection evaluation", "",
             f"Frozen tasks: {len(tasks)}. Recorded attempts: {len(rows)} / {len(tasks)*6}. "
             "Accuracy and efficiency use repeat 1 on the common completed task set. "
             "Consistency uses tasks with three runs of both methods.", "",
             "| Method | Accuracy | pass³ | Mean model calls | Mean tokens | Mean latency (s) | p95 (s) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    methods = ["baseline","agent"]
    first = [t["id"] for t in tasks if all((t["id"],m,1) in rows for m in methods)]
    full = [i for i in first if all((i,m,n) in rows for m in methods for n in (1,2,3))]
    for method in methods:
        obs = [rows[i,method,1] for i in first]
        successes = sum(all(rows[i,method,n]["passed"] for n in (1,2,3)) for i in full)
        delays = sorted(r["latency_s"] for r in obs)
        stable = f"{successes}/{len(full)}" if full else "pending"
        if obs:
            lines.append(f"| {method} | {sum(r['passed'] for r in obs)}/{len(obs)} | {stable} | "
                         f"{statistics.mean(r['turns'] for r in obs):.2f} | "
                         f"{statistics.mean(r['tokens'] for r in obs):.1f} | "
                         f"{statistics.mean(delays):.2f} | {delays[math.ceil(.95*len(obs))-1]:.2f} |")
    lines.extend(["", "| Category (repeat 1, matched) | Baseline | Agent |", "|---|---:|---:|"])
    for cat in sorted({t["category"] for t in tasks}):
        ids = [t["id"] for t in tasks if t["category"]==cat and t["id"] in first]
        cells = [f"{sum(rows[i,m,1]['passed'] for i in ids)}/{len(ids)}" if ids else "pending" for m in methods]
        lines.append(f"| {cat} | {cells[0]} | {cells[1]} |")
    lines.extend(["", "Attempt counts by method and repeat", ""])
    for group,n in sorted(Counter((m,r) for _,m,r in rows).items()):
        lines.append(f"- {group[0]} repeat {group[1]}: {n}")
    lines.extend(["", "200 archived attempts were collected in the earlier pilot. "
                  "All other attempts were collected for this evaluation. Model backend: deepseek-flash. "
                  "Latency is measured through final submission, excluding hidden grading and judge calls. "
                  "Public-check latency includes cache and GPU queue effects."])
    tmp = OUT / "paired.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(OUT / "paired.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model-timeout", type=int, default=180)
    args = parser.parse_args()
    args.model, args.effort, args.claude = "sonnet", "low", "claude"
    tasks = read_rows(HERE / "tasks.jsonl")
    (OUT / "attempts").mkdir(parents=True,exist_ok=True)
    with exclusive_lock(OUT / ".batch.lock"):
        config = {"suite": digest(HERE/"tasks.jsonl"), "protocol": digest(HERE/"protocol.py"),
                  "worker": digest(HERE/"gpu_worker.py"), "pilot_traces": digest(ARCHIVE/"traces.jsonl"),
                  "model": args.model, "effort": args.effort, "backend": "deepseek-flash", "gpu": GPU}
        path = OUT / "paired-config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Recorded configuration differs from this run")
        write_json(path,config)
        rows = load(tasks)
        report(tasks, rows)
        if args.report_only:
            return
        if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
            raise ValueError(f"Expected CUDA_VISIBLE_DEVICES={GPU}")
        bench = BenchmarkTool(timeout=900)
        warm = bench.check(candidate(tasks[0],tasks[0]["expected"]),public=False)
        write_json(OUT/"preflight.json",warm)
        if not warm["ok"] or len(warm["checks"]) != 14 or warm["visible_devices"] != GPU:
            raise RuntimeError("GPU preflight did not pass all fourteen workloads")
        jobs = [(t,m,n) for t in tasks for m in ("baseline","agent") for n in (1,2,3)
                if (t["id"],m,n) not in rows]
        random.Random(20261204).shuffle(jobs)
        # Finish the primary accuracy comparison first.
        jobs.sort(key=lambda job: job[2] != 1)
        errors = {}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            cursor=iter(jobs)
            pending={}
            def enqueue():
                item=next(cursor,None)
                if item:
                    t,m,n=item
                    pending[executor.submit(attempt,t,m,n,args,bench)]=(t["id"],m,n)
            for _ in range(args.workers):
                enqueue()
            while pending:
                finished,_=wait(pending,return_when=FIRST_COMPLETED)
                for f in finished:
                    key=pending.pop(f)
                    try:
                        r=f.result()
                    except Exception as exc:
                        errors["/".join(map(str,key))]=str(exc)[:500]
                        write_json(OUT/"batch-errors.json",errors)
                    else:
                        r["origin"]="final"
                        write_json(OUT/"attempts"/("%s-%s-%s.json"%key),r)
                        rows[key]=r
                        report(tasks,rows)
                    if len(errors)<args.workers:
                        enqueue()
        if errors:
            raise RuntimeError("Unscored infrastructure errors saved. Resume for missing attempts.")


if __name__=="__main__":
    main()
