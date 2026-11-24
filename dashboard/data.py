"""Read-only projection of a ``results/<run_id>/`` directory for the dashboard.

Only whitelisted fields leave this module: tokens, case seeds, host paths,
environment details and full tool-request sources are never returned.
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

RUN_ID = re.compile(r"^[0-9a-f]{32}$")
CANDIDATE_ID = re.compile(r"^[0-9a-f]{64}$")

OUTPUT_LIMIT = 4000
TEXT_LIMIT = 8000
STDERR_LIMIT = 4000

# Path-like fragments that should not reach a browser (host usernames etc.).
_HOST_PATH = re.compile(r"/(?:home|Users|run|opt|tmp|usr|root)/[^\s'\"]*")


def _redact(text: str) -> str:
    return _HOST_PATH.sub("<path>", text)


def _clip(text: Any, limit: int) -> dict[str, Any]:
    text = "" if text is None else str(text)
    if len(text) > limit:
        return {"text": text[:limit], "truncated": True, "length": len(text)}
    return {"text": text, "truncated": False, "length": len(text)}


def _load(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _geomean(values: list[float]) -> float | None:
    values = [v for v in values if v and v > 0]
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _median(values: list[float]) -> float | None:
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


# --------------------------------------------------------------------------- run

def list_run_dirs(results: Path) -> list[Path]:
    if not results.is_dir():
        return []
    found = []
    for path in results.rglob("run.json"):
        if RUN_ID.match(path.parent.name):
            found.append(path.parent)
    return found


def find_run(results: Path, run_id: str) -> Path | None:
    if not RUN_ID.match(run_id):
        return None
    for path in list_run_dirs(results):
        if path.name == run_id:
            return path
    return None


def _run_config(raw: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "run_id", "created_at", "task", "task_revision", "backend", "agent", "model",
        "variant", "evaluation_budget", "diagnostic_budget", "agent_timeout",
        "worker_timeout", "warmups", "samples", "top_k", "minimum_speedup",
    ]
    cfg = {k: raw.get(k) for k in keep}
    if raw.get("backend") == "gpu":
        cfg["gpu_worker"] = raw.get("gpu_worker", "podman")
        uuid = raw.get("gpu_uuid") or ""
        cfg["gpu"] = uuid[:12] + "…" if uuid else None
    else:
        cfg["gpu_worker"] = None
        cfg["gpu"] = None
    cfg["public_cases"] = [
        {"case_id": c.get("case_id"), "batch_size": c.get("batch_size")}
        for c in raw.get("public_cases", [])
    ]
    cfg["holdout_case_count"] = len(raw.get("holdout_cases", []))
    return cfg


# ------------------------------------------------------------------ evaluations

_CASE_KEYS = [
    "case_id", "batch_size", "status", "detail", "max_absolute_error",
    "max_relative_error", "latency_us", "eager_latency_us", "flashinfer_latency_us",
]


def _case(raw: dict[str, Any]) -> dict[str, Any]:
    case = {k: raw[k] for k in _CASE_KEYS if k in raw}
    for prefix in ("", "eager_", "flashinfer_"):
        samples = raw.get(f"{prefix}samples_us")
        if isinstance(samples, list) and samples:
            case[f"{prefix}samples_us"] = [round(float(s), 4) for s in samples]
    if case.get("detail"):
        case["detail"] = _redact(str(case["detail"]))[:500]
    return case


def _kernels(raw: dict[str, Any]) -> list[dict[str, Any]]:
    compiler = raw.get("compiler") or {}
    out = []
    for k in compiler.get("kernels") or []:
        out.append({
            "symbol": k.get("symbol"),
            "architecture": k.get("architecture"),
            "registers": k.get("registers"),
            "spill_store_bytes": k.get("spill_store_bytes"),
            "spill_load_bytes": k.get("spill_load_bytes"),
            "static_shared_bytes": k.get("static_shared_bytes"),
            "stack_bytes": k.get("stack_bytes"),
        })
    return out


def _score(cases: list[dict[str, Any]], status: str) -> float | None:
    if status != "passed":
        return None
    ratios = []
    for c in cases:
        lat, eager = c.get("latency_us"), c.get("eager_latency_us")
        if not lat or not eager:
            return None
        ratios.append(eager / lat)
    return _geomean(ratios)


def _evaluation(path: Path) -> dict[str, Any] | None:
    raw = _load(path)
    if not isinstance(raw, dict):
        return None
    cases = [_case(c) for c in raw.get("cases") or [] if isinstance(c, dict)]
    status = raw.get("status", "unknown")
    ev = {
        "evaluation_id": path.stem,
        "candidate_id": raw.get("candidate_id"),
        "backend": raw.get("backend"),
        "operation": raw.get("operation", "evaluate"),
        "status": status,
        "stage": raw.get("stage"),
        "started_at": raw.get("started_at"),
        "finished_at": raw.get("finished_at"),
        "duration_seconds": raw.get("duration_seconds"),
        "detail": _redact(str(raw["detail"]))[:1000] if raw.get("detail") else None,
        "cases": cases,
        "kernels": _kernels(raw),
    }
    ev["score"] = raw.get("score") if raw.get("score") is not None else _score(cases, status)
    return ev


# --------------------------------------------------------------------- activity

def _tool_feedback(item: dict[str, Any]) -> dict[str, Any]:
    result = item.get("result") or {}
    sc = result.get("structured_content")
    if not isinstance(sc, dict):
        sc = {}
        for block in result.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                try:
                    parsed = json.loads(block.get("text") or "")
                    if isinstance(parsed, dict):
                        sc = parsed
                        break
                except ValueError:
                    pass
    error = item.get("error")
    return {
        "status": sc.get("status") or item.get("status"),
        "stage": sc.get("stage"),
        "score": sc.get("score"),
        "detail": _redact(str(sc["detail"]))[:500] if sc.get("detail") else None,
        "candidate_id": sc.get("candidate_id"),
        "error": _redact(str(error.get("message")))[:500] if isinstance(error, dict) else None,
    }


def parse_activity(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Turn agent.stdout.jsonl (Codex or Claude stream-json) into ordered entries.

    Command and tool start/complete records are paired by item id. Tool calls are
    placed where their feedback arrived so the timeline reads causally.
    """
    entries: list[dict[str, Any]] = []
    by_item: dict[str, dict[str, Any]] = {}
    usage = None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return entries, usage

    def add(entry: dict[str, Any]) -> dict[str, Any]:
        entry["seq"] = len(entries)
        entries.append(entry)
        return entry

    claude_tools: dict[str, dict[str, Any]] = {}

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue  # partial trailing record; retried on the next read
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
        itype = item.get("type")
        iid = item.get("id")

        if etype == "turn.completed":
            usage = ev.get("usage")
            add({"kind": "session", "title": "Turn completed", "usage": usage})
        elif etype == "turn.started":
            add({"kind": "session", "title": "Turn started"})
        elif etype == "thread.started":
            add({"kind": "session", "title": "Session started"})
        elif etype in ("error", "turn.failed") or itype == "error":
            msg = (ev.get("error") or {}).get("message") if isinstance(ev.get("error"), dict) else None
            msg = msg or ev.get("message") or item.get("message") or "turn failed"
            add({"kind": "error", "title": "Error", "text": _redact(str(msg))[:1000]})
        elif itype == "agent_message" and etype == "item.completed":
            add({"kind": "message", "title": "Agent", **{"text": _clip(item.get("text"), TEXT_LIMIT)["text"]}})
        elif itype == "reasoning" and etype == "item.completed":
            add({"kind": "reasoning", "title": "Reasoning", "text": _clip(item.get("text"), TEXT_LIMIT)["text"]})
        elif itype == "command_execution":
            entry = by_item.get(iid)
            if entry is None:
                entry = add({"kind": "command", "title": "Command", "item_id": iid,
                             "command": _clip(item.get("command"), 2000)["text"], "phase": "started"})
                by_item[iid] = entry
            if etype == "item.completed":
                entry["phase"] = "completed"
                entry["exit_code"] = item.get("exit_code")
                entry["output"] = _clip(_redact(item.get("aggregated_output") or ""), OUTPUT_LIMIT)
        elif itype == "mcp_tool_call":
            entry = by_item.get(iid)
            if entry is None:
                entry = {"kind": "tool", "title": "Tool", "item_id": iid, "tool": item.get("tool"),
                         "server": item.get("server"), "phase": "started"}
                # Placed on the timeline when its feedback arrives; _order keeps call order.
                entry["_order"] = sum(1 for e in by_item.values() if e.get("kind") == "tool") + 1
                by_item[iid] = entry
            if etype == "item.completed":
                entry["phase"] = "completed"
                entry.update(_tool_feedback(item))
                if "seq" not in entry:
                    add(entry)
        elif etype == "assistant":  # Claude Code stream-json
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") == "text":
                    add({"kind": "message", "title": "Agent", "text": _clip(block.get("text"), TEXT_LIMIT)["text"]})
                elif block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    entry = {"kind": "tool", "title": "Tool", "item_id": block.get("id"),
                             "tool": name.split("__")[-1], "phase": "started"}
                    if name.endswith("evaluate_kernel") or "kernel" in name:
                        claude_tools[block.get("id")] = entry
                        entry["_order"] = len(claude_tools)
                    else:
                        cmd = (block.get("input") or {}).get("command")
                        entry = add({"kind": "command", "title": name, "item_id": block.get("id"),
                                     "command": _clip(cmd or json.dumps(block.get("input"))[:500], 2000)["text"],
                                     "phase": "started"})
                    by_item[block.get("id")] = entry
        elif etype == "user":
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") != "tool_result":
                    continue
                entry = by_item.get(block.get("tool_use_id"))
                if not entry:
                    continue
                content = block.get("content")
                text = content if isinstance(content, str) else "\n".join(
                    c.get("text", "") for c in content or [] if isinstance(c, dict))
                entry["phase"] = "completed"
                if entry["kind"] == "tool":
                    fb = {}
                    try:
                        fb = json.loads(text)
                    except ValueError:
                        pass
                    entry.update(_tool_feedback({"result": {"structured_content": fb} if isinstance(fb, dict) else {},
                                                 "status": "error" if block.get("is_error") else "completed"}))
                    if "seq" not in entry:
                        add(entry)
                else:
                    entry["exit_code"] = 1 if block.get("is_error") else 0
                    entry["output"] = _clip(_redact(text), OUTPUT_LIMIT)
        elif etype == "result":  # Claude final summary
            usage = ev.get("usage") or usage

    # Tool calls that never returned still belong on the timeline.
    for entry in list(by_item.values()):
        if "seq" not in entry:
            add(entry)
    return entries, usage


# --------------------------------------------------------------------- snapshot

def _derive_status(run_dir: Path, cfg: dict[str, Any], agent: dict[str, Any] | None,
                   evaluations: list[dict[str, Any]], decision: dict[str, Any] | None) -> str:
    if decision:
        return "finished"
    if (run_dir / "acceptance").is_dir():
        return "accepting"
    if agent and agent.get("result"):
        res = agent["result"]
        if res.get("status") not in ("completed", None):
            return "failed"
        # The Harness starts acceptance right after a GPU agent exits; keep watching briefly.
        try:
            fresh = time.time() - (run_dir / "agent" / "result.json").stat().st_mtime < 120
        except OSError:
            fresh = False
        return "accepting" if fresh and cfg.get("backend") == "gpu" else "finished"
    stdout = run_dir / "agent" / "agent.stdout.jsonl"
    if stdout.exists():
        limit = (cfg.get("agent_timeout") or 900) + 300
        idle = time.time() - stdout.stat().st_mtime
        age = None
        try:
            age = time.time() - datetime.fromisoformat(str(cfg.get("created_at"))).timestamp()
        except ValueError:
            pass
        # Copied archives have fresh mtimes, so also require a recent run start.
        if idle < limit and (age is None or age < limit):
            return "running"
        return "interrupted"
    if any(e["status"] == "pending" for e in evaluations):
        return "running"
    return "cli" if evaluations else "created"


def snapshot(run_dir: Path) -> dict[str, Any]:
    raw = _load(run_dir / "run.json") or {}
    cfg = _run_config(raw)
    cfg["run_id"] = cfg.get("run_id") or run_dir.name

    evaluations = [e for e in (_evaluation(p) for p in (run_dir / "evaluations").glob("*.json")) if e]
    evaluations.sort(key=lambda e: e.get("started_at") or "")
    for i, ev in enumerate(evaluations, 1):
        ev["index"] = i

    # Public leaderboard: each candidate's first passing score.
    leaderboard: dict[str, dict[str, Any]] = {}
    for ev in evaluations:
        cid = ev.get("candidate_id")
        if ev["status"] == "passed" and ev.get("score") and cid not in leaderboard:
            leaderboard[cid] = {"candidate_id": cid, "score": ev["score"], "evaluation_id": ev["evaluation_id"]}
    ranking = sorted(leaderboard.values(), key=lambda r: -r["score"])

    agent = None
    agent_dir = run_dir / "agent"
    if agent_dir.is_dir():
        activities, stream_usage = parse_activity(agent_dir / "agent.stdout.jsonl")
        result = _load(agent_dir / "result.json")
        if isinstance(result, dict):
            result = {k: result.get(k) for k in ("status", "returncode", "duration_seconds", "usage")}
            if result.get("usage") == {}:
                result["usage"] = None
        stderr = ""
        try:
            stderr = (agent_dir / "agent.stderr.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        # Link the n-th evaluate_kernel tool call to the n-th evaluation record.
        tool_calls = sorted((a for a in activities if a.get("kind") == "tool"
                             and str(a.get("tool", "")).endswith("evaluate_kernel")),
                            key=lambda a: a.get("_order", 0))
        public = [e for e in evaluations if e.get("operation") == "evaluate"]
        for call, ev in zip(tool_calls, public):
            call["evaluation_id"] = ev["evaluation_id"]
            ev["activity_seq"] = call["seq"]
        for a in activities:
            a.pop("_order", None)
        agent = {
            "result": result,
            "usage": (result or {}).get("usage") or stream_usage,
            "activities": activities,
            "stderr": _clip(_redact(stderr[-STDERR_LIMIT:]), STDERR_LIMIT) if stderr.strip() else None,
        }

    acceptance = None
    acc_dir = run_dir / "acceptance"
    decision = _load(acc_dir / "decision.json") if acc_dir.is_dir() else None
    if acc_dir.is_dir():
        shortlist = _load(acc_dir / "shortlist.json") or {}
        records = []
        for p in sorted(acc_dir.glob("*.json")):
            if CANDIDATE_ID.match(p.stem):
                rec = _evaluation(p)
                if rec:
                    rec["candidate_id"] = rec.get("candidate_id") or p.stem
                    records.append(rec)
        acceptance = {
            "decision": {k: decision.get(k) for k in ("status", "implementation", "candidate_id",
                                                     "speedup", "conservative_speedup", "decided_at")}
            if isinstance(decision, dict) else None,
            "shortlist": shortlist.get("candidates") if isinstance(shortlist, dict) else None,
            "sealed_at": shortlist.get("sealed_at") if isinstance(shortlist, dict) else None,
            "records": records,
        }

    candidates = sorted(p.stem for p in (run_dir / "candidates").glob("*.cu") if CANDIDATE_ID.match(p.stem))
    status = _derive_status(run_dir, cfg, agent, evaluations, decision)
    cfg["status"] = status
    return {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run": cfg,
        "agent": agent,
        "evaluations": evaluations,
        "ranking": ranking,
        "best_candidate_id": ranking[0]["candidate_id"] if ranking else None,
        "acceptance": acceptance,
        "candidates": candidates,
    }


def summary(run_dir: Path) -> dict[str, Any]:
    snap = snapshot(run_dir)
    run = snap["run"]
    decision = (snap.get("acceptance") or {}).get("decision") or {}
    return {
        "run_id": run["run_id"],
        "created_at": run.get("created_at"),
        "backend": run.get("backend"),
        "agent": run.get("agent"),
        "model": run.get("model"),
        "variant": run.get("variant"),
        "status": run.get("status"),
        "evaluations": len(snap["evaluations"]),
        "best_score": snap["ranking"][0]["score"] if snap["ranking"] else None,
        "decision": decision.get("status"),
        "speedup": decision.get("speedup"),
    }


def read_source(run_dir: Path, ref: str, starter: Path | None = None) -> str | None:
    if ref == "starter":
        if starter is None:
            return None
        path = starter
    elif CANDIDATE_ID.match(ref):
        path = run_dir / "candidates" / f"{ref}.cu"
    else:
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:131072]
    except OSError:
        return None
