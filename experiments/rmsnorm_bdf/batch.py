from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
JOB = REPO / "results" / "codex-bdf-20261124-121020"
sys.path.insert(0, str(REPO))
from harness.results import RunStore, write_json

MODEL = "gpt-6.2-sol"
GPU = "GPU-3eb6dcde-39d1-984f-af3a-9722a0634976"
BASE_IMAGE = "localhost/kernel-agent:local"
IMAGE = "localhost/kernel-agent:" + JOB.name + "-auth2"
SESSION_TOKEN = "KERNEL_AGENT_CODEX_SESSION_TOKEN"
IDENTITY_TOKEN = "KERNEL_AGENT_CODEX_ID_TOKEN"
ACCOUNT_ID = "KERNEL_AGENT_CODEX_ACCOUNT_ID"
REFRESHED_AT = "KERNEL_AGENT_CODEX_LAST_REFRESH"
ENV = {**os.environ, "CUDA_HOME": "/usr/local/cuda-13.0",
       "CC": "/opt/rh/gcc-toolset-14/root/usr/bin/gcc",
       "CXX": "/opt/rh/gcc-toolset-14/root/usr/bin/g++"}
GPU_ARGS = [
    "--backend", "gpu", "--gpu-worker", "host", "--gpu-uuid", GPU,
    "--gpu-worker-python", str(REPO / ".venv/bin/python"),
    "--warmups", "10", "--samples", "50", "--evaluation-budget", "10",
    "--diagnostic-budget", "2", "--worker-timeout", "600", "--agent-timeout", "1800",
    "--top-k", "3", "--minimum-speedup", "1.03",
]


def state(status, **fields):
    value = {"status": status, "updated": datetime.now(timezone.utc).isoformat(), **fields}
    write_json(JOB / "state.json", value)
    print(json.dumps(value), flush=True)


def command(args, **kwargs):
    return subprocess.run(args, cwd=REPO, env=kwargs.pop("env", ENV), **kwargs)


def harness_args(root, *args):
    return [sys.executable, "-B", str(Path(__file__).resolve()), "harness",
            "--results", str(root), *args]


def auth_env():
    if ENV.get("CODEX_API_KEY") or ENV.get("OPENAI_API_KEY"):
        return ENV
    auth_root = Path(ENV.get("CODEX_HOME") or Path.home() / ".codex")
    auth = json.loads((auth_root / "auth.json").read_text())
    tokens = auth.get("tokens") or {}
    fields = {
        SESSION_TOKEN: tokens.get("access_token"),
        IDENTITY_TOKEN: tokens.get("id_token"),
        ACCOUNT_ID: tokens.get("account_id"),
        REFRESHED_AT: auth.get("last_refresh"),
    }
    if auth.get("auth_mode") != "chatgpt" or not all(isinstance(x, str) and x for x in fields.values()):
        raise RuntimeError("No current ChatGPT Codex login or API key")
    return {**ENV, **fields}


def preflight():
    saved = JOB / "preflight.done.json"
    if saved.is_file():
        print("Reuse completed GPU preflight", flush=True)
        return
    from harness.__main__ import _evaluator

    root = JOB / "preflight"
    evidence_path = JOB / "preflight-evidence.json"
    if evidence_path.is_file():
        evidence = json.loads(evidence_path.read_text())
        run_id = evidence["run_id"]
        ev = _evaluator(RunStore(root), run_id)
        print("Reuse passed public evaluation, memcheck, racecheck, and the verified ncu smoke", flush=True)
    else:
        state("preflight", step="launch")
        created = command(harness_args(root, "init", *GPU_ARGS, "--variant", "D"),
                          check=True, capture_output=True, text=True)
        run_id = json.loads(created.stdout)["run_id"]
        ev = _evaluator(RunStore(root), run_id)
        candidate = (REPO / "tasks/rmsnorm_golden.cu").read_text()
        for step in ("evaluate", "profile", "sanitize"):
            state("preflight", step=step, run_id=run_id)
            if step == "evaluate":
                feedback = ev.evaluate(run_id, candidate)
            else:
                feedback = ev.diagnostic(run_id, feedback["candidate_id"], step)
            write_json(root / f"{step}.json", feedback)
            print(step, feedback["status"], feedback.get("detail", ""), flush=True)
            if feedback["status"] != "passed":
                raise RuntimeError(f"GPU preflight {step}: {feedback['status']} ({feedback.get('detail', '')})")
    state("preflight", step="accept", run_id=run_id)
    decision = ev.accept(run_id)
    if decision["status"] != "accepted":
        raise RuntimeError(f"GPU preflight acceptance: {decision['status']}")
    write_json(saved, decision)


def prepare_image():
    image_file = JOB / "agent-image-v2.id"
    state("setup", step="agent_image")
    if image_file.is_file():
        command(["podman", "image", "exists", image_file.read_text().strip()], check=True)
        return image_file.read_text().strip()
    base = command(["podman", "image", "exists", BASE_IMAGE])
    if base.returncode == 1:
        command(["podman", "build", "-f", "runners/Containerfile", "-t", BASE_IMAGE, "."], check=True)
    else:
        base.check_returncode()
    image_dir = SOURCE / "image"
    command(["podman", "build", "--pull=never", "-f", str(image_dir / "Containerfile"),
             "-t", IMAGE, str(image_dir)], check=True)
    image_id = command(["podman", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                       check=True, capture_output=True, text=True).stdout.strip()
    image_file.write_text(image_id + "\n")
    return image_id


def trial(phase, label, variant, image):
    slot = JOB / phase / label
    summary = slot / "result.json"
    if summary.is_file():
        return json.loads(summary.read_text())
    state(phase, trial=label, variant=variant)
    slot.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=slot))
    with (attempt / "harness.stdout.json").open("w") as stdout:
        result = command(harness_args(
            attempt, "run", *GPU_ARGS, "--variant", variant,
            "--agent", "codex", "--model", MODEL, "--agent-image", image,
            "--agent-executable", "/usr/local/bin/codex-bdf"),
            stdout=stdout, env=auth_env(),
        )
    try:
        outcome = json.loads((attempt / "harness.stdout.json").read_text())
    except ValueError as exc:
        raise RuntimeError(f"{phase} {label}: Harness returned no result. See {attempt}") from exc
    decision = outcome.get("acceptance")
    if not decision or outcome["agent"]["status"] not in {"completed", "timeout"}:
        raise RuntimeError(f"{phase} {label}: {outcome['agent']['status']}, rc={result.returncode}. See {attempt}")
    run_root = attempt / outcome["run_id"]
    diagnostics = sorted((run_root / "diagnostics").glob("*.json"))
    for f in diagnostics:
        record = json.loads(f.read_text())
        if record.get("status") in {"diagnostic_error", "infrastructure_error"}:
            raise RuntimeError(f"{phase} {label}: {record['status']} in {f}")
    row = {"phase": phase, "trial": label, "variant": variant,
           "run": str(run_root.relative_to(JOB)), "acceptance": decision,
           "agent_status": outcome["agent"]["status"], "agent_seconds": outcome["agent"]["duration_seconds"],
           "usage": outcome["agent"]["usage"], "diagnostics": len(diagnostics)}
    write_json(summary, row)
    print(json.dumps(row), flush=True)
    return row


def run():
    os.chdir(REPO)
    auth_env()
    preflight()
    image = prepare_image()
    rng = random.Random(20261124)
    order = [(repeat, variant) for repeat in range(1, 6)
             for variant in rng.sample(("B", "D", "F"), 3)]
    (JOB / "order.tsv").write_text("".join(f"{repeat}\t{variant}\n" for repeat, variant in order))
    smoke = [trial("smoke", variant, variant, image) for variant in ("B", "D", "F")]
    write_json(JOB / "smoke-results.json", smoke)
    formal = []
    for repeat, variant in order:
        formal.append(trial("formal", f"r{repeat}-{variant}", variant, image))
        write_json(JOB / "formal-results.json", formal)
    counts = {v: sum(r["variant"] == v and r["acceptance"]["status"] == "accepted"
                     for r in formal) for v in ("B", "D", "F")}
    state("complete", smoke=len(smoke), formal=len(formal), accepted=counts)


def start():
    JOB.mkdir(parents=True, exist_ok=True)
    pid_path = JOB / "job.pid"
    if pid_path.is_file():
        proc_args = Path("/proc") / pid_path.read_text().strip() / "cmdline"
        try:
            arguments = proc_args.read_bytes().split(b"\0")
        except FileNotFoundError:
            arguments = []
        if os.fsencode(Path(__file__).resolve()) in arguments and b"run" in arguments:
            raise RuntimeError("This batch process is already running")
    with (JOB / "batch.log").open("a") as log:
        child = subprocess.Popen(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "run"],
            cwd=REPO, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, close_fds=True,
        )
    pid_path.write_text(f"{child.pid}\n")
    print(f"Started PID {child.pid} in {JOB}")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "harness":
        from runners import agent
        from harness.__main__ import main

        agent.MODEL_ENV["codex"] += (SESSION_TOKEN, IDENTITY_TOKEN, ACCOUNT_ID, REFRESHED_AT)
        raise SystemExit(main())
    if mode == "start":
        start()
    elif mode == "run":
        try:
            run()
        except Exception as exc:
            state("blocked", detail=str(exc))
            raise
