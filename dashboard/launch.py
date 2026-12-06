"""Local GPU host experiment submission and sequential batch execution."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from uuid import UUID

from harness.results import RunStore, exclusive_lock, read_json, write_json
from tasks import catalog, flashinfer_bench as fib

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-host/bin/python"
LIMITS = {"budget": (1, 100), "diagnostics": (0, 100), "agentTimeout": (1, 86400),
          "workerTimeout": (1, 86400), "warmups": (1, 100), "samples": (3, 1000), "topK": (1, 100)}


def devices():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=5, check=True)
    rows = []
    for line in result.stdout.splitlines():
        index, uid, name, memory = (field.strip() for field in line.split(",", 3))
        rows.append({"index": int(index), "uuid": uid, "name": name, "memory_mib": int(memory)})
    return rows


def public_pool(task):
    if task == fib.MOE:
        return fib.moe_cases()
    if task == fib.TASK_ID:
        return catalog.manifests(task)
    raise ValueError("This operator has no launch adapter")


def validate(spec, gpus):
    if not isinstance(spec, dict):
        raise ValueError("Expected experiment settings")
    task = spec.get("task")
    public, _ = public_pool(task)
    if spec.get("preset") not in ("single", "variants", "budget") or spec.get("variant") not in ("B", "D", "F"):
        raise ValueError("Invalid experiment preset or variant")
    if spec.get("protocol") not in ("local", fib.FLASHINFER_BENCH):
        raise ValueError("Unknown protocol")
    if spec.get("baseline") not in ("flashinfer", "pytorch_reference"):
        raise ValueError("Unknown baseline")
    if spec["baseline"] == "pytorch_reference" and task != fib.MOE:
        raise ValueError("The reference baseline is available for MoE")
    if task == fib.MOE and spec["protocol"] != fib.FLASHINFER_BENCH:
        raise ValueError("MoE requires FlashInfer-Bench")
    gpu = next((g for g in gpus if g["uuid"] == spec.get("device")), None)
    if not gpu:
        raise ValueError("Select an available host GPU")
    if task == fib.MOE and spec["baseline"] == "flashinfer" and "B200" not in gpu["name"]:
        raise ValueError("The official FlashInfer MoE baseline targets B200. Choose PyTorch reference.")
    if task == fib.MOE and spec["baseline"] == "pytorch_reference" and gpu["memory_mib"] < 16000:
        raise ValueError("The MoE reference expands expert weights in FP32. Select a GPU with more memory.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,99}", str(spec.get("model", ""))):
        raise ValueError("Enter a valid Codex model name")
    for key, (lower, upper) in LIMITS.items():
        value = spec.get(key)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{key} must be an integer from {lower} to {upper}")
    if type(spec.get("speedup")) not in (float, int) or not 1 <= spec["speedup"] <= 1000:
        raise ValueError("Invalid minimum speedup")
    selected = spec.get("workloads")
    if not isinstance(selected, list) or not all(isinstance(x, str) for x in selected):
        raise ValueError("Invalid public workloads")
    if spec["protocol"] == "local":
        if selected:
            raise ValueError("Local RMSNorm uses its fixed workload split")
    elif (not selected or not set(selected) <= {row["workload_id"] for row in public}
          or len(selected) != len(set(selected))):
        raise ValueError("Select at least one distinct public workload")


def commands(spec, parser):
    variants = {"single": [spec["variant"]], "variants": ["B", "D", "F"], "budget": ["D"]}[spec["preset"]]
    budgets = [5, 10, 20] if spec["preset"] == "budget" else [spec["budget"]]
    for variant in variants:
        for budget in budgets:
            argv = ["--task", spec["task"], "--protocol", spec["protocol"], "--baseline", spec["baseline"],
                    "--backend", "gpu", "--gpu-worker", "host", "--gpu-uuid", spec["device"],
                    "--gpu-worker-python", str(ROOT / ".venv/bin/python"), "--variant", variant,
                    "--agent", "codex", "--model", spec["model"], "--evaluation-budget", str(budget)]
            for key, flag in (("diagnostics", "diagnostic-budget"), ("agentTimeout", "agent-timeout"),
                              ("workerTimeout", "worker-timeout"), ("samples", "samples"), ("warmups", "warmups"),
                              ("speedup", "minimum-speedup"), ("topK", "top-k")):
                argv.extend(("--" + flag, str(spec[key])))
            if spec["workloads"]:
                argv.extend(("--public-workloads", *spec["workloads"]))
            args = parser.parse_args(argv)
            args.agent_image, args.agent_executable, args.host_agent = "kernel-agent:local", None, False
            yield args


def submit(results, key, spec):
    if not isinstance(key, str) or UUID(key).hex != key:
        raise ValueError("Invalid submission ID")
    jobs = results / ".launches"
    jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = jobs / key
    with exclusive_lock(jobs / ".lock"):
        if folder.exists():
            if read_json(folder / "settings.json") != spec:
                raise ValueError("Submission ID already used")
            return key
        validate(spec, devices())
        folder.mkdir(mode=0o700)
        write_json(folder / "settings.json", spec)
        write_json(folder / "status.json", {"state": "preflight", "runs": []})
        try:
            with (folder / "worker.log").open("ab") as log:
                process = subprocess.Popen([str(PYTHON), "-m", "dashboard.launch", str(folder)], cwd=ROOT,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            write_json(folder / "pid.json", process.pid)
        except OSError:
            write_json(folder / "status.json", {"state": "failed", "runs": [], "error": "Cannot start host Harness"})
            raise
    return key


def status(folder):
    row = read_json(folder / "status.json")
    if row["state"] in ("preflight", "running") and (folder / "pid.json").is_file():
        try:
            os.kill(read_json(folder / "pid.json"), 0)
        except ProcessLookupError:
            return {**row, "state": "failed", "error": "Host experiment process stopped"}
    return row


def execute(folder):
    from harness.__main__ import _configure, _run_agent
    from dashboard.data import _redact

    row = {"state": "preflight", "runs": []}
    def update(**fields):
        row.update(fields)
        write_json(folder / "status.json", row)

    def started(run_id):
        row["runs"].append(run_id)
        update(state="running")

    try:
        # RHEL's system GCC can predate the installed CUDA/PyTorch toolchain.
        toolset = Path("/opt/rh/gcc-toolset-14/root/usr/bin")
        if (toolset / "g++").is_file():
            os.environ.setdefault("CC", str(toolset / "gcc"))
            os.environ.setdefault("CXX", str(toolset / "g++"))
        parser = argparse.ArgumentParser()
        _configure(parser)
        spec = read_json(folder / "settings.json")
        for args in commands(spec, parser):
            update(state="preflight", variant=args.variant, budget=args.evaluation_budget)
            result, code = _run_agent(RunStore(folder.parent.parent), args, on_started=started)
            if code and result["agent"]["status"] != "timeout":
                raise RuntimeError("Agent session ended with " + result["agent"]["status"])
        update(state="complete")
    except Exception as error:
        update(state="failed", error=_redact(str(error))[:900])


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
