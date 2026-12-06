"""Build a frozen FlashInfer-Bench manifest without importing GPU dependencies."""

import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from .rmsnorm_workload import EPS, TASK_ID

LOCAL = "local"
FLASHINFER_BENCH = "flashinfer-bench"
BENCHMARK_V1 = "benchmark-v1"
OFFICIAL_PROTOCOLS = (FLASHINFER_BENCH, BENCHMARK_V1)
BENCH_REVISION = "15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee"
BENCH_VERSION = "0.1.3.dev99"
TRACE_REVISION = "da915083d4c7c5e61aa3005e3d17ae488e0fc71c"
BASELINE_ID = "flashinfer_rmsnorm_h4096_dps_eps1e5"
FUSED = "fused_add_rmsnorm_h4096"
INPLACE = "add_rmsnorm_inplace_h4096"
GQA = "gqa_paged_decode_h32_kv8_d128_ps1"
MOE = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
MOE_SIGNATURE = (", ".join(f"const torch::Tensor& {name}" for name in (
    "routing_logits", "routing_bias", "hidden_states", "hidden_states_scale", "gemm1_weights",
    "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"))
    + ", int64_t local_expert_offset, double routed_scaling_factor, torch::Tensor output")
GQA_SIGNATURE = ("const torch::Tensor& q, const torch::Tensor& k_cache, const torch::Tensor& v_cache, "
                 "const torch::Tensor& kv_indptr, const torch::Tensor& kv_indices, double sm_scale, "
                 "torch::Tensor output, torch::Tensor lse")
GQA_PREPARE = "const torch::Tensor& kv_indptr, const torch::Tensor& kv_indices, double sm_scale"
DATA = Path(__file__).with_name("flashinfer_bench")
DEFAULT_TIMING = (10, 50, 3)
DEFAULT_TOP_K = 3
DEFAULT_MINIMUM_SPEEDUP = 1.03
V1_MINIMUM_WORKLOAD_SPEEDUP = 0.98
V1_TASKS = (TASK_ID, INPLACE, GQA)
CXX_FLAGS = ("-O3",)
NVCC_FLAGS = ("-O3", "--ptxas-options=-v")
UPSTREAM_BASELINES = {MOE: "flashinfer_wrapper_9sdjf3", TASK_ID: "flashinfer_wrapper_2e27cd", FUSED: "flashinfer_wrapper_0ff432",
                      GQA: "flashinfer_wrapper_a9588f"}
EVALUATOR_FILES = ("harness/evaluator.py", "harness/fib_worker.py", "harness/gpu_worker.py",
                   "harness/source_rules.py", "tasks/flashinfer_bench.py")


class AssetError(ValueError):
    """A frozen workload page table cannot be provided to a Worker."""


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def comparison_lock(config):
    """Fingerprint the inputs, evaluator, and device used for official comparisons."""
    frozen = config["flashinfer_bench"]
    definition = frozen["definition"]
    inputs = {
        "task": config["task"],
        "definition_hash": content_hash(definition),
        "input_order": list(definition["inputs"]),
        "output_order": list(definition["outputs"]),
        "trace_revision": frozen["trace_revision"],
        "workloads": frozen["workloads"],
        "assets": frozen.get("assets", {}),
        "public_cases": config["public_cases"],
        "holdout_cases": config["holdout_cases"],
    }
    v1 = config["evaluation_protocol"] == BENCHMARK_V1
    root = DATA.parent.parent
    timing = tuple(config[key] for key in ("warmups", "samples", "trials"))
    evaluator = {
        "protocol": config["evaluation_protocol"],
        "primary_baseline": config["primary_baseline"],
        "bench_revision": frozen["bench_revision"],
        "resolved_config": frozen["resolved_config"],
        "timing": timing,
        "baseline_hash": content_hash(frozen["baseline"]),
        "candidate_dependencies": frozen["candidate_dependencies"],
        "worker_timeout": config["worker_timeout"],
        "top_k": config["top_k"],
        "minimum_speedup": config["minimum_speedup"],
        "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in EVALUATOR_FILES},
    }
    device = {
        "backend": config["backend"],
        "gpu_uuid": config["gpu_uuid"].lower(),
        "runtime": frozen["runtime"],
        "worker": {key: config.get(key) for key in ("gpu_worker", "gpu_image", "host_worker")},
    }
    if v1:
        inputs["benchmark"] = frozen["benchmark"]
        inputs["trial_input_hashes"] = frozen["trial_input_hashes"]
        evaluator["policy"] = frozen["policy"]
        for name in ("harness/paired_worker.py", "harness/worker.py", "harness/host_worker.py"):
            evaluator["sources"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        device["clock_range_mhz"] = config.get("gpu_clock_range_mhz")
        if config.get("gpu_image_id"):
            device["worker"]["gpu_image"] = config["gpu_image_id"]
    lock = {
        "version": 1,
        "profile": BENCHMARK_V1 if v1 else "standard" if (
            timing == DEFAULT_TIMING and config["top_k"] == DEFAULT_TOP_K
            and config["minimum_speedup"] == DEFAULT_MINIMUM_SPEEDUP
        ) else "custom",
        "input_hash": content_hash(inputs),
        "evaluator_hash": content_hash(evaluator),
        "device_hash": content_hash(device),
    }
    measured = {"aa_noise_log": frozen["aa_noise_log"]}
    if v1:
        measured["aa_workload_noise_log"] = frozen["aa_workload_noise_log"]
    return {**lock, "comparison_id": content_hash(lock), **measured}


def preflight_path(root, task, gpu_uuid, worker, protocol=FLASHINFER_BENCH):
    supported = V1_TASKS if protocol == BENCHMARK_V1 else UPSTREAM_BASELINES
    if (protocol not in OFFICIAL_PROTOCOLS or task not in supported
            or worker not in ("host", "podman") or not gpu_uuid.startswith("GPU-")):
        raise ValueError("Invalid preflight selection")
    device = UUID(gpu_uuid.removeprefix("GPU-"))
    suffix = f"-{protocol}" if protocol == BENCHMARK_V1 else ""
    return Path(root) / ".preflight" / f"{task}-{device}-{worker}{suffix}.json"


def v1_cases(task, cases):
    frozen = []
    for index, case in enumerate(cases):
        item = {**case, "trial_seeds": [case["seed"] + trial for trial in range(DEFAULT_TIMING[2])],
                "trial_order": ["baseline", "candidate", "baseline"] if index % 2 == 0 else
                ["candidate", "baseline", "candidate"]}
        if task == INPLACE:
            source = case["workload_id"]
            item["source_workload_id"] = source
            item["workload_id"] = str(uuid5(NAMESPACE_URL, f"kernel-agent:{INPLACE}:v1:{source}"))
        frozen.append(item)
    return frozen


def v1_manifest(task, public, holdout):
    policy = {
        "version": BENCHMARK_V1, "timer": "cuda_event", "cold_l2_multiplier": 2,
        "cuda_graph": False, "aggregation": "median_of_trial_medians", "atol": 0.01, "rtol": 0.01,
        "required_matched_ratio": 1.0, "input_generator": "flashinfer-bench.gen_inputs",
        "nvcc_flags": list(NVCC_FLAGS), "cxx_flags": list(CXX_FLAGS),
        "top_k": 1, "minimum_speedup": DEFAULT_MINIMUM_SPEEDUP,
        "minimum_workload_speedup": V1_MINIMUM_WORKLOAD_SPEEDUP,
    }
    if task == INPLACE:
        source_task = FUSED
        source_cases = [[{**case, "workload_id": case["source_workload_id"]} for case in phase]
                        for phase in (public, holdout)]
        frozen = manifest(source_task, *source_cases)
        definition = json.loads((DATA / f"{INPLACE}.json").read_text(encoding="utf-8"))
        baseline = {
            "name": "flashinfer_native_add_rmsnorm_inplace_h4096", "definition": INPLACE, "author": "baseline",
            "spec": {"language": "python", "target_hardware": ["cuda"], "entry_point": "main.py::run",
                     "dependencies": ["flashinfer"], "destination_passing_style": False},
            "sources": [{"path": "main.py", "content": (
                "from flashinfer.norm import fused_add_rmsnorm\n\n"
                "def run(hidden_states, residual, weight):\n"
                f"    fused_add_rmsnorm(hidden_states, residual, weight, eps={EPS!r})\n"
                "    return hidden_states, residual\n"
            )}],
        }
        workloads = {}
        for case in [*public, *holdout]:
            original = frozen["workloads"][case["source_workload_id"]]
            uid = case["workload_id"]
            workload = {**original["workload"], "uuid": uid}
            validate_workload(definition, workload, case)
            workloads[uid] = {**original, "definition": INPLACE, "workload": workload}
        frozen.update(definition=definition, definition_hash=content_hash(definition),
                      baseline=baseline, baseline_hash=content_hash(baseline), workloads=workloads,
                      source_baseline="flashinfer.norm.fused_add_rmsnorm", source_baseline_hash=content_hash(baseline))
    else:
        frozen = manifest(task, public, holdout)

    definition = frozen["definition"]
    mutations = {"output": "hidden_states", "residual_out": "residual"} if task == INPLACE else {}
    frozen["benchmark"] = {
        "benchmark_id": task, "version": 1, "output_aliases": mutations,
        "readonly_inputs": [name for name in definition["inputs"] if name not in mutations.values()],
        "exact_outputs": ["residual_out"] if task == INPLACE else [],
    }
    frozen["policy"] = policy
    return frozen


def _workloads(task):
    workloads = {}
    for line in (DATA / f"{task}.jsonl").read_text().splitlines():
        trace = json.loads(line)
        workload_id = trace["workload"]["uuid"]
        if trace["definition"] != task or workload_id in workloads:
            raise ValueError("Unexpected official workload definition or duplicate UUID")
        workloads[workload_id] = trace
    return workloads


def _gqa_metadata():
    return json.loads((DATA / f"{GQA}_assets.json").read_text(encoding="utf-8"))


def gqa_cases():
    workloads = _workloads(GQA)
    metadata = _gqa_metadata()
    return tuple([
        {"case_id": f"{phase}-{i}", "workload_id": uid, "seed": int(uid.split("-")[0], 16),
         **workloads[uid]["workload"]["axes"]}
        for i, uid in enumerate(metadata[phase], 1)
    ] for phase in ("public", "holdout"))


def _asset_paths(workloads):
    return {item["path"].removeprefix("./") for trace in workloads
            for item in trace["workload"]["inputs"].values() if item["type"] == "safetensors"}


def moe_cases():
    rows = sorted(_workloads(MOE).values(), key=lambda row: row["workload"]["axes"]["seq_len"])
    splits = ([], [])
    for index, row in enumerate(rows):
        workload = row["workload"]
        uid = workload["uuid"]
        length = workload["axes"]["seq_len"]
        cases = splits[index % 2]
        phase = "holdout" if index % 2 else "public"
        cases.append({"case_id": f"{phase}-{len(cases)+1}", "seq_len": length, "batch_size": length,
                      "workload_id": uid, "seed": int(uid[:8], 16)})
    return splits


def moe_assets():
    return json.loads((DATA / f"{MOE}_assets.json").read_text())


def asset_mounts(payload):
    """Resolve only the pinned, phase-scoped resources for a Worker launch."""
    assets = payload.get("assets", {})
    needed = _asset_paths(payload["workloads"])
    if needed != assets.keys():
        raise AssetError("FlashInfer workload assets do not match the saved phase")
    mounts = []
    moe = payload["definition"]["name"] == MOE if assets else False
    pinned = (moe_assets() if moe else _gqa_metadata()["assets"]) if assets else {}
    for name, expected in sorted(assets.items()):
        if pinned.get(name) != expected or expected is None:
            raise AssetError(f"Unrecognized pinned workload asset {name}")
        if moe:
            from .trace_catalog import CACHE
            path = CACHE / name
        else:
            path = DATA / name
        if not path.is_file():
            raise AssetError(f"Missing official workload asset {path.name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise AssetError(f"Official workload asset hash mismatch: {path.name}")
        mounts.append((path, name))
    return mounts


def manifest(task, public, holdout, *, subset=False, reference=False):
    if task not in UPSTREAM_BASELINES:
        raise ValueError(f"No FlashInfer-Bench adapter for {task}")
    definition = json.loads((DATA / f"{task}.json").read_text())
    original = json.loads((DATA / f"{UPSTREAM_BASELINES[task]}.json").read_text())
    workloads = _workloads(task)
    cases = [*public, *holdout]
    paged = _gqa_metadata() if task == GQA else {}
    expected_ids = set(paged["public"] + paged["holdout"]) if paged else workloads.keys()
    selected = {case["workload_id"] for case in cases}
    valid = selected <= expected_ids if subset else selected == expected_ids
    if not valid or len(selected) != len(cases) or not public or not holdout:
        raise ValueError(f"Official workload UUIDs do not match the {task} split")
    workloads = {case["workload_id"]: workloads[case["workload_id"]] for case in cases}
    for case in cases:
        workload = workloads[case["workload_id"]]["workload"]
        validate_workload(definition, workload, case)

    # Archive the upstream Solution identity and use a DPS adapter for the
    # Definition's output and mutation contract.
    if task == MOE:
        baseline = original
        if reference:
            baseline = {**original, "name": "moe_pytorch_reference", "spec": {**original["spec"],
                        "target_hardware": ["cuda"], "dependencies": ["torch"]},
                        "sources": [{"path": "main.py", "content": definition["reference"]}]}
    else:
        baseline = {
            "name": {TASK_ID: BASELINE_ID, FUSED: "flashinfer_fused_add_rmsnorm_h4096_dps",
                     GQA: "flashinfer_gqa_paged_decode_dps"}[task],
            "definition": task,
            "author": "baseline",
            "spec": {**original["spec"], "target_hardware": ["cuda"], "destination_passing_style": True},
            "sources": [{"path": "main.py", "content": (
                "from flashinfer.norm import rmsnorm\n\n"
                "def run(hidden_states, weight, output):\n"
                f"    rmsnorm(hidden_states, weight, eps={EPS!r}, out=output)\n"
            ) if task == TASK_ID else (DATA / f"{task}_baseline.py").read_text(encoding="utf-8")}],
        }
    assets = moe_assets() if task == MOE else paged.get("assets", {})
    return {
        "schema_version": 1,
        "trace_revision": TRACE_REVISION,
        "bench_revision": BENCH_REVISION,
        "candidate_dependencies": {"binding": "torch", "library_operators": False},
        "definition": definition,
        "definition_hash": content_hash(definition),
        "source_baseline": original["name"],
        "source_baseline_hash": content_hash(original),
        "baseline": baseline,
        "baseline_hash": content_hash(baseline),
        "assets": {name: assets[name] for name in sorted(_asset_paths(workloads.values()))},
        "workloads": workloads,
    }


def request(config, cases):
    frozen = config["flashinfer_bench"]
    workloads = [frozen["workloads"][case["workload_id"]] for case in cases]
    payload = {
        "definition": frozen["definition"],
        "definition_hash": frozen["definition_hash"],
        "baseline": frozen["baseline"],
        "baseline_hash": frozen["baseline_hash"],
        "assets": frozen.get("assets", {}),
        "trials": config["trials"],
        "timeout_seconds": config["worker_timeout"],
        "expected_runtime": frozen.get("runtime"),
        "expected_eval_config": frozen.get("resolved_config"),
    }
    if config.get("evaluation_protocol") == BENCHMARK_V1:
        payload.update(benchmark=frozen["benchmark"], policy=frozen["policy"],
                       clock_range_mhz=config.get("gpu_clock_range_mhz"),
                       expected_input_hashes=frozen.get("trial_input_hashes", {}))
    return restrict(payload, workloads)


def restrict(payload, workloads):
    selected = {**payload, "workloads": workloads,
                "assets": {name: payload["assets"][name] for name in sorted(_asset_paths(workloads))}}
    if payload.get("expected_input_hashes"):
        selected["expected_input_hashes"] = {trace["workload"]["uuid"]: payload["expected_input_hashes"][trace["workload"]["uuid"]]
                                            for trace in workloads}
    return selected


def validate_workload(definition, workload, case):
    axes = workload["axes"]
    inputs = workload["inputs"]
    expected = {name: case.get(name) for name, spec in definition["axes"].items() if spec["type"] == "var"}
    if axes != expected or workload["uuid"] != case["workload_id"] or inputs.keys() != definition["inputs"].keys():
        raise ValueError(f"Official workload axes or inputs do not match saved case {case['workload_id']}")
    if definition["name"] == GQA:
        if (any(inputs[name] != {"type": "random"} for name in ("q", "k_cache", "v_cache"))
                or any(inputs[name]["type"] != "safetensors" or inputs[name]["tensor_key"] != name
                       for name in ("kv_indptr", "kv_indices"))
                or inputs["sm_scale"]["type"] != "scalar" or axes["len_indptr"] != axes["batch_size"] + 1):
            raise ValueError(f"Invalid official GQA workload {case['workload_id']}")
    elif definition["name"] == MOE:
        for name, spec in inputs.items():
            kind = ("safetensors" if name in ("routing_logits", "routing_bias") else
                    "scalar" if name in ("local_expert_offset", "routed_scaling_factor") else "random")
            if spec["type"] != kind or (kind == "safetensors" and spec["tensor_key"] != name):
                raise ValueError(f"Invalid MoE input {name}")
    elif any(item != {"type": "random"} for item in inputs.values()):
        raise ValueError(f"Unsupported random workload inputs for {case['workload_id']}")
