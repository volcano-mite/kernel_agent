"""Host-side task descriptions, manifests and source templates."""

import json
from pathlib import Path

from . import flashinfer_bench as fib, rmsnorm
from .normalization import NATIVE_FUSED, NORMALIZATION

DEFAULT = rmsnorm.TASK_ID
STEMS = {**{task: spec.api for task, spec in NORMALIZATION.items()},
         fib.GQA: "gqa_paged_decode"}
CONTRACTS = {
    fib.GQA: "Paged GQA decode with contiguous BF16 q[B,32,128] and K/V[P,1,8,128] in NHD layout. "
             "Read the official int32 kv_indptr[B+1], kv_indices and FP32 sm_scale. Write preallocated "
             "output[B,32,128] in BF16 and base-2 log-sum-exp lse[B,32] in FP32. Preserve all inputs.",
}
TRACE = json.loads(Path(__file__).with_name("flashinfer_trace.json").read_text(encoding="utf-8"))
TRACE_REPOSITORY = "https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace"


def revision(task):
    if task == fib.GQA or (task in NORMALIZATION and task != NATIVE_FUSED):
        return f"flashinfer-trace@{TRACE['revision']}"
    return "kernel-agent-local-v1"


def baseline(task):
    if task in NORMALIZATION:
        return f"flashinfer.norm.{NORMALIZATION[task].api}"
    if task == fib.GQA:
        return "flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper"
    return None


def normalization_contract(task):
    spec = NORMALIZATION[task]
    shape = f"All tensors are contiguous BF16. Input is [batch,{spec.width}], weight is [{spec.width}]."
    if spec.fused:
        formula = f"Residual matches input. Compute s = FP32(input) + FP32(residual), then y = BF16(RMSNorm(s, weight, eps={spec.eps:g}))."
    else:
        formula = f"Compute y = BF16(RMSNorm(FP32(input), weight, eps={spec.eps:g}))."
    outputs = ("Write y to output, which aliases input, and write BF16(s) to residual. Preserve weight."
               if spec.in_place else "Write y to the separate preallocated output. Preserve all inputs.")
    return f"{shape} {formula} {outputs}"


def experiment_catalog():
    entries = []
    base = f"{TRACE_REPOSITORY}/blob/{TRACE['revision']}"
    for task in sorted(NORMALIZATION, key=lambda task: (
            NORMALIZATION[task].in_place, NORMALIZATION[task].fused, NORMALIZATION[task].width)):
        spec = NORMALIZATION[task]
        trace_task = "fused_add_rmsnorm_h4096" if task == NATIVE_FUSED else task
        public, holdout = manifests(task)
        entries.append({
            "task": task,
            "flashinfer_bench": task in fib.UPSTREAM_BASELINES,
            "benchmark_v1": task in fib.V1_TASKS,
            "label": f"{task} · 原地双输出" if task == NATIVE_FUSED else task,
            "contract": normalization_contract(task),
            "flashinfer": baseline(task),
            "copies_inputs": spec.fused and not spec.in_place,
            "definition": ("https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html"
                           if task == NATIVE_FUSED else f"{base}/definitions/rmsnorm/{trace_task}.json"),
            "workloads": f"{base}/workloads/rmsnorm/{trace_task}.jsonl",
            "public_batches": [case["batch_size"] for case in public],
            "holdout_count": len(holdout),
        })
    public, holdout = manifests(fib.GQA)
    workloads = fib.manifest(fib.GQA, public, holdout)
    asset_error = None
    try:
        fib.asset_mounts({**workloads, "workloads": list(workloads["workloads"].values())})
    except fib.AssetError as exc:
        asset_error = str(exc)
    entries.append({
        "task": fib.GQA, "label": f"{fib.GQA} · 分页 GQA", "flashinfer_bench": True,
        "benchmark_v1": True, "official_only": True,
        "contract": CONTRACTS[fib.GQA], "flashinfer": baseline(fib.GQA), "copies_inputs": False,
        "definition": f"{base}/definitions/gqa_paged/{fib.GQA}.json",
        "workloads": f"{base}/workloads/gqa_paged/{fib.GQA}.jsonl",
        "public_batches": [case["batch_size"] for case in public],
        "public_kv_indices": [case["num_kv_indices"] for case in public], "holdout_count": len(holdout),
        "asset_error": asset_error,
    })
    return {"revision": TRACE["revision"], "tasks": entries}


def manifests(task):
    if task == fib.GQA:
        return fib.gqa_cases()
    if task in NORMALIZATION:
        trace_task = "fused_add_rmsnorm_h4096" if task == NATIVE_FUSED else task
        workloads = dict(TRACE["workloads"][trace_task])
        if NORMALIZATION[task].width == rmsnorm.HIDDEN_SIZE:
            def with_workload(cases):
                return [{**case, "workload_id": workloads[case["batch_size"]]} for case in cases]

            return with_workload(rmsnorm.PUBLIC_CASES), with_workload(rmsnorm.HOLDOUT_CASES)

        public, holdout = [], []
        for index, (batch, workload) in enumerate(workloads.items()):
            split, cases = ("public", public) if index % 2 == 0 else ("holdout", holdout)
            cases.append({"case_id": f"{split}-{len(cases) + 1}", "batch_size": batch,
                          "workload_id": workload, "seed": int(workload.split("-")[0], 16)})
        return public, holdout
    raise ValueError(f"Unknown task: {task}")


def source_path(task, initial):
    if initial not in {"starter", "golden"}:
        raise ValueError("Unknown initial implementation")
    return Path(__file__).with_name(f"{STEMS[task]}_{'golden' if task == fib.GQA else initial}.cu")


def source_text(task, initial):
    source = source_path(task, initial).read_text(encoding="utf-8")
    if task == fib.GQA and initial == "starter":
        return source.replace("kWriteLse = true", "kWriteLse = false")
    if task in NORMALIZATION:
        spec = NORMALIZATION[task]
        source = source.replace("kHiddenSize = 4096", f"kHiddenSize = {spec.width}")
        source = source.replace("kEpsilon = 1e-5f", f"kEpsilon = {spec.eps:g}f")
        if spec.in_place:
            source = source.replace("kWriteResidual = false", "kWriteResidual = true")
    return source


def initialize_workspace(path, task, initial):
    if task == DEFAULT:
        rmsnorm.initialize_workspace(path, initial)
        return
    path.mkdir(parents=True, exist_ok=True)
    filename = STEMS[task] + ".cu"
    (path / filename).write_text(source_text(task, initial), encoding="utf-8")
    if task == fib.GQA:
        public, _ = manifests(task)
        workloads = "\n".join(
            f"| {case['workload_id']} | {case['batch_size']} | {case['num_pages']} | {case['num_kv_indices']} |"
            for case in public
        )
        (path / "TASK.md").write_text(f"""# CUDA experiment · {task}

{CONTRACTS[task]}
Each query head uses KV head `query_head / 4`. For each request, gather the cache
pages listed in its range of kv_indices. Compute softmax of FP32 dot products
scaled by sm_scale, weighted V, and log-sum-exp divided by ln(2). Write both
outputs. An empty range has zero output and negative-infinity LSE. The selected
official workloads all have nonempty ranges.

| Public workload UUID | Batch | Cache pages | KV indices |
| --- | --- | --- | --- |
{workloads}

Implement `{filename}` with native CUDA and PyTorch's current stream.
The harness supplies the binding. Existing library operators are disallowed.

```cpp
void run({fib.GQA_SIGNATURE});
// Optional: one call per workload before correctness and timed runs.
void prepare({fib.GQA_PREPARE});
```

Preparation can depend on page tables and scale. It receives no Q/K/V or output
tensors. All trials in a workload share page-table values. Measure the starting
kernel and submit the entire source to evaluate_kernel.
""", encoding="utf-8")
        return
    sizes = ", ".join(str(c["batch_size"]) for c in manifests(task)[0])
    spec = NORMALIZATION[task]
    contract = normalization_contract(task)
    atol, rtol = rmsnorm.ATOL, rmsnorm.RTOL
    signature = ("const torch::Tensor& input, const torch::Tensor& residual, "
                 "const torch::Tensor& weight, torch::Tensor output" if spec.fused else
                 "const torch::Tensor& input, const torch::Tensor& weight, torch::Tensor output")
    numerics = ("Compute (s * rsqrt(mean(s * s) + eps)) * FP32(weight) in FP32, "
                "rounding once at the output." if spec.fused else
                "Compute (x * rsqrt(mean(x * x) + eps)) * FP32(weight) in FP32, "
                "where x = FP32(input). Round once at the output.")
    if spec.in_place:
        numerics += " The residual update must equal the BF16-rounded sum exactly."

    guidance = ("Repair the incomplete starting implementation." if initial == "starter"
                else "Measure the correct starting implementation before tuning.")
    (path / "TASK.md").write_text(f"""# CUDA experiment · {task}

{contract} The public row counts are {sizes}. Support any positive row count.
{numerics} Write every output element. Use PyTorch's current CUDA stream.
Each element must be finite and satisfy absolute error <= {atol:g} or relative
error <= {rtol:g}, with abs(expected) + 1e-8 in the denominator.

Implement this entry point in `{filename}` using CUDA C++. The harness supplies
the binding. Do not call existing operator implementations or add dependencies.

```cpp
void run({signature});
```

Evaluate the starting kernel as written. {guidance}
Submit the entire source to evaluate_kernel with your run ID and leave the best
evaluated implementation in `{filename}`.
""", encoding="utf-8")
