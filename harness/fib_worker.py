"""Run the pinned FlashInfer-Bench protocol inside the existing GPU sandbox."""

import hashlib
import json
import math
import os
import re
import tempfile
import time
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from unittest.mock import patch

from tasks import flashinfer_bench as fib
from tasks.rmsnorm_workload import ATOL, RTOL

from .gpu_worker import (
    CompileError, RejectedSymbols, _build_extension, _compiler_report, _profile_call, _response, binding_source,
)


CANDIDATE_PREFIX = "kernel_agent_candidate_"
STATUS = {"PASSED": "passed", "COMPILE_ERROR": "compile_error", "TIMEOUT": "timeout",
          "INCORRECT_NUMERICAL": "wrong_answer", "INCORRECT_SHAPE": "wrong_answer",
          "INCORRECT_DTYPE": "wrong_answer"}


def _runtime(environment, paired=False):
    package = distribution("flashinfer-bench")
    provenance = json.loads(package.read_text("direct_url.json") or "{}")
    if (package.version != fib.BENCH_VERSION or
            provenance.get("vcs_info", {}).get("commit_id") != fib.BENCH_REVISION):
        raise ValueError(f"Install FlashInfer-Bench from pinned revision {fib.BENCH_REVISION}")
    timer = "cuda_event"
    if not paired:
        try:
            from cupti import cupti
            cupti_version = version("cupti-python")
            if int(cupti_version.split(".")[0]) >= 13:
                timer = f"cupti/{cupti_version}"
        except (ImportError, PackageNotFoundError, OSError, ValueError):
            pass
    driver = None
    try:
        release = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8")
        if match := re.search(r"NVRM version:[^\n]*?\b(\d+\.\d+(?:\.\d+)?)\b", release):
            driver = match[1]
    except OSError:
        pass
    return {
        **environment, "flashinfer": version("flashinfer-python"),
        "nvidia_driver": driver,
        "flashinfer_bench": package.version, "flashinfer_bench_revision": fib.BENCH_REVISION,
        "timer": timer, "cold_l2": True, "cuda_graph": False,
        "latency_aggregation": "median_of_trial_medians" if paired else "mean_of_trial_medians",
    }


def _solution_process(conn, device, definition, solution, config):
    """Keep native dependency auditing in the upstream isolated child."""
    import torch
    from flashinfer_bench.bench.evaluators import resolve_evaluator
    from flashinfer_bench.bench.runner import isolated_runner
    from flashinfer_bench.compile import Runnable, RunnableMetadata
    from flashinfer_bench.compile.builders.torch_builder import TorchBuilder

    candidate = solution.name.startswith(CANDIDATE_PREFIX)
    paged = definition.name == fib.GQA
    if not candidate and not paged and definition.name != fib.FUSED:
        return isolated_runner._solution_worker_main(conn, device, definition, solution, config)

    def build(builder, definition, solution):
        directory = Path(os.environ["KERNEL_AGENT_FIB_BUILD"])
        try:
            module, compiler = _build_extension(solution.sources[0].content, directory, solution.sources[1].content)
        except Exception as exc:
            if compiler := getattr(exc, "compiler", None):
                print(compiler["log"], flush=True)
            raise
        print(compiler["log"], flush=True)
        runnable = Runnable(module.run, RunnableMetadata(
            build_type="torch", definition_name=definition.name, solution_name=solution.name,
            destination_passing_style=True, definition=definition,
        ))
        runnable.prepare = getattr(module, "prepare", None)
        return runnable

    evaluator = resolve_evaluator(definition)
    original_check = evaluator.check_correctness

    def check(cls, definition, sol_runnable, inputs, ref_outputs, cfg, log_path, device):
        if paged:
            prepare = getattr(sol_runnable, "prepare", None) or getattr(sol_runnable._callable, "prepare", None)
            _prepare(torch, prepare, inputs[0], device)

        def guarded(*args):
            input_count = len(definition.inputs)
            protected = [(arg, arg.clone()) for arg in args[:input_count] if isinstance(arg, torch.Tensor)]
            outputs = args[input_count:]
            layouts = [(out.shape, out.dtype, out.stride(), out.data_ptr()) for out in outputs]
            for out in outputs:
                out.fill_(torch.nan)
            sol_runnable(*args)
            def bytes_view(tensor):
                return tensor.contiguous().reshape(-1).view(torch.uint8)

            if any(not torch.equal(bytes_view(arg), bytes_view(initial)) for arg, initial in protected):
                raise ValueError("input_modified")
            if any((out.shape, out.dtype, out.stride(), out.data_ptr()) != layout
                   for out, layout in zip(outputs, layouts, strict=True)):
                raise ValueError("output_layout")
            if paged:
                for name, out in zip(definition.outputs, outputs, strict=True):
                    if not torch.isfinite(out).all().item():
                        raise ValueError(f"nonfinite_output:{name}")

        checked = Runnable(guarded, sol_runnable.metadata)
        return original_check(definition, checked, inputs, ref_outputs, cfg, log_path, device)

    with (patch.object(TorchBuilder, "build", build),
          patch.object(evaluator, "check_correctness", classmethod(check))):
        return isolated_runner._solution_worker_main(conn, device, definition, solution, config)


def _prepare(torch, prepare, inputs, device):
    if prepare is None:
        print("kernel_agent_prepare_us=0", flush=True)
        return
    indptr, indices, scale = inputs[3:6]
    originals = indptr.clone(), indices.clone()
    torch.cuda.synchronize(device)
    start = time.monotonic_ns()
    prepare(indptr, indices, scale)
    torch.cuda.synchronize(device)
    elapsed_us = (time.monotonic_ns() - start) / 1000
    if not torch.equal(indptr, originals[0]) or not torch.equal(indices, originals[1]):
        raise ValueError("input_modified during prepare")
    print(f"kernel_agent_prepare_us={elapsed_us:.3f}", flush=True)


def _benchmark(torch, definition, workloads, cases, solutions, config):
    from flashinfer_bench.bench import Benchmark
    from flashinfer_bench.bench.runner import isolated_runner
    from flashinfer_bench.data import TraceSet

    name = definition.name
    trace_set = TraceSet(root=Path.cwd() if name in (fib.MOE, fib.GQA) else None,
                         definitions={name: definition}, solutions={name: solutions}, workloads={})
    traces = []
    elapsed = {}
    with tempfile.TemporaryDirectory(prefix="kernel-agent-fib-") as directory:
        # This spawn entry point is pinned with the upstream runner. It uses
        # the normal worker and evaluator with our existing CUDA symbol audit.
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(isolated_runner, "_solution_worker_main", _solution_process))
            hooks.enter_context(patch.dict(os.environ, {"KERNEL_AGENT_FIB_BUILD": directory}))
            if name == fib.MOE:
                # The isolated child shares the device, but not the parent's allocator.
                # Return cached FP32 reference temporaries before starting the child.
                run_ref = isolated_runner.SubprocessWorker.run_ref
                def release_reference_cache(worker, *args, **kwargs):
                    handle = run_ref(worker, *args, **kwargs)
                    torch.cuda.empty_cache()
                    return handle
                hooks.enter_context(patch.object(isolated_runner.SubprocessWorker, "run_ref", release_reference_cache))
            bench = Benchmark(trace_set, config)
            try:
                for case, workload in zip(cases, workloads, strict=True):
                    trace_set.workloads[name] = [workload]
                    torch.manual_seed(case["seed"])
                    start = time.monotonic()
                    result = bench.run_all(dump_traces=False)
                    elapsed[case["case_id"]] = time.monotonic() - start
                    traces.extend(result.traces.get(name, []))
            finally:
                bench.close()
    return traces, elapsed


def _latency(evaluation):
    if evaluation.status.value != "PASSED" or evaluation.performance is None:
        return None
    value = evaluation.performance.latency_ms * 1000
    return value if math.isfinite(value) and value > 0 else None


def _results(traces, cases, baseline, other, preflight):
    pairs = {(trace.workload.uuid, trace.solution): trace.evaluation for trace in traces}
    expected = {(case["workload_id"], name) for case in cases for name in (baseline, other)}
    if set(pairs) != expected or len(traces) != len(expected):
        return _response("infrastructure_error", "benchmark", detail="Incomplete FlashInfer-Bench trace matrix")

    rows = []
    status = "passed"
    for case in cases:
        uid = case["workload_id"]
        reference = pairs[uid, baseline]
        candidate = pairs[uid, other]
        reference_us = _latency(reference)
        candidate_us = _latency(candidate)
        if reference_us is None or (preflight and candidate_us is None):
            failed = reference if reference_us is None else candidate
            reason = _contract_error(failed.log) or (failed.log.strip().splitlines() or [""])[-1][:350]
            return _response("infrastructure_error", "baseline", rows,
                             detail=f"FlashInfer baseline {uid}: {failed.status.value} {reason}".strip())
        case_status = STATUS.get(candidate.status.value, "runtime_error")
        contract_error = _contract_error(candidate.log)
        if contract_error:
            case_status = "wrong_answer"
        if candidate.status.value == "PASSED" and candidate_us is None:
            return _response("infrastructure_error", "benchmark", rows, detail=f"Invalid latency for {uid}")
        if case_status != "passed" and status == "passed":
            status = case_status
        row = {"case_id": case["case_id"], "batch_size": case["batch_size"], "workload_id": uid,
               "status": case_status, "flashinfer_latency_us": reference_us}
        for axis in ("seq_len", "num_pages", "num_kv_indices"):
            if axis in case:
                row[axis] = case[axis]
        for prefix, evaluation in (("flashinfer_", reference), ("", candidate)):
            match = re.search(r"^kernel_agent_prepare_us=([0-9.]+)$", evaluation.log, re.MULTILINE)
            if match:
                row[f"{prefix}prepare_us"] = float(match[1])
        if candidate_us is not None:
            row["latency_us"] = candidate_us
            row["flashinfer_speedup"] = reference_us / candidate_us
            row["flashinfer_delta_us"] = reference_us - candidate_us
        else:
            row["detail"] = contract_error or candidate.status.value
        performance = candidate.performance
        if performance and math.isfinite(performance.reference_latency_ms) and performance.reference_latency_ms > 0:
            row["eager_latency_us"] = performance.reference_latency_ms * 1000
        correctness = candidate.correctness
        if correctness:
            for name in ("max_absolute_error", "max_relative_error"):
                value = getattr(correctness, name)
                if value is not None and math.isfinite(value):
                    row[name] = value
        rows.append(row)
    result = _response(status, "benchmark", rows)
    if preflight:
        result["aa_noise_log"] = max(abs(math.log(row["flashinfer_speedup"])) for row in rows)
    elif status == "compile_error":
        log = next((trace.evaluation.log for trace in traces if trace.solution == other
                    and trace.evaluation.status.value == "COMPILE_ERROR"), "")
        if "references an existing operator implementation" in log:
            result["status"] = "rejected"
        result["compiler"] = _compiler_report(log[-6000:], len(log) > 6000)
    else:
        log = next((trace.evaluation.log for trace in traces if trace.solution == other
                    and "ptxas" in trace.evaluation.log), "")
        if log:
            result["compiler"] = _compiler_report(log[-8000:], len(log) > 8000)
    return result


def _contract_error(log):
    if "ValueError: output_layout" in log:
        return "Output shape, dtype, strides, or storage changed"
    if "ValueError: input_modified" in log or "input_modified during prepare" in log:
        return "Candidate modified a read-only input"
    if match := re.search(r"ValueError: nonfinite_output:(\w+)", log):
        return f"Output {match[1]} contains unwritten or non-finite values"
    return None


def _load_inputs(definition, workload):
    from flashinfer_bench.bench.utils import load_safetensors

    try:
        tensors = load_safetensors(definition, workload, Path.cwd())
        if definition.name == fib.MOE:
            return tensors
        indptr, indices = tensors["kv_indptr"], tensors["kv_indices"]
        if (indptr[0].item() != 0 or indptr[-1].item() != indices.numel()
                or not (indptr[1:] > indptr[:-1]).all().item()):
            raise ValueError("kv_indptr must start at zero, end at the index count and describe nonempty sequences")
        if indices.min().item() < 0 or indices.max().item() >= workload.axes["num_pages"]:
            raise ValueError("kv_indices contains an out-of-range page ID")
    except (KeyError, RuntimeError, ValueError, OSError) as exc:
        raise ValueError(f"GQA page table for {workload.uuid}: {exc}") from exc
    return tensors


def probe(torch, request, environment):
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs
    from flashinfer_bench.bench.utils import gen_inputs
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import Definition, Trace

    frozen = request["fib"]
    definition = Definition.model_validate(frozen["definition"])
    case, = request["cases"]
    trace, = frozen["workloads"]
    fib.validate_workload(frozen["definition"], trace["workload"], case)
    workload = Trace.model_validate(trace).workload
    device = "cuda:0"
    torch.manual_seed(case["seed"])
    torch.set_float32_matmul_precision("highest")
    assets = _load_inputs(definition, workload) if definition.name in (fib.MOE, fib.GQA) else {}
    inputs = gen_inputs(definition, workload, device, assets)
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="kernel-agent-fib-probe-") as directory:
        extras = {"environment": environment}
        if request.get("profile_target") == "eager":
            reference = BuilderRegistry.get_instance().build_reference(definition)
            def call():
                return reference(*inputs)
        else:
            try:
                module, compiler = _build_extension(request["source"], Path(directory), binding_source(definition.name))
            except CompileError as exc:
                return _response("rejected" if isinstance(exc, RejectedSymbols) else "compile_error",
                                 "compile", detail=str(exc), compiler=exc.compiler)
            extras["compiler"] = compiler
            outputs = allocate_outputs(definition, inputs, device)
            try:
                _prepare(torch, getattr(module, "prepare", None), inputs, device)
            except Exception as exc:
                return _response("runtime_error", "prepare", detail=str(exc)[:1500], **extras)

            def call():
                return module.run(*inputs, *outputs)
        try:
            if request.get("profile"):
                _profile_call(torch, call)
            else:
                call()
                torch.cuda.synchronize()
        except Exception as exc:
            return _response("runtime_error", "probe", detail=str(exc)[:1500], **extras)
    return _response("passed", "probe", **extras)


def run(torch, request, source, cases, warmups, samples, environment):
    from flashinfer_bench.bench import BenchmarkConfig
    from flashinfer_bench.data import Definition, Solution, Trace

    frozen = request["fib"]
    preflight = request.get("operation") == "preflight"
    runtime = _runtime(environment)
    expected = frozen["expected_runtime"]
    if expected is not None and any(runtime.get(key) != value for key, value in expected.items()):
        return _response("infrastructure_error", "initialize",
                         detail="GPU or benchmark runtime changed since baseline preflight")
    if any(fib.content_hash(frozen[name]) != frozen[f"{name}_hash"] for name in ("definition", "baseline")):
        return _response("infrastructure_error", "initialize", detail="Frozen Definition or baseline hash mismatch")
    definition = Definition.model_validate(frozen["definition"])
    workloads = [Trace.model_validate(workload) for workload in frozen["workloads"]]
    task = request["task"]
    if definition.name != task or task not in fib.UPSTREAM_BASELINES or any(t.definition != task for t in workloads):
        return _response("infrastructure_error", "initialize", detail="Official workload does not match saved run")
    for case, trace in zip(cases, frozen["workloads"], strict=True):
        fib.validate_workload(frozen["definition"], trace["workload"], case)
    if task == fib.MOE and frozen["baseline"]["name"] == fib.UPSTREAM_BASELINES[fib.MOE] and "B200" not in runtime["gpu"]:
        return _response("infrastructure_error", "baseline", detail="Official MoE baseline targets NVIDIA B200. Select PyTorch reference for this GPU.")
    if task in (fib.MOE, fib.GQA):
        torch.set_float32_matmul_precision("highest")
        for trace in workloads:
            _load_inputs(definition, trace.workload)

    baseline = Solution.model_validate(frozen["baseline"])
    if preflight:
        other = Solution.model_validate({**frozen["baseline"], "name": f"{baseline.name}_aa"})
    else:
        other = Solution.model_validate({
            "name": CANDIDATE_PREFIX + hashlib.sha256(source.encode()).hexdigest(),
            "definition": task, "author": "kernel-agent",
            "spec": {"binding": "torch", "language": "cuda", "target_hardware": [runtime["gpu"]],
                     "entry_point": "binding.cpp::run", "destination_passing_style": True},
            "sources": [{"path": "candidate.cu", "content": source},
                        {"path": "binding.cpp", "content": binding_source(task, task == fib.FUSED)}],
        })
    expected_config = frozen.get("expected_eval_config")
    if expected_config is None:
        matched_ratio = None if task == fib.MOE else 1.0
    else:
        matched_ratio = expected_config["required_matched_ratio"]
    config = BenchmarkConfig.default(
        use_isolated_runner=True, profile_baseline=True,
        timeout_seconds=math.ceil(frozen["timeout_seconds"]), warmup_runs=warmups,
        iterations=samples, num_trials=frozen["trials"], atol=ATOL, rtol=RTOL,
        required_matched_ratio=matched_ratio,
    )
    resolved = config.resolve_eval_config(definition).model_dump(mode="json")
    if expected_config is not None and resolved != expected_config:
        return _response("infrastructure_error", "initialize",
                         detail="Effective evaluator settings changed since baseline preflight")
    traces, elapsed = _benchmark(torch, definition, workloads, cases, [baseline, other], config)
    result = _results(traces, cases, baseline.name, other.name, preflight)
    if frozen["baseline"]["name"] == "moe_pytorch_reference":
        for row in result["cases"]:
            row["eager_latency_us"] = row.pop("flashinfer_latency_us")
            row.pop("flashinfer_speedup", None)
            row.pop("flashinfer_delta_us", None)
    result["environment"] = runtime
    result["fib_artifacts"] = {
        "resolved_config": resolved,
        "solutions": [solution.model_dump(mode="json") for solution in (baseline, other)],
        "traces": [json.loads(trace.model_dump_json()) for trace in traces],
        "workload_seconds": elapsed,
    }
    return result
