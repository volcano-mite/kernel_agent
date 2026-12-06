"""Benchmark v1. Schedule each trial across isolated implementations on one GPU."""

import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from tasks import flashinfer_bench as fib

from .fib_worker import CANDIDATE_PREFIX, _load_inputs, _results, _runtime
from .gpu_worker import (
    CompileError, InfrastructureError, RejectedSymbols, _build_extension, _profile_call, _response, binding_source,
)


DEVICE = "cuda:0"


def _tensor_bytes(torch, tensor):
    return tensor.detach().contiguous().view(torch.uint8)


def _input_hash(torch, inputs):
    hashes = [hashlib.sha256(memoryview(_tensor_bytes(torch, value).cpu().numpy())).hexdigest()
              if isinstance(value, torch.Tensor) else value for value in inputs]
    return fib.content_hash(hashes)


def _layout(tensor):
    return tuple(tensor.shape), tensor.dtype, tensor.stride(), tensor.data_ptr()


def _timed_samples(torch, call, restore, flush, warmups, count):
    for _ in range(warmups):
        restore()
        call()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(count):
        restore()
        flush.add_(1)
        start.record()
        call()
        stop.record()
        stop.synchronize()
        latency = start.elapsed_time(stop) * 1000
        if not math.isfinite(latency) or latency <= 0:
            raise InfrastructureError("CUDA Event returned an invalid latency")
        samples.append(latency)
    return samples


def _check_launch(torch, call, symbols):
    if not symbols:
        raise RejectedSymbols("Compiled candidate contains no CUDA kernel entry points", {})
    names = subprocess.run(["c++filt", *symbols], check=True, capture_output=True, text=True).stdout.splitlines()
    names = {name.removeprefix("void ").split("(")[0].strip() for name in [*names, *symbols]}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        call()
        torch.cuda.synchronize()
    events = {event.name.removeprefix("void ").split("(")[0].strip() for event in profile.events()
              if event.device_type == torch.autograd.DeviceType.CUDA}
    if not names.intersection(events):
        raise RejectedSymbols("Candidate did not launch a compiled CUDA kernel during the audited call", {})


def _working_call(torch, definition, benchmark, run, candidate, originals):
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs

    inputs = [value.clone() if isinstance(value, torch.Tensor) else value for value in originals]
    by_name = dict(zip(definition.inputs, inputs, strict=True))
    aliases = benchmark["output_aliases"]
    if aliases:
        outputs = [by_name[aliases[name]] for name in definition.outputs]
        source = dict(zip(definition.inputs, originals, strict=True))
        modified = [(by_name[name], source[name]) for name in aliases.values()]
        # The existing native task ABI takes input as the output alias.
        args = (*inputs, outputs[0]) if candidate else inputs
    else:
        outputs = allocate_outputs(definition, inputs, DEVICE)
        modified = []
        args = (*inputs, *outputs)

    def restore():
        for buffer, initial in modified:
            buffer.copy_(initial)

    def call():
        run(*args)

    return call, restore, outputs, by_name


def _verify_call(torch, definition, benchmark, run, candidate, originals, symbols):
    call, _, outputs, by_name = _working_call(torch, definition, benchmark, run, candidate, originals)
    named_originals = dict(zip(definition.inputs, originals, strict=True))
    protected = [(by_name[name], _layout(by_name[name]), named_originals[name])
                 for name in benchmark["readonly_inputs"] if isinstance(by_name[name], torch.Tensor)]
    layouts = [_layout(out) for out in outputs]
    for name, out in zip(definition.outputs, outputs, strict=True):
        if name not in benchmark["output_aliases"]:
            out.fill_(torch.nan)
    if symbols is None:
        call()
    else:
        _check_launch(torch, call, symbols)
    torch.cuda.synchronize()
    for value, layout, original in protected:
        if _layout(value) != layout or not torch.equal(_tensor_bytes(torch, value), _tensor_bytes(torch, original)):
            raise ValueError("input_modified")
    if any(_layout(out) != layout for out, layout in zip(outputs, layouts, strict=True)):
        raise ValueError("output_layout")
    for name, out in zip(definition.outputs, outputs, strict=True):
        if not torch.isfinite(out).all().item():
            raise ValueError(f"nonfinite_output:{name}")
    return outputs


def _prepare(torch, setup, workload, tensors):
    if setup is None:
        return 0.0, ()
    indptr, indices = (tensors[name].to(device=DEVICE) for name in ("kv_indptr", "kv_indices"))
    original = indptr.clone(), indices.clone()
    metadata = indptr, indices, workload.inputs["sm_scale"].value
    torch.cuda.synchronize()
    start = time.monotonic_ns()
    setup(*metadata)
    torch.cuda.synchronize()
    elapsed = (time.monotonic_ns() - start) / 1000
    if not all(torch.equal(value, copy) for value, copy in zip(metadata[:2], original, strict=True)):
        raise ValueError("input_modified during prepare")
    return elapsed, metadata


def _build(definition, solution, directory, candidate):
    import torch
    from flashinfer_bench.compile import BuilderRegistry

    if candidate:
        os.environ["TORCH_CUDA_ARCH_LIST"] = ".".join(map(str, torch.cuda.get_device_capability()))
        module, compiler = _build_extension(solution.sources[0].content, directory, solution.sources[1].content,
                                            audit_links=True)
        return module.run, getattr(module, "prepare", None), compiler
    runnable = BuilderRegistry.get_instance().build(definition, solution)
    return runnable, getattr(runnable._callable, "prepare", None), {}


class _TrialRunner:
    def __init__(self, torch, definition, solution, directory, candidate, benchmark, l2_bytes):
        self.torch = torch
        self.definition = definition
        self.candidate = candidate
        self.benchmark = benchmark
        self.run, self.setup, self.compiler = _build(definition, solution, directory, candidate)
        self.symbols = [item["symbol"] for item in self.compiler.get("kernels", [])] if candidate else None
        self.flush = torch.zeros((2 * l2_bytes + 3) // 4, dtype=torch.float32, device=DEVICE)
        torch.cuda.synchronize()
        self.outputs = None

    def load(self, workload):
        self.outputs = None
        self.originals = None
        self.prepared = ()
        self.torch.cuda.empty_cache()
        self.workload = workload
        paged = self.definition.name == fib.GQA
        self.assets = _load_inputs(self.definition, workload) if paged else None
        prep_us, self.prepared = _prepare(self.torch, self.setup, workload, self.assets) if paged else (None, ())
        return prep_us

    def check(self, seed, input_hash, audit):
        from flashinfer_bench.bench.utils import gen_inputs

        self.outputs = None
        self.torch.manual_seed(seed)
        self.originals = gen_inputs(self.definition, self.workload, DEVICE, self.assets)
        if _input_hash(self.torch, self.originals) != input_hash:
            raise InfrastructureError("Trial inputs differ from the trusted input generator")
        self.outputs = _verify_call(self.torch, self.definition, self.benchmark, self.run, self.candidate,
                                    self.originals, self.symbols if audit else None)
        return self.outputs

    def measure(self, warmups, samples):
        call, restore, _, _ = _working_call(self.torch, self.definition, self.benchmark, self.run,
                                            self.candidate, self.originals)
        return _timed_samples(self.torch, call, restore, self.flush, warmups, samples)


def _child(conn, definition, solution, directory, candidate, benchmark, l2_bytes):
    import torch

    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(DEVICE)
        with torch.no_grad():
            runner = _TrialRunner(torch, definition, solution, directory, candidate, benchmark, l2_bytes)
            conn.send({"value": runner.compiler})
            while True:
                try:
                    operation, args = conn.recv()
                except EOFError:
                    return
                try:
                    conn.send({"value": getattr(runner, operation)(*args)})
                except RejectedSymbols as exc:
                    conn.send({"status": "rejected", "detail": str(exc), "compiler": exc.compiler})
                except ValueError as exc:
                    conn.send({"status": "wrong_answer", "detail": str(exc)})
                except InfrastructureError as exc:
                    conn.send({"status": "infrastructure_error", "detail": str(exc)})
                except Exception as exc:
                    conn.send({"status": "runtime_error", "detail": str(exc)[:1500]})
    except CompileError as exc:
        conn.send({"status": "rejected" if isinstance(exc, RejectedSymbols) else "compile_error",
                   "detail": str(exc), "compiler": exc.compiler})
    except Exception as exc:
        conn.send({"status": "infrastructure_error", "detail": str(exc)[:1500]})
    finally:
        conn.close()


class _FailedCall(Exception):
    def __init__(self, reply, role):
        self.reply = reply
        self.role = role
        super().__init__(reply["detail"])


class _IsolatedTrial:
    def __init__(self, conn, role, timeout):
        self.conn, self.role, self.timeout = conn, role, timeout

    def receive(self):
        if not self.conn.poll(self.timeout):
            raise _FailedCall({"status": "infrastructure_error", "detail": "Isolated trial did not respond"}, self.role)
        try:
            reply = self.conn.recv()
        except (OSError, EOFError) as exc:
            raise _FailedCall({"status": "infrastructure_error", "detail": "Isolated trial exited"}, self.role) from exc
        if "value" not in reply:
            raise _FailedCall(reply, self.role)
        return reply["value"]

    def call(self, operation, *args):
        try:
            self.conn.send((operation, args))
        except (OSError, EOFError) as exc:
            raise _FailedCall({"status": "infrastructure_error", "detail": "Isolated trial exited"}, self.role) from exc
        return self.receive()


@contextmanager
def _isolate(context, definition, solution, role, candidate, benchmark, l2_bytes, timeout):
    with tempfile.TemporaryDirectory(prefix="kernel-agent-paired-") as directory:
        receiver, sender = context.Pipe()
        process = context.Process(target=_child, args=(sender, definition, solution, Path(directory),
                                                       candidate, benchmark, l2_bytes))
        process.start()
        sender.close()
        try:
            yield _IsolatedTrial(receiver, role, timeout)
        finally:
            receiver.close()
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(3)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()


def _numeric_result(torch, outputs, reference, definition, benchmark, resolved):
    from flashinfer_bench.bench.utils import compute_error_stats

    abs_errors, rel_errors = [], []
    for name, actual, expected in zip(definition.outputs, outputs, reference, strict=True):
        abs_error, rel_error, mismatch, _ = compute_error_stats(actual, expected, resolved)
        abs_errors.append(abs_error)
        rel_errors.append(rel_error)
        if name in benchmark["exact_outputs"]:
            mismatch = not torch.equal(_tensor_bytes(torch, actual), _tensor_bytes(torch, expected))
        if mismatch:
            return {"max_absolute_error": max(abs_errors), "max_relative_error": max(rel_errors)}, f"{name}: incorrect output"
    return {"max_absolute_error": max(abs_errors), "max_relative_error": max(rel_errors)}, None


def _trace(workload, definition, solution, checks, samples, detail=None, status=None):
    from flashinfer_bench.bench.utils import make_eval
    from flashinfer_bench.data import Correctness, EvaluationStatus, Performance, Trace

    if status is None:
        status = "INCORRECT_NUMERICAL" if detail else "PASSED"
    if detail:
        performance = None
    else:
        latency = statistics.median(statistics.median(trial) for trial in samples)
        performance = Performance(latency_ms=latency / 1000)
    correctness = Correctness(**{key: max(item[key] for item in checks) for key in checks[0]}) if checks else None
    evaluation = make_eval(EvaluationStatus(status), device=DEVICE, correctness=correctness,
                           performance=performance, extra_msg=detail)
    return Trace(definition=definition.name, workload=workload, solution=solution.name, evaluation=evaluation)


def _trial_order(first, reverse):
    order = ("baseline", "candidate") if first == "baseline" else ("candidate", "baseline")
    return tuple(reversed(order)) if reverse else order


def _paired_workload(torch, definition, workload, case, roles, solutions, benchmark, resolved, reference,
                     reverse, monitor, expected_hashes):
    from flashinfer_bench.bench.evaluators.utils import normalize_result
    from flashinfer_bench.bench.utils import gen_inputs

    prep = {name: role.call("load", workload) for name, role in roles.items()}
    assets = _load_inputs(definition, workload) if definition.name == fib.GQA else None
    measurements = {name: [] for name in roles}
    checks = {name: [] for name in roles}
    bad = {}
    input_hashes, orders, telemetry = [], [], []
    for index, seed in enumerate(case["trial_seeds"]):
        torch.manual_seed(seed)
        inputs = gen_inputs(definition, workload, DEVICE, assets)
        input_hashes.append(_input_hash(torch, inputs))
        if expected_hashes and input_hashes[-1] != expected_hashes[index]:
            raise InfrastructureError(f"{workload.uuid}: trial inputs differ from preflight")
        expected = normalize_result(definition, reference(*inputs), DEVICE)
        orders.append(_trial_order(case["trial_order"][index], reverse))
        for name in orders[-1]:
            if name in bad:
                continue
            try:
                outputs = roles[name].call("check", seed, input_hashes[-1], index == 0)
                stats, failure = _numeric_result(torch, outputs, expected, definition, benchmark, resolved)
                del outputs
                checks[name].append(stats)
                if failure:
                    if name == "baseline" or not solutions[name].name.startswith(CANDIDATE_PREFIX):
                        raise InfrastructureError(f"{workload.uuid} {name}: {failure}")
                    bad[name] = ("INCORRECT_NUMERICAL", failure)
                    continue
                if (sample := monitor()) is not None:
                    telemetry.append({"trial": index + 1, "role": name, **sample})
                measurements[name].append(roles[name].call("measure", resolved.warmup_runs, resolved.iterations))
                if (sample := monitor()) is not None:
                    telemetry.append({"trial": index + 1, "role": name, **sample})
            except _FailedCall as exc:
                if name == "baseline" or not solutions[name].name.startswith(CANDIDATE_PREFIX):
                    raise InfrastructureError(f"{workload.uuid} {name}: {exc}") from exc
                if exc.reply["status"] in ("infrastructure_error", "rejected"):
                    raise
                bad[name] = ("RUNTIME_ERROR", str(exc))
            finally:
                torch.cuda.synchronize()
    if definition.name == fib.GQA and len(set(input_hashes)) < 2:
        raise InfrastructureError(f"{workload.uuid}: GQA requires distinct inputs after one preparation")
    traces = [_trace(workload, definition, solution, [] if name in bad and bad[name][0] == "RUNTIME_ERROR"
                     else checks[name], measurements[name], bad[name][1] if name in bad else None,
                     bad[name][0] if name in bad else None)
              for name, solution in solutions.items()]
    return traces, {"input_hashes": input_hashes, "trial_order": orders, "samples_us": measurements,
                    "prepare_us": prep, "telemetry": telemetry, "errors": {name: detail for name, (_, detail) in bad.items()}}


def _optional_nvml(nvml, function, handle, *args):
    try:
        return function(handle, *args)
    except nvml.NVMLError_NotSupported:
        return None


class _DeviceMonitor:
    def __init__(self, torch, environment, clock_range):
        import pynvml as nvml

        self.nvml = nvml
        nvml.nvmlInit()
        self.device = nvml.nvmlDeviceGetHandleByUUID("GPU-" + environment["gpu_uuid"].removeprefix("GPU-"))
        self.clock_range = clock_range
        # Keep the trusted parent context visible throughout the paired run.
        torch.empty(1, device=DEVICE)
        self.expected = self.processes()
        if len(self.expected) != 1:
            raise InfrastructureError("Selected GPU must be reserved for the benchmark Worker")
        self.initial_configuration = self.configuration()

    def processes(self):
        return {entry.pid for entry in self.nvml.nvmlDeviceGetComputeRunningProcesses(self.device)}

    def configuration(self):
        nvml, device = self.nvml, self.device
        return {
            "mode": "locked" if self.clock_range else "dynamic",
            "locked_graphics_mhz": self.clock_range,
            "application_graphics_mhz": _optional_nvml(nvml, nvml.nvmlDeviceGetApplicationsClock,
                                                        device, nvml.NVML_CLOCK_GRAPHICS),
            "application_memory_mhz": _optional_nvml(nvml, nvml.nvmlDeviceGetApplicationsClock,
                                                      device, nvml.NVML_CLOCK_MEM),
            "power_limit_mw": _optional_nvml(nvml, nvml.nvmlDeviceGetEnforcedPowerLimit, device),
        }

    def register(self):
        current = self.processes()
        if not self.expected < current or len(current) != len(self.expected) + 1:
            raise InfrastructureError("An unexpected GPU process appeared during benchmark setup")
        self.expected = current

    @contextmanager
    def watch(self):
        stop = threading.Event()
        self.observer_error = None

        def observe():
            while not stop.wait(0.1):
                try:
                    if self.processes() != self.expected:
                        raise InfrastructureError("An unexpected GPU process appeared during measurement")
                except Exception as exc:
                    self.observer_error = str(exc)
                    return

        thread = threading.Thread(target=observe, daemon=True)
        thread.start()
        try:
            yield
            if self.observer_error:
                raise InfrastructureError(self.observer_error)
        finally:
            stop.set()
            thread.join()

    def sample(self):
        nvml, device = self.nvml, self.device
        if self.observer_error:
            raise InfrastructureError(self.observer_error)
        if self.processes() != self.expected or self.configuration() != self.initial_configuration:
            raise InfrastructureError("GPU process or clock configuration changed during the benchmark")
        graphics = nvml.nvmlDeviceGetClockInfo(device, nvml.NVML_CLOCK_GRAPHICS)
        if self.clock_range and not self.clock_range[0] <= graphics <= self.clock_range[1]:
            raise InfrastructureError(f"Observed graphics clock {graphics} MHz is outside the configured lock range")
        return {"graphics_mhz": graphics, "memory_mhz": nvml.nvmlDeviceGetClockInfo(device, nvml.NVML_CLOCK_MEM),
                "temperature_c": _optional_nvml(nvml, nvml.nvmlDeviceGetTemperature, device, nvml.NVML_TEMPERATURE_GPU)}


def _command_version(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout.strip()


def _case_fields(case):
    return {key: case[key] for key in ("case_id", "batch_size", "workload_id", "num_pages", "num_kv_indices") if key in case}


def run(torch, request, source, cases, warmups, samples, environment):
    from flashinfer_bench.bench.config import ResolvedEvalConfig
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import Definition, Solution, Trace

    frozen = request["fib"]
    task = request["task"]
    definition = Definition.model_validate(frozen["definition"])
    if task not in fib.V1_TASKS or definition.name != task or frozen["benchmark"]["benchmark_id"] != task:
        raise InfrastructureError("Benchmark manifest does not match the selected v1 task")
    if any(fib.content_hash(frozen[key]) != frozen[f"{key}_hash"] for key in ("definition", "baseline")):
        raise InfrastructureError("Frozen Definition or baseline hash mismatch")
    if (warmups, samples, frozen["trials"]) != fib.DEFAULT_TIMING:
        raise InfrastructureError("Benchmark v1 requires the standard 10/50/3 timing configuration")

    workloads = [Trace.model_validate(trace).workload for trace in frozen["workloads"]]
    for case, trace in zip(cases, frozen["workloads"], strict=True):
        fib.validate_workload(frozen["definition"], trace["workload"], case)
        if trace["definition"] != task or len(set(case["trial_seeds"])) != frozen["trials"]:
            raise InfrastructureError("Frozen workload or trial seeds do not match the protocol")

    policy = frozen["policy"]
    resolved = ResolvedEvalConfig(warmup_runs=warmups, iterations=samples, num_trials=frozen["trials"],
                                  atol=policy["atol"], rtol=policy["rtol"],
                                  required_matched_ratio=policy["required_matched_ratio"], profile_baseline=False)
    resolved_json = resolved.model_dump(mode="json")
    expected = frozen["expected_eval_config"]
    if expected is not None and resolved_json != expected:
        raise InfrastructureError("Effective evaluation settings changed since baseline preflight")
    props = torch.cuda.get_device_properties(0)
    l2_bytes = props.L2_cache_size
    if l2_bytes <= 0:
        raise InfrastructureError("Unable to read device L2 cache capacity")
    monitor = _DeviceMonitor(torch, environment, frozen.get("clock_range_mhz"))
    runtime = _runtime(environment, paired=True)
    runtime.update(clock=monitor.initial_configuration, l2_cache_bytes=l2_bytes,
                   cuda_arch=f"{props.major}.{props.minor}", nvcc=_command_version("nvcc", "--version"),
                   cxx=_command_version(os.environ.get("CXX", "c++"), "--version"), python=platform.python_version())
    expected_runtime = frozen["expected_runtime"]
    if expected_runtime is not None and runtime != expected_runtime:
        raise InfrastructureError("GPU or benchmark runtime changed since baseline preflight")

    preflight = request.get("operation") == "preflight"
    baseline = Solution.model_validate(frozen["baseline"])
    if preflight:
        other = Solution.model_validate({**frozen["baseline"], "name": baseline.name + "_aa"})
    else:
        other = Solution.model_validate({
            "name": CANDIDATE_PREFIX + hashlib.sha256(source.encode()).hexdigest(),
            "definition": task, "author": "kernel-agent",
            "spec": {"binding": "torch", "language": "cuda", "target_hardware": [runtime["gpu"]],
                     "entry_point": "binding.cpp::run", "destination_passing_style": task != fib.INPLACE},
            "sources": [{"path": "candidate.cu", "content": source},
                        {"path": "binding.cpp", "content": binding_source(task, task == fib.INPLACE)}],
        })
    solutions = {"baseline": baseline, "candidate": other}
    benchmark = frozen["benchmark"]
    traces, trials, elapsed = [], {}, {}
    compiler = {}
    torch.set_float32_matmul_precision("highest")
    reference = BuilderRegistry.get_instance().build_reference(definition)
    with torch.no_grad(), ExitStack() as stack:
        context = torch.multiprocessing.get_context("spawn")
        roles = {}
        try:
            for role, solution in solutions.items():
                roles[role] = stack.enter_context(_isolate(context, definition, solution, role, role == "candidate"
                                                          and not preflight, benchmark, l2_bytes,
                                                          frozen["timeout_seconds"]))
                build_result = roles[role].receive()
                if role == "candidate":
                    compiler = build_result
                monitor.register()
        except _FailedCall as exc:
            status = "infrastructure_error" if preflight or exc.role == "baseline" else exc.reply["status"]
            return _response(status, "compile", detail=str(exc), compiler=exc.reply.get("compiler", {}),
                             environment=runtime)
        stack.enter_context(monitor.watch())
        for case, workload in zip(cases, workloads, strict=True):
            start = time.monotonic()
            try:
                case_traces, evidence = _paired_workload(
                    torch, definition, workload, case, roles, solutions, benchmark, resolved, reference,
                    request.get("confirmation", False), monitor.sample,
                    frozen.get("expected_input_hashes", {}).get(case["workload_id"]),
                )
            except _FailedCall as exc:
                status = "infrastructure_error" if preflight or exc.role == "baseline" else exc.reply["status"]
                return _response(status, "benchmark", [{**_case_fields(case), "status": status}],
                                 detail=str(exc), compiler=compiler, environment=runtime)
            traces.extend(case_traces)
            trials[case["workload_id"]] = evidence
            elapsed[case["case_id"]] = time.monotonic() - start

    result = _results(traces, cases, baseline.name, other.name, preflight)
    for row in result["cases"]:
        evidence = trials[row["workload_id"]]
        for role, field in (("baseline", "flashinfer_prepare_us"), ("candidate", "prepare_us")):
            if evidence["prepare_us"][role] is not None:
                row[field] = evidence["prepare_us"][role]
        if detail := evidence["errors"].get("candidate"):
            row["detail"] = detail
            if detail.startswith(("nonfinite_output:", "input_modified", "output_layout")):
                row["status"] = "wrong_answer"
    if result["status"] == "runtime_error" and all(row["status"] in ("passed", "wrong_answer") for row in result["cases"]):
        result["status"] = "wrong_answer"
    if preflight and result["status"] == "passed":
        result["aa_workload_noise_log"] = {row["workload_id"]: abs(math.log(row["flashinfer_speedup"]))
                                           for row in result["cases"]}
    if compiler:
        result["compiler"] = compiler
    result["environment"] = runtime
    result["fib_artifacts"] = {
        "timing_source": fib.BENCHMARK_V1,
        "resolved_config": resolved_json, "solutions": [solution.model_dump(mode="json") for solution in solutions.values()],
        "traces": [json.loads(trace.model_dump_json()) for trace in traces],
        "paired_trials": trials, "workload_seconds": elapsed,
    }
    return result


def probe(torch, request, environment):
    from flashinfer_bench.bench.utils import gen_inputs
    from flashinfer_bench.data import Definition, Solution, Trace

    frozen = request["fib"]
    definition = Definition.model_validate(frozen["definition"])
    trace, = frozen["workloads"]
    case, = request["cases"]
    fib.validate_workload(frozen["definition"], trace["workload"], case)
    workload = Trace.model_validate(trace).workload
    candidate = request.get("profile_target") != "flashinfer"
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="kernel-agent-paired-probe-") as directory:
        try:
            if candidate:
                task = definition.name
                module, compiler = _build_extension(request["source"], Path(directory),
                                                    binding_source(task, task == fib.INPLACE), audit_links=True)
                function, setup = module.run, getattr(module, "prepare", None)
            else:
                function, setup, compiler = _build(definition, Solution.model_validate(frozen["baseline"]), directory, False)
            assets = _load_inputs(definition, workload) if definition.name == fib.GQA else None
            prepared = _prepare(torch, setup, workload, assets) if assets else None
            torch.manual_seed(case["trial_seeds"][0])
            originals = gen_inputs(definition, workload, DEVICE, assets)
            call, restore, _, _ = _working_call(torch, definition, frozen["benchmark"], function, candidate, originals)
            if request.get("profile"):
                _profile_call(torch, call, restore)
            else:
                call()
                torch.cuda.synchronize()
            return _response("passed", "probe", compiler=compiler, environment=environment)
        except RejectedSymbols as exc:
            return _response("rejected", "compile", detail=str(exc), compiler=exc.compiler)
        except CompileError as exc:
            return _response("compile_error", "compile", detail=str(exc), compiler=exc.compiler)
        except Exception as exc:
            return _response("runtime_error" if candidate else "infrastructure_error", "probe", detail=str(exc)[:1500])
