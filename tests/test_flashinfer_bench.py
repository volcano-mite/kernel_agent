"""Check the official protocol at the run, scoring, and publication boundaries."""

import argparse
from copy import deepcopy
import json
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from dashboard.data import snapshot
from harness.__main__ import _configure, _create
from harness.evaluator import Evaluator, RunError
from harness.fib_worker import _results
from harness.results import RunStore, write_json
from harness.worker import GPUWorker
from tasks import catalog, flashinfer_bench as fib, normalization


class FlashInferBenchTest(unittest.TestCase):
    gpu_uuid = "GPU-00000000-0000-0000-0000-000000000000"

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = RunStore(directory.name)
        self.parser = argparse.ArgumentParser()
        _configure(self.parser)
        self.requests = []
        self.worker = SimpleNamespace(run=self._run)

    def _run(self, request, operation=None):
        self.requests.append(request)
        if request.get("operation") == "preflight":
            return {"status": "passed", "environment": {"flashinfer": "test"}, "aa_noise_log": 0.02,
                    "fib_artifacts": {"resolved_config": {"num_trials": 3}}}
        if request["phase"] == "holdout":
            ratio = 1.04 if sum(r.get("phase") == "holdout" for r in self.requests) == 1 else 1.02
            ratios = [ratio] * len(request["cases"])
        else:
            ratios = [1.1, 1.2, 1.3, 0.9, 0.9] if "broad" in request["source"] else [0.99] * 3 + [2, 2]
        return {
            "status": "passed",
            "cases": [{**case, "status": "passed", "flashinfer_latency_us": 10.0, "latency_us": 10 / ratio}
                      for case, ratio in zip(request["cases"], ratios, strict=True)],
            "fib_artifacts": {"solutions": [{"source": "private archive"}]},
        }

    def _initialize(self):
        args = self.parser.parse_args(["--protocol", fib.FLASHINFER_BENCH, "--backend", "gpu",
                                      "--gpu-image", "local:test", "--gpu-uuid", self.gpu_uuid,
                                      "--warmups", "10", "--samples", "50"])
        with patch("harness.__main__._gpu_worker", return_value=self.worker):
            run_id, _, workspace = _create(self.store, args)
        return run_id, workspace

    def test_freezes_official_input_and_ranks_by_geometric_mean(self):
        run_id, workspace = self._initialize()
        config = self.store.config(run_id)
        frozen = config["flashinfer_bench"]
        self.assertEqual((config["warmups"], config["samples"], config["trials"]), (10, 50, 3))
        self.assertEqual(frozen["trace_revision"], fib.TRACE_REVISION)
        self.assertEqual(frozen["comparison_lock"]["profile"], "standard")
        self.assertEqual(frozen["comparison_lock"], fib.comparison_lock(config))
        self.assertEqual(frozen["definition_hash"], fib.content_hash(frozen["definition"]))
        baseline = frozen["baseline"]
        self.assertEqual(frozen["baseline_hash"], fib.content_hash(baseline))
        self.assertIn("eps=1e-05, out=output", baseline["sources"][0]["content"])
        self.assertNotEqual(baseline["name"], frozen["source_baseline"])
        self.assertEqual(self.requests[0]["operation"], "preflight")
        self.assertEqual(len(self.requests[0]["fib"]["workloads"]), 14)
        self.assertNotIn("holdout", workspace.joinpath("TASK.md").read_text().lower())

        evaluator = Evaluator(self.store, self.worker)
        peaked = evaluator.evaluate(run_id, "void run() {} // peaked")
        broad = evaluator.evaluate(run_id, "void run() {} // broad")
        self.assertGreater(peaked["score"], broad["score"])
        self.assertEqual(broad["best_candidate_id"], peaked["candidate_id"])
        self.assertEqual(broad["primary_baseline"], "flashinfer")
        self.assertTrue(all("workload_id" in row and "seed" not in row for row in broad["cases"]))
        self.assertNotIn("fib_artifacts", broad)

        public_ids = {item["workload_id"] for item in config["public_cases"]}
        holdout_ids = {item["workload_id"] for item in config["holdout_cases"]}
        self.assertTrue(public_ids.isdisjoint(holdout_ids))
        for request in self.requests[1:]:
            self.assertEqual({row["workload"]["uuid"] for row in request["fib"]["workloads"]}, public_ids)

        decision = evaluator.accept(run_id)
        self.assertEqual(decision["implementation"], "flashinfer")
        self.assertEqual(len(self.requests[3:]), 2)
        for request in self.requests[3:]:
            self.assertEqual({row["workload"]["uuid"] for row in request["fib"]["workloads"]}, holdout_ids)
        snap = snapshot(self.store.path(run_id))
        self.assertEqual(snap["ranking"][0]["candidate_id"], peaked["candidate_id"])
        self.assertEqual(snap["run"]["comparison_id"], frozen["comparison_lock"]["comparison_id"])
        self.assertEqual(snap["acceptance"]["shortlist"][0]["candidate_id"], peaked["candidate_id"])
        record = next(item for item in snap["acceptance"]["records"] if item["candidate_id"] == broad["candidate_id"])
        self.assertTrue(all("workload_id" not in case for case in record["cases"]))
        self.assertNotIn("private archive", json.dumps(snap))

    def test_comparison_boundaries_and_reject_changed_inputs(self):
        run_id, _ = self._initialize()
        config = self.store.config(run_id)
        expected = config["flashinfer_bench"]["comparison_lock"]
        changed = deepcopy(config)
        changed.update(agent="codex", model="another-model", evaluation_budget=20)
        changed["flashinfer_bench"]["aa_noise_log"] = 0.03
        self.assertEqual(fib.comparison_lock(changed)["comparison_id"], expected["comparison_id"])

        changed = deepcopy(config)
        changed["warmups"] = 2
        custom = fib.comparison_lock(changed)
        self.assertEqual(custom["input_hash"], expected["input_hash"])
        self.assertNotEqual(custom["comparison_id"], expected["comparison_id"])
        self.assertEqual(custom["profile"], "custom")

        changed = deepcopy(config)
        changed["holdout_cases"][0]["seed"] += 1
        modified = fib.comparison_lock(changed)
        self.assertNotEqual(modified["input_hash"], expected["input_hash"])
        self.assertNotEqual(modified["comparison_id"], expected["comparison_id"])
        write_json(self.store.path(run_id) / "run.json", changed)
        with self.assertRaisesRegex(RunError, "Frozen benchmark inputs"):
            Evaluator(self.store, self.worker).evaluate(run_id, "void run() {}")

    def test_failed_preflight_cannot_publish_a_run(self):
        args = self.parser.parse_args(["--protocol", fib.FLASHINFER_BENCH, "--backend", "gpu",
                                      "--gpu-image", "local:test", "--gpu-uuid", self.gpu_uuid])
        with patch("harness.__main__._gpu_worker") as worker:
            worker.return_value.run.return_value = {"status": "infrastructure_error", "detail": "unavailable at /tmp/private"}
            with self.assertRaisesRegex(RunError, "Baseline preflight failed: unavailable"):
                _create(self.store, args)
        self.assertEqual(list(self.store.root.glob("*/run.json")), [])

    def test_rejects_passed_results_with_missing_official_latency(self):
        run_id, _ = self._initialize()
        config = self.store.config(run_id)
        request = Evaluator._request(config, "void run() {} // broad", "public")
        record = self._run(request)
        record["cases"][0]["latency_us"] = None
        self.assertIsNone(Evaluator._score(record, request))

    def test_trace_projection_requires_complete_pairs_and_converts_milliseconds(self):
        case = {"case_id": "public-1", "batch_size": 1, "workload_id": "workload"}

        def trace(name, milliseconds):
            performance = SimpleNamespace(latency_ms=milliseconds, reference_latency_ms=0.02)
            return SimpleNamespace(workload=SimpleNamespace(uuid="workload"), solution=name,
                                   evaluation=SimpleNamespace(status=SimpleNamespace(value="PASSED"),
                                                              performance=performance, correctness=None, log=""))

        traces = [trace("flashinfer", 0.004), trace("candidate", 0.002)]
        result = _results(traces, [case], "flashinfer", "candidate", False)
        row, = result["cases"]
        self.assertEqual(result["status"], "passed")
        self.assertEqual(row["flashinfer_latency_us"], 4)
        self.assertEqual(row["latency_us"], 2)
        self.assertEqual(row["eager_latency_us"], 20)
        self.assertEqual(row["flashinfer_speedup"], 2)
        incomplete = _results(traces[:1], [case], "flashinfer", "candidate", False)
        self.assertEqual(incomplete["status"], "infrastructure_error")

    def test_gqa_mounts_only_the_selected_phase(self):
        public, holdout = catalog.manifests(fib.GQA)
        frozen = fib.manifest(fib.GQA, public, holdout)
        self.assertEqual(list(frozen["definition"]["outputs"]), ["output", "lse"])
        self.assertEqual([case["batch_size"] for case in public], [1, 16, 64])
        config = {"flashinfer_bench": frozen, "trials": 3, "worker_timeout": 300}
        payloads = [fib.request(config, cases) for cases in (public, holdout)]
        phase_mounts = [{relative for _, relative in fib.asset_mounts(p)} for p in payloads]
        self.assertEqual([len(names) for names in phase_mounts], [3, 3])
        self.assertTrue(phase_mounts[0].isdisjoint(phase_mounts[1]))
        worker = GPUWorker("local:test", self.gpu_uuid, 300)
        worker.lock = self.store.root / "probe.lock"
        worker.unhealthy = self.store.root / "unhealthy"
        with patch.object(worker, "_launch", return_value={"status": "passed", "worker_exit_code": 0}) as launch:
            worker.run({"cases": public, "fib": payloads[0]}, "profile")
        probe = launch.call_args.args[0]
        self.assertEqual(probe["cases"], [public[1]])
        self.assertEqual(len(fib.asset_mounts(probe["fib"])), 1)
        with patch("tasks.flashinfer_bench.Path.is_file", return_value=False):
            with self.assertRaisesRegex(fib.AssetError, "Missing official workload asset"):
                fib.asset_mounts(payloads[0])
            entry = next(task for task in catalog.experiment_catalog()["tasks"] if task["task"] == fib.GQA)
            self.assertIn("Missing official workload asset", entry["asset_error"])

    def test_official_fusion_preserves_inputs_and_native_api_writes_both(self):
        class Tensor:
            def __init__(self, value):
                self.value = value

            def copy_(self, other):
                self.value = other.value

        def fused_add_rmsnorm(hidden, residual, weight, eps):
            self.assertEqual(eps, 1e-5)
            residual.value += hidden.value
            hidden.value = residual.value * weight.value

        stub_norm = SimpleNamespace(fused_add_rmsnorm=fused_add_rmsnorm)
        modules = {"torch": SimpleNamespace(empty_like=lambda _: Tensor(None)),
                   "flashinfer": SimpleNamespace(norm=stub_norm), "flashinfer.norm": stub_norm}
        public, holdout = catalog.manifests(fib.FUSED)
        baseline = fib.manifest(fib.FUSED, public, holdout)
        self.assertEqual(list(baseline["definition"]["outputs"]), ["output"])
        self.assertNotIn(normalization.NATIVE_FUSED, fib.UPSTREAM_BASELINES)
        with patch.dict(sys.modules, modules):
            adapter = {}
            exec(baseline["baseline"]["sources"][0]["content"], adapter)
            for first, second in ((3, 2), (8, 12)):
                x, residual, weight, output = [Tensor(value) for value in (first, second, 4, None)]
                adapter["run"](x, residual, weight, output)
                self.assertEqual((x.value, residual.value, output.value), (first, second, (first + second) * 4))
                native = normalization.flashinfer_call(normalization.NORMALIZATION[normalization.NATIVE_FUSED],
                                                       (x, residual, weight), x)
                native()
                self.assertEqual((x.value, residual.value), ((first + second) * 4, first + second))
