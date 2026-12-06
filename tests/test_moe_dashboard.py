"""Exercise a dashboard selection through the Harness without starting a model."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from dashboard import data, launch
from harness.__main__ import _configure, _create
from harness.evaluator import Evaluator
from harness.results import RunStore
from tasks import flashinfer_bench as fib


class MoeDashboardTest(TestCase):
    def setUp(self):
        self.public, self.holdout = fib.moe_cases()
        self.device = {"uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "name": "RTX 5090", "memory_mib": 32000}
        self.settings = dict(task=fib.MOE, protocol="flashinfer-bench", baseline="pytorch_reference",
                             preset="variants", variant="B", model="test", budget=10, diagnostics=2,
                             agentTimeout=1800, workerTimeout=600, warmups=1, samples=3, topK=3, speedup=1.03,
                             device=self.device["uuid"], workloads=[self.public[1]["workload_id"]])

    def test_freezes_browser_selection_for_all_variants_and_private_acceptance(self):
        launch.validate(self.settings, [self.device])
        parser = argparse.ArgumentParser()
        _configure(parser)
        args = list(launch.commands(self.settings, parser))
        self.assertEqual([a.variant for a in args], ["B", "D", "F"])
        self.assertTrue(all(a.public_workloads == self.settings["workloads"] for a in args))
        # This test supplies a mock worker and runs without the host GPU environment.
        args[0].gpu_worker_python = sys.executable
        worker = Mock()
        worker.run.return_value = {"status":"passed", "environment":{}, "aa_noise_log":0,
                                   "fib_artifacts":{"resolved_config":{}}}
        with TemporaryDirectory() as tmp, patch("tasks.moe.prepare_assets"), patch("harness.__main__._gpu_worker", return_value=worker):
            store = RunStore(tmp)
            run_id, _, workspace = _create(store, args[0])
            config = store.config(run_id)
            self.assertTrue((workspace/"moe.cu").is_file())
            self.assertEqual(config["primary_baseline"], "pytorch_reference")
            raw = Evaluator._request(config, "void run() {}", "public")
            self.assertEqual(len(raw["fib"]["assets"]), 1)
            self.assertEqual([t["workload"]["uuid"] for t in raw["fib"]["workloads"]], self.settings["workloads"])
            self.assertEqual(Evaluator(store,worker).accept(run_id)["implementation"], "pytorch_reference")
            snap = data.snapshot(store.path(run_id))
            self.assertEqual(snap["run"]["public_cases"][0]["seq_len"], self.public[1]["seq_len"])
            for c in self.holdout:
                self.assertNotIn(c["workload_id"], json.dumps(snap))

    def test_rejects_wrong_baseline_and_nonpublic_inputs(self):
        for overrides in ({"baseline":"flashinfer"}, {"workloads":[self.holdout[0]["workload_id"]]},
                          {"workloads":[]}, {"workloads":self.settings["workloads"]*2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                launch.validate({**self.settings, **overrides}, [self.device])

    def test_asset_selection_only_uses_pinned_routing_files(self):
        self.assertEqual((len(self.public),len(self.holdout)),(10,9))
        frozen = fib.manifest(fib.MOE, self.public, self.holdout)
        self.assertEqual(len(frozen["assets"]),19)
        self.assertEqual(frozen["baseline"]["spec"]["target_hardware"], ["NVIDIA B200"])
        self.assertEqual(set(frozen["assets"].values()),set(fib.moe_assets().values()))
