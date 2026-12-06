"""Regression tests for the standalone v1 manifest and timing worker."""

import unittest
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from harness.paired_worker import _timed_samples, _trial_order
from tasks import catalog, flashinfer_bench as fib


class BenchmarkV1Test(unittest.TestCase):
    def test_inplace_manifest_matches_its_distinct_definition_and_frozen_trials(self):
        original, holdout = catalog.manifests(fib.INPLACE)
        public = fib.v1_cases(fib.INPLACE, original)
        frozen = fib.v1_manifest(fib.INPLACE, public, fib.v1_cases(fib.INPLACE, holdout))
        first = public[0]
        expected = uuid5(NAMESPACE_URL, f"kernel-agent:{fib.INPLACE}:v1:{original[0]['workload_id']}")
        self.assertEqual(first["workload_id"], str(expected))
        self.assertEqual(first["source_workload_id"], original[0]["workload_id"])
        self.assertEqual(frozen["benchmark"]["output_aliases"], {"output": "hidden_states", "residual_out": "residual"})
        self.assertEqual(frozen["benchmark"]["readonly_inputs"], ["weight"])
        self.assertIn("fused_add_rmsnorm(hidden_states, residual, weight", frozen["baseline"]["sources"][0]["content"])
        self.assertEqual(first["trial_order"], ["baseline", "candidate", "baseline"])
        self.assertEqual(public[1]["trial_order"], ["candidate", "baseline", "candidate"])
        self.assertEqual(frozen["policy"]["top_k"], 1)

    def test_restores_and_flushes_outside_each_timed_call(self):
        events = []

        class Event:
            def __init__(self, enable_timing):
                self.tag = "start" if not hasattr(Event, "created") else "stop"
                Event.created = True

            def record(self):
                events.append(self.tag)

            def synchronize(self):
                events.append("synchronize")

            def elapsed_time(self, stop):
                return .002

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event))
        samples = _timed_samples(fake_torch, lambda: events.append("call"), lambda: events.append("restore"),
                                 SimpleNamespace(add_=lambda _: events.append("flush")), 1, 2)
        self.assertEqual(samples, [2, 2])
        self.assertEqual(events, ["restore", "call"] + ["restore", "flush", "start", "call", "stop", "synchronize"] * 2)
        self.assertEqual(_trial_order("baseline", False), ("baseline", "candidate"))
        self.assertEqual(_trial_order("baseline", True), ("candidate", "baseline"))
