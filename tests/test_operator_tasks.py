"""Check published workload selections against the source manifests."""

import unittest

from tasks import catalog, flashinfer_bench as fib
from tasks.normalization import NATIVE_FUSED, NORMALIZATION


class OperatorTasksTest(unittest.TestCase):
    def test_catalog_entries_match_official_workloads(self):
        options = catalog.experiment_catalog()["tasks"]
        self.assertEqual([entry["task"] for entry in options if entry.get("official_only")], [fib.GQA])
        options = [entry for entry in options if not entry.get("official_only")]
        tasks = [entry["task"] for entry in options]
        self.assertCountEqual(tasks, NORMALIZATION)
        self.assertNotIn("residual_add_h4096", tasks)
        self.assertEqual(set(catalog.TRACE["workloads"]), set(tasks) - {NATIVE_FUSED})
        for entry in options:
            task = entry["task"]
            public, holdout = catalog.manifests(task)
            self.assertEqual(entry["public_batches"], [case["batch_size"] for case in public])
            self.assertEqual(entry["holdout_count"], len(holdout))
            self.assertTrue(entry["flashinfer"].startswith("flashinfer.norm."))
            self.assertEqual(len({case["workload_id"] for case in public + holdout}), len(public + holdout))
