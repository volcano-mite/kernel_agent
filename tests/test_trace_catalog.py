import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tasks import trace_catalog


class TraceCatalogTest(unittest.TestCase):
    def test_sync_keeps_definitions_without_inputs_and_does_not_download_assets(self):
        definition = "definitions/gemm/gemm_case.json"
        second = "definitions/rmsnorm/rmsnorm_case.json"
        workload = "workloads/gemm/gemm_case.jsonl"
        baseline = "solutions/baseline/gemm/gemm_case/torch_baseline.json"
        asset = "blob/workloads/gemm/gemm_case/input.safetensors"
        files = {definition: dict(name="gemm_case", op_type="gemm", axes={}, inputs={}, outputs={}, reference="def run(): pass"),
                 second: dict(name="rmsnorm_case", op_type="rmsnorm", axes={}, inputs={}, outputs={}),
                 workload: {"definition": "gemm_case", "workload": {"uuid": "597baed3-7857-4d81-be85-4c8fc8936606"}}}
        calls = set()

        def get(url):
            if "/api/" in url:
                return json.dumps({"sha": trace_catalog.TRACE_REVISION,
                                   "siblings": [{"rfilename": name} for name in [*files, baseline, asset]]}).encode()
            name = url.split(trace_catalog.TRACE_REVISION + "/", 1)[1]
            calls.add(name)
            return json.dumps(files[name]).encode()

        with TemporaryDirectory() as directory, patch.object(trace_catalog, "_get", get):
            root = Path(directory)
            index = trace_catalog.sync(root)
            self.assertEqual(trace_catalog.load(root), index)
            self.assertEqual(calls, files.keys())
        first, second = index["tasks"]
        self.assertEqual((first["workload_count"], first["baselines"]), (1, [baseline]))
        self.assertTrue(first["has_reference"])
        self.assertEqual((second["workload_count"], second["workloads"], second["baselines"]), (0, None, []))
        self.assertFalse(second["has_reference"])
