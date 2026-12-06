import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dashboard import data
from dashboard.server import export, make_handler
from harness.results import RunStore, write_json
from tasks import trace_catalog

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GPU_RUN = "e8c125d47fb84e75b7b61d602d0d79c3"


class LiveDashboardTest(unittest.TestCase):
    def test_catalog_and_export_show_shapes_and_scalars(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            definition = "definitions/test/op.json"
            workloads = "workloads/test/op.jsonl"
            for path in (definition, workloads):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
            write_json(root / "index.json", {"revision": trace_catalog.TRACE_REVISION, "tasks": [
                {"task": "op", "family": "test", "definition": definition, "workloads": workloads,
                 "baselines": ["baseline.json"], "has_reference": True},
            ]})
            write_json(root / definition, {"axes": {"batch": {"type": "var"}},
                       "inputs": {"x": {"shape": ["batch"], "dtype": "float32"}},
                       "outputs": {}, "reference": "fixture-reference-source"})
            (root / workloads).write_text(json.dumps({"workload": {"uuid": "fixture-id", "axes": {"batch": 4},
                "inputs": {"scalar": {"type": "scalar", "value": 0.125},
                           "x": {"type": "safetensors", "path": "fixture-asset"}}}}) + "\n")
            with patch.object(trace_catalog, "CACHE", root):
                catalog = data.operator_catalog()
                export(root / "results", root / "site", None)
            exported = json.loads((root / "site/api/operator-catalog.json").read_text())
            self.assertEqual(exported, catalog)
            entry = catalog["tasks"][0]
            self.assertEqual(entry["inputs"], [{"name": "x", "dtype": "float32", "shape": ["batch"]}])
            self.assertEqual(entry["workloads"], [{"axes": {"batch": 4}, "scalars": {"scalar": 0.125}}])
            self.assertNotIn("fixture-", json.dumps(catalog))

    def test_empty_acceptance_directory_does_not_mark_run_accepting(self):
        with TemporaryDirectory() as directory:
            store = RunStore(directory)
            run_id, _ = store.create({"backend": "gpu"})
            run = store.path(run_id)
            self.assertEqual(data.snapshot(run)["run"]["status"], "created")
            (run / "agent").mkdir()
            (run / "agent" / "agent.stdout.jsonl").touch()
            self.assertEqual(data.snapshot(run)["run"]["status"], "running")
            self.assertEqual(data.summary(run)["status"], "running")
            write_json(run / "agent" / "result.json", {"status": "failed"})
            self.assertEqual(data.snapshot(run)["run"]["status"], "failed")
            write_json(run / "acceptance" / "shortlist.json", {"candidates": []})
            self.assertEqual(data.snapshot(run)["run"]["status"], "accepting")


@unittest.skipUnless((RESULTS / GPU_RUN).is_dir(), "recorded GPU run not present")
class DashboardDataTest(unittest.TestCase):
    def test_gpu_run_projection(self):
        snap = data.snapshot(RESULTS / GPU_RUN)
        self.assertEqual(snap["run"]["status"], "finished")
        self.assertEqual([e["status"] for e in snap["evaluations"]],
                         ["wrong_answer", "passed", "passed", "passed"])
        # Computed public score matches what the harness returned to the agent.
        self.assertAlmostEqual(snap["evaluations"][-1]["score"], 7.030520917647022, places=6)
        self.assertEqual(snap["acceptance"]["decision"]["status"], "accepted")
        # Every evaluate_kernel tool call is linked to an evaluation record.
        linked = [a for a in snap["agent"]["activities"] if a.get("evaluation_id")]
        self.assertEqual(len(linked), 4)

    def test_no_secrets_or_private_fields(self):
        for run_dir in data.list_run_dirs(RESULTS):
            text = json.dumps(data.snapshot(run_dir))
            for needle in ("token_sha256", "seed", "/home/", "holdout_cases", '"source"', "worker_log", "environment"):
                self.assertNotIn(needle, text, f"{needle} leaked from {run_dir.name}")

    def test_http_routes(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(RESULTS, ROOT / "tasks" / "rmsnorm_starter.cu"))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/api/runs.json") as response:
                self.assertEqual(response.headers["X-Dashboard-Live"], "1")
                runs = json.load(response)
            self.assertIn(GPU_RUN, [r["run_id"] for r in runs])
            url = f"{base}/api/runs/{GPU_RUN}.json"
            with urllib.request.urlopen(url) as response:
                etag = response.headers["ETag"]
                response.read()
            request = urllib.request.Request(url, headers={"If-None-Match": etag})
            with patch("dashboard.data.time.strftime", return_value="2099-01-01T00:00:00Z"):
                with self.assertRaises(urllib.error.HTTPError) as unchanged:
                    urllib.request.urlopen(request)
                self.assertEqual(unchanged.exception.code, 304)
            src = urllib.request.urlopen(f"{base}/api/runs/{GPU_RUN}/source/starter.cu").read()
            self.assertIn(b"rmsnorm", src)
            for bad in ("/api/runs/../run.json", f"/api/runs/{GPU_RUN}/source/..%2Frun.json.cu"):
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(base + bad)
                self.assertEqual(err.exception.code, 404)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
