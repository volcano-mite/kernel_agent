import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from dashboard import data
from dashboard.server import make_handler

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GPU_RUN = "e8c125d47fb84e75b7b61d602d0d79c3"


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
            runs = json.load(urllib.request.urlopen(base + "/api/runs.json"))
            self.assertIn(GPU_RUN, [r["run_id"] for r in runs])
            src = urllib.request.urlopen(f"{base}/api/runs/{GPU_RUN}/source/starter.cu").read()
            self.assertIn(b"rmsnorm", src)
            for bad in ("/api/runs/../run.json", f"/api/runs/{GPU_RUN}/source/..%2Frun.json.cu"):
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(base + bad)
                self.assertEqual(err.exception.code, 404)
        finally:
            httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
