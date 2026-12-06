"""Check parsing of counters emitted by Nsight Compute."""

import unittest

from harness.diagnostics import METRICS, summarize


class DiagnosticsTest(unittest.TestCase):
    def test_summarize_ncu_raw_csv(self):
        time, sm, dram, occupancy = METRICS
        log = (
            '==PROF== Connected to process\n'
            f'"ID","Kernel Name","{time}","{sm}","{dram}","{occupancy}"\n'
            '"","","ns","%","%","%"\n'
            '"0","add","2336","0.36","0.47","15.15"\n'
        )

        result = summarize("ncu", log, 0)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["counters"], [
            {"kernel": "add", "metric": time, "unit": "ns", "value": "2336"},
            {"kernel": "add", "metric": sm, "unit": "%", "value": "0.36"},
            {"kernel": "add", "metric": dram, "unit": "%", "value": "0.47"},
            {"kernel": "add", "metric": occupancy, "unit": "%", "value": "15.15"},
        ])

    def test_summarize_ncu_metric_rows(self):
        time = METRICS[0]
        log = ('"Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
               f'"add","{time}","ns","2336"\n')

        result = summarize("ncu", log, 0)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["counters"], [
            {"kernel": "add", "metric": time, "unit": "ns", "value": "2336"},
        ])
