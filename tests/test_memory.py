import unittest
import numpy as np
from memory import measure
from memory_report import summarize


class TestMemory(unittest.TestCase):
    def test_cpu_allocation(self):
        a, data = measure(np, lambda: np.ones(100000, dtype=np.float64))
        self.assertGreaterEqual(data["traced_peak_bytes"], a.nbytes)
        self.assertGreaterEqual(data["rss_delta_bytes"], 0)
        self.assertEqual(data["gpu_pool_reserved_bytes"], "")
        self.assertGreaterEqual(data["samples"], 2)

    def test_summary(self):
        rows = [dict(method="DP", budget=0, device="cpu", ms=1, flops=50, gap_pct=0,
                     traced_peak_bytes=i*1048576, rss_start_bytes=0,
                     rss_sample_peak_bytes=0, rss_delta_bytes=0) for i in (2,4)]
        s = summarize(rows,"All")
        self.assertEqual(s["traced_median_mib"],3)
        self.assertEqual(s["traced_max_mib"],4)
        self.assertEqual(s["gpu_reserved_mib"],"")
