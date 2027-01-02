import unittest

import numpy as np
import rtm_repair_memopick_run as r
import torch
from test_repair_memocalc_run import Toy


class TestBound(unittest.TestCase):
    def test_paths(self):
        torch.manual_seed(47)
        torch.set_num_threads(1)
        x = r.to_key(np.ones((64, 2, 2, 2, 2, 3, 19)), "cpu")
        self.assertEqual(x.shape, (1024, 3, 19))
        rec = {k: torch.randn(1024, 12) for k in ["h", "skip", "aux"]}
        t = Toy()
        rec["final"] = t.replay(**rec)
        rec["logits"] = t.project(rec["final"])
        models = {path: r.layer.Reader(12, path) for path in r.PATHS}
        with torch.no_grad():
            y, _step, _times, gates, bound = r.measure(t, rec, models, x, "cpu")
            self.assertEqual(y.shape, (1024, 8, 2))
            self.assertEqual(gates.shape, (1024, 4, 3))
            self.assertLess(float(bound.max()), 0.025001)
            torch.testing.assert_close(y[:, 3], rec["logits"])
            for i in (5, 6, 7):
                torch.testing.assert_close(y[:, 0], y[:, i])

    def test_repair_order(self):
        test = np.arange(1024).reshape(64, 2, 2, 2, 2)
        expected = np.stack((test[:, :, 0, 0], test[:, :, 1, 1]), -2)
        np.testing.assert_array_equal(expected, test.reshape(64, 2, 4, 2)[:, :, [0, 3]])
