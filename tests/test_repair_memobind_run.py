import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memobind_run as r
import torch
from rtm_repair_memolearn_layer import Adapter


class FakeTail:
    def project(self, t):
        return t[:, :2]

    def replay(self, h, skip, aux):
        return h + skip

    def collect(self, x):
        return {"logits": x[:, :2].float()}


class CaptureTest(unittest.TestCase):
    def test_cross(self):
        x = np.arange(32 * 3 * 2 * 6).reshape(32, 3, 2, 6)
        a, b, q, c = r.ordered(x, r.src.ROWS, 1)
        np.testing.assert_array_equal(a[0], x[0, 0, 1])
        np.testing.assert_array_equal(b[0], x[0, 1, 1])
        np.testing.assert_array_equal(c[0], x[0, 0, 0])
        np.testing.assert_array_equal(q[0], q[1, ::-1])
        np.testing.assert_array_equal(q[-1], x[-1, 2, ::-1])

    def test_readouts(self):
        h = torch.randn(8, 7)
        rec = {"logits": h[:, :2], "h": h, "skip": h, "aux": h, "final": 2 * h}
        models = [r.layer.Bounded(7, 10) for _ in (0, 1)]
        live = SimpleNamespace(adapter=Adapter(20, 7))
        a, b, c = torch.randn(3, 8, 10) * 0.05
        q = torch.randn(8, 2, 10) * 0.05
        y = r.answers(FakeTail(), rec, live, models, (a, b, q, c))
        self.assertEqual(y.shape, (10, 8, 2))
        torch.testing.assert_close(y[2], y[9])
        torch.testing.assert_close(y[0], rec["logits"])
        self.assertFalse(torch.equal(y[2], y[7]))

    def test_probe(self):
        np.testing.assert_array_equal(
            r.probe(FakeTail(), [[1, 2, 4], [3, 1], [8, 9, 2]], "cpu"),
            [[1, 2], [3, 1], [8, 9]],
        )
