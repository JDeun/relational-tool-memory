import unittest

import numpy as np
import rtm_repair_memobranch_run as r
import torch
from test_repair_memobind_run import FakeTail


class ResponseTest(unittest.TestCase):
    def test_repair(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        h = torch.randn(9, 8)
        rec = {"h": h, "skip": h, "aux": h, "replayed": 2 * h}
        models = [r.layer.Write(8, 16, 10) for _ in r.layer.MODES]
        a, b, u, v = torch.randn(4, 9, 16) * 0.12
        q = torch.randn(9, 2, 16) * 0.12
        q[0, 1] = q[0, 0]
        y, z = r.answers(FakeTail(), rec, models, (a, b, q, u), v)
        self.assertEqual(y.shape, (13, 9, 2))
        self.assertEqual(z.shape, (9, 4))
        self.assertTrue(torch.equal(y[1], y[7]))
        self.assertFalse(torch.equal(y[1], y[5]))
        for k in range(13):
            torch.testing.assert_close(y[k, 0], torch.zeros(2) if k == 4 else y[0, 0])
        y2, _ = r.answers(FakeTail(), rec, models, (u, v, q, a), b)
        for i, j in [(5, 8), (1, 9), (8, 5)]:
            torch.testing.assert_close(y[i], y2[j])

    def test_training(self):
        torch.set_num_threads(1)
        h = torch.randn(768, 6)
        rec = {"h": h, "skip": h, "aux": h, "replayed": 2 * h}
        x = torch.randn(768, 2, 10) * 0.01
        y = torch.arange(768) % 2
        sizes = []
        with torch.no_grad():
            for mode in r.layer.MODES:
                model, loss = r.layer.fit(FakeTail(), rec, x, y, mode, 6)
                sizes.append(sum(t.numel() for t in model.parameters()))
                self.assertEqual(loss.shape, (80,))
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertTrue(np.isfinite(loss.numpy()).all())
        self.assertEqual(len(set(sizes)), 1)
