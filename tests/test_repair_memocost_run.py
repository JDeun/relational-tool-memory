import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memocost_run as m
import torch
from rtm_repair_memolearn_layer import Adapter


class Tail:
    def project(self, x):
        return x[:, :2]

    def replay(self, h, skip, aux):
        return h + skip


class TimingTest(unittest.TestCase):
    def test_skips(self):
        s = m.Access(None)
        r = {"logits": torch.tensor([[2.0, 0.0], [1.0, 2.0]])}
        for j in (0, 1, 3, 4, 5, 6):
            self.assertEqual(m.read(j, False, None, r, None, s), 3)
        self.assertEqual(s.count, 0)

    def test_coverage(self):
        torch.set_num_threads(1)
        raw = ("(3,)", "1", "(4,)", "2", "(1,)", "2", "0")
        width = len(m.Access(raw).fetch().encode()[0])
        old = SimpleNamespace(adapter=Adapter(2 * width, 6))
        models = (old, m.layer.Bounded(6, width), m.layer.Bounded(6, width))
        h = torch.randn(2, 6)
        rec = {"logits": h[:, :2], "h": h, "final": h, "skip": h, "aux": h}
        for active in (False, True):
            elapsed, scores, reads, votes = m.audit(
                Tail(), rec, models, active, raw, 6, "cpu"
            )
            self.assertEqual(elapsed.shape, (5, 7))
            self.assertTrue((elapsed > 0).all())
            self.assertTrue(
                (reads == [active, 0, 1, active, active, active, active]).all()
            )
            self.assertTrue((votes[1:] == votes[:1]).all())
            self.assertTrue(np.isfinite(scores).all())
