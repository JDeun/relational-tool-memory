import unittest

import rtm_repair_memodaydory_trunnion as t
import torch


class TrunnionTest(unittest.TestCase):
    def setUp(self):
        self.w = torch.tensor([[0.5, 0, 0, 0, 0.5, 0]], dtype=torch.double)

    def test_either(self):
        for channel in ("Z", "E", ""):
            plan = t.plan(self.w, "F", 0.5, channel)
            self.assertEqual(plan.actions[0, 0], 0)
            self.assertEqual(t.expect(plan, self.w, "F", 0.5)[0, 3], 0.5)

    def test_both(self):
        policy = t.plan(self.w, "F", 0.5)
        r = t.expect(policy, self.w, "F", 0.5)
        self.assertEqual(r.tolist(), [[337 / 512, 337 / 512, 2, 329 / 512]])
        signals = torch.tensor([[[0, 0], [0, 0]], [[1, 1], [0, 0]], [[1, 1], [1, 1]]])
        trace = t.f.apply(policy, torch.zeros(3, dtype=torch.long), signals)
        self.assertEqual(trace[:, 0].tolist(), [0, 1, 0])
        self.assertTrue((trace[:, 1:].sum(-1) == 3).all())

    def test_normal(self):
        w = torch.eye(6, dtype=torch.double)
        for kind in t.f.KINDS:
            a, b = t.plan(w, kind, 0), t.f.plan(w, kind)
            self.assertTrue(all(x.equal(y) for x, y in zip(a, b)))

    def test_anchor(self):
        p = t.plan(self.w, "joint", 0.5, "")
        r = t.expect(p, self.w, "joint", 0.5)
        self.assertEqual(r.tolist(), [[0.5, 0.25, 0, 0.375]])

    def test_validation(self):
        with self.assertRaises(ValueError):
            t.plan(self.w, "F", 1.5)
