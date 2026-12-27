import unittest

import rtm_repair_memodaydory_woodswallow as s
import torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.axes = s.t.geometry(5102599, 30)
        self.frame = s.t.Basis(self.axes, s.t.normalize(self.axes.sum(0)))
        self.data, self.ask, _ = s.t.world(5102598, 6, self.axes)
        p = torch.ones(32, 4, 2, dtype=s.g.D) / 2
        p[:, 0, 0] = 1
        p[:, 0, 1] = 0
        self.table = p, torch.zeros_like(p) + 0.25

    def test_forced(self):
        force = s.forced(self.axes, -1, 5102597, 6)
        passive, active = s.evidence(self.data, force, self.frame, self.table)
        self.assertTrue(torch.equal(passive[:, 0], passive[:, 3]))
        self.assertTrue(torch.equal(active[:, 0], active[:, 2]))
        self.assertTrue(torch.equal(active[:, 1], active[:, 3]))

    def test_no_update(self):
        torch.testing.assert_close(s.posterior(s.PRIOR.new_zeros(1, 4)), s.PRIOR)

    def test_reduction(self):
        for q in (0.0, 0.25, 0.75, 1.0):
            prior = s.PRIOR.new_tensor([q, 1 - q, 0.0, 0.0])
            ref = s.w.folded(self.data, self.frame, self.table, q)
            actual = s.possibilities(self.frame, self.table, self.data, prior)
            torch.testing.assert_close(actual, ref)

    def test_opposing(self):
        left = s.possibilities(
            self.frame, self.table, self.data, s.PRIOR.new_tensor([1.0, 0.0, 0.0, 0.0])
        )[0]
        right = s.possibilities(
            self.frame, self.table, self.data, s.PRIOR.new_tensor([0.0, 0.0, 0.0, 1.0])
        )[0]
        torch.testing.assert_close(left, right.flip(-1))
