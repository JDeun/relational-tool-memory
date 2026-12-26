import unittest

import rtm_repair_memodaydory_diopter as d
import torch


class DiopterTests(unittest.TestCase):
    def test_unused(self):
        ans = torch.zeros(1, 5, 5, dtype=torch.long)
        act = torch.zeros(1, 5, dtype=torch.long)
        ans[0, 3, 2] = 1
        self.assertFalse(d.changed((ans, act)).any())
        act[0, 3] = 1
        self.assertTrue(d.changed((ans, act))[0, :, 0].all())
        act[:] = 1
        self.assertTrue(d.changed((ans, act))[0, :, 0].all())
        act[:] = 2
        self.assertFalse(d.changed((ans, act)).any())

    def test_no_changes(self):
        x = d.n.tensor([[1], [2], [3]])
        w = d.n.tensor([[[0.1, 0.2], [0.3, 0.1], [0.2, 0.1]]])
        coef = d.heads(x, w, w < 0, w * 0)
        self.assertFalse(coef.any())

    def test_hurdle(self):
        x = d.n.tensor([[0], [0], [0]])
        w = d.n.tensor([[[0.2, 0.2], [0.1, 0.1], [0.2, 0.2]]])
        delta = d.n.tensor([[[1, 0], [-0.5, 0], [0, 0]]])
        coef = d.heads(x, w, delta != 0, delta)
        torch.testing.assert_close(coef[-1], d.n.tensor([0.3, 0.15, 2 / 3, 1 / 6]))
        z, j = d.gate(x, coef)
        torch.testing.assert_close(z, j)

    def test_cost(self):
        z = d.n.tensor([[0.2, d.COST, 0.001]])
        controls = d.decisions(z, z)
        self.assertEqual(controls["split"].tolist(), [[True, False, False]])
        self.assertEqual(controls["disagree"].tolist(), [[False, True, False]])
