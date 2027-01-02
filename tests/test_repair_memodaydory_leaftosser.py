import unittest

import rtm_repair_memodaydory_leaftosser as t
import torch


class Calibration(unittest.TestCase):
    def test_identity(self):
        a = torch.tensor([[1, 1], [1, -1], [-1, -1]], dtype=t.D)
        ctl = [row[None] for row in a]
        v, b = t.estimate(ctl, [a[:2], a[2:]], 1, [0.5, 0.5])
        self.assertFalse(b)
        self.assertEqual(v.tolist(), [0.25, 0.25, 0.5])
        self.assertTrue(t.estimate(ctl[:1] * 3, [a], 1, [1])[1])

    def test_sign(self):
        obs = torch.tensor([1.0], dtype=t.D)
        x = torch.tensor([[[1.0, -1.0, -1.0], [1.0, 1.0, -1.0]]], dtype=t.D)
        w, s, p = t.predict(t.UNIFORM, obs, x)
        self.assertTrue(torch.allclose(s, t.expanded(t.UNIFORM, obs, x)))
        self.assertEqual(p.tolist(), [[False, True]])
        self.assertAlmostEqual(float(w[0, 0]), 0.5)

    def test_leave(self):
        y = torch.tensor([[True, True], [True, False]])
        row = t.counts(y, ~y, y)
        self.assertEqual(t.reduce([{"a": row}] * 3)["a"]["single"]["except_tool"], 8)
