import unittest

import rtm_repair_memodaydory_windrose as w
import torch


class WindroseTest(unittest.TestCase):
    def test_inputs(self):
        e = w.fit.source(544735, 0)
        with self.assertRaises(ValueError):
            w.first_three(e.measured)
        h = w.hypotheses(w.first_three(e.original))
        self.assertEqual(w.code(h)[0, :, 3].tolist(), list(range(4)))
        self.assertTrue((h[:, :, :, :3] == e.truth[:, None, :, :3]).all())

    def test_aggregate(self):
        p = torch.tensor([[0.125, 0.25, 0.125, 0.5]], dtype=torch.double)
        index = torch.tensor([[0, 1, 1, 3]])
        self.assertEqual(w.push(p, index).tolist(), [[0.125, 0.375, 0, 0.5]])
        v = w.loss(p, index, torch.tensor([1]))
        self.assertAlmostEqual(float(torch.exp(-2 * v)), 0.25 * 0.375)

    def test_prior(self):
        p = torch.full((4, 4), 0.25, dtype=torch.double)
        z = w.raw(p, p)
        q = w.latent(p, z, z, w.prior())
        self.assertTrue(torch.equal(p, q))
        self.assertEqual(
            float(w.calibrate(p, q, torch.arange(4).expand(4, -1), torch.arange(4))[0]),
            0,
        )
        self.assertEqual(len(w.prior()), 100)

    def test_error_model(self):
        a = w.channel(
            torch.tensor([[1.0, -1.0], [-1.0, -1.0]]),
            torch.tensor([1.0, 0.0], dtype=torch.double),
        )
        self.assertEqual(
            a.tolist(), [[0, 0.25, 0.75, 0], [9 / 16, 3 / 16, 3 / 16, 1 / 16]]
        )
