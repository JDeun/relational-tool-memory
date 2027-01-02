import math
import unittest

import rtm_repair_memodaydory_skua as s
import torch


class Boundaries(unittest.TestCase):
    def test_uniform_tie(self):
        z = torch.zeros(2, 2, dtype=torch.double)
        noise = z.new_tensor([[0.5], [0.4]])
        self.assertEqual(s.sample(z, noise).tolist(), [1, 0])

    def test_cdf(self):
        z = torch.tensor([[math.log(3), 0], [0, math.log(3)]], dtype=torch.double)
        u = z.new_tensor([[0.7], [0.3]])
        word = s.sample(z, u)
        fake = z.new_tensor([[[0, 1], [1, 0]]]).repeat(2, 1, 1)
        safe, worst = s.quantile(z, u, word, fake)
        self.assertEqual(word.tolist(), [0, 1])
        self.assertTrue(torch.equal(safe, worst))
        for k in safe:
            self.assertAlmostEqual(float(k), math.log(9 / 7) - s.EPS, places=12)
        self.assertEqual(s.sample(z.new_tensor([[math.log(2), 0]]), u[:1]).item(), 1)

    def test_noise_changes_winner(self):
        z = torch.tensor([[1.0, 0.0, -2.0]], dtype=torch.double)
        noise = z.new_tensor([[0, 1.1, 0]])
        self.assertEqual(s.sample(z, noise).item(), 1)
        slopes = z.new_tensor([[[0, 1, 2], [1, 0, 2], [2, 2, 0]]])
        cert, common = s.maximum(z + noise, slopes)
        self.assertAlmostEqual(float(cert), 0.1 - s.EPS)
        self.assertAlmostEqual(float(common), (0.1 - s.EPS) / 2)

    def test_zero_slope(self):
        z = torch.tensor([[0.0, 2.0], [2.0, 2.0]])
        self.assertEqual(s.maximum(z, torch.zeros(2, 2, 2))[0].tolist(), [16.0, 0.0])

    def test_middle_boundaries(self):
        z = torch.zeros(1, 3, dtype=torch.double)
        bound = z.new_tensor([[[0, 2, 1], [2, 0, 4], [1, 4, 0]]])
        safe, _ = s.quantile(z, z.new_tensor([[0.5]]), torch.tensor([1]), bound)
        self.assertAlmostEqual(float(safe), (math.log(2) - s.EPS) / 4)
