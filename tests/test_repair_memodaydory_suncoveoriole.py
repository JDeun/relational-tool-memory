import math
import unittest

import rtm_repair_memodaydory_suncoveoriole as m
import torch


class Movement(unittest.TestCase):
    def test_support(self):
        p = torch.tensor([[0.0, 1.0, 0.25, 0.25]], dtype=torch.float64)
        a, b = m.scale479(p, torch.full_like(p, math.log(9 / 4)))
        torch.testing.assert_close((1 - p) * a + p * b, torch.ones_like(p))
        self.assertAlmostEqual((p * b)[0, 2].item(), 3 / 7)
        raw = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0], [0.75, 0.25], [0.75, 0.75]]], dtype=p.dtype
        )
        z, w, r = m.evidence479(raw, p, a, b)
        self.assertGreater(z.item(), 0.0)
        self.assertAlmostEqual(w.sum().item(), 1.0)
        self.assertEqual(r[0, :3].abs().sum().item(), 0.0)
        self.assertAlmostEqual((r[0, 3] / w[0, 3]).item(), 0.5)
        torch.testing.assert_close(m.evidence479(raw * 5, p, a, b)[2], r)

    def test_recurrence(self):
        data = m.study(range(454166001, 454166002))
        self.assertEqual(data["switch"]["method"], "motion")
        self.assertLess(max(data["errors"]), 1.0e-10)
        self.assertEqual(len(data["checks"]), 8)

        def probe(key):
            return torch.tensor(data["predictions"][key], dtype=torch.float64)

        v = probe("conditional473")
        p = probe("switch")
        j = probe("pastonly_" + "a479")
        h = probe("held_" + "a479")
        self.assertTrue(
            torch.allclose(v, probe("zero_" + "a479"), rtol=0, atol=1.0e-10)
        )
        self.assertTrue(torch.allclose(p, probe("switch_check"), rtol=0, atol=1.0e-10))
        for i, line in enumerate(data["checks"]):
            first = line[0] + 1
            self.assertTrue(
                torch.allclose(
                    v[i, : first + 1], j[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )
            self.assertTrue(
                torch.allclose(
                    p[i, : first + 1], h[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )
