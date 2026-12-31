import unittest

import rtm_repair_memodaydory_ferncreekprinia as own
import torch
from rtm_repair_memodaydory_mosswillowauk import blocks, permutation_check


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(372366001, 372366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        m = own.Directed()
        m.w = blocks.init(60) * 3
        x = (
            torch.arange(3 * 7 * 14, dtype=torch.float64).reshape(3, 7, 14).sin() * 0.47
            + 0.5
        )
        x[..., :8] = torch.cat(
            [p / p.sum(-1, keepdim=True) for p in x[..., :8].chunk(2, -1)], -1
        )
        ref = m.run(x, m.w)
        self.assertGreater((ref[0] - m.run(x, m.w, "disabled")[0]).abs().max(), 1.0e-9)
        err = []
        permutation_check(x, lambda x: m.run(x, m.w), ref, err)
        self.assertLess(max(err), 1.0e-12)
        u, p, e, _rate, _b, _c, d, w = m.encode(x, m.w, "memory")
        radius = own.caps(e, m.w)
        best = own.rank(ref[0])
        orient = own.sign(x)
        gap = own.margins(p, u, m.w, best, radius, orient)
        for j in range(-10, 11):
            score = (
                p.log()
                + (
                    u + orient[..., None] * (1 + d) * radius[..., None, :] * (j / 10)
                ).tanh()
                @ w
            )
            current = score.gather(-1, best[..., None]) - score
            self.assertTrue(
                (
                    current.scatter(-1, best[..., None], torch.inf).amin(-1)
                    >= gap - 1.0e-12
                ).all()
            )
