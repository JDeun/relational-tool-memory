import unittest

import rtm_repair_memodaydory_graniteoakjay as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(398566001, 398566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_revise(self):
        p = own.Revision()
        p.weights = [torch.zeros((2, d, 5), dtype=torch.double) for d in (10, 5)]
        b = torch.arange(1, 7, dtype=torch.double).repeat(3, 1) / 21
        a = b.flip(1)
        choices = p.writes(b, a)
        torch.testing.assert_close(choices.sum(-1), torch.ones_like(choices[..., 0]))
        self.assertTrue(torch.equal(choices[:, 0], a))
        self.assertEqual(
            own.arena.base.GROUP.tolist(),
            [
                list(range(10)),
                [1, 0, 2, 3, 4, 7, 8, 5, 6, 9],
                [2, 1, 0, 3, 7, 5, 9, 4, 8, 6],
            ],
        )
        r = torch.full((2, 2, 10, 2), 0.1, dtype=torch.double)
        r[0] = 0.0
        r[0, :, 0, :] = 1.0

        def step(q):
            m = p.local(q, q, torch.full((len(q),), 3))
            return q - m * q + own.arena.state.neighbor(m * q)

        def combine(pair):
            return (0.6 * pair[0] + 0.4 * pair[1])[None]

        first = step(r)
        self.assertAlmostEqual(float(combine(first)[0, 0, 0, 0]), 0.58)
        self.assertAlmostEqual(float(step(combine(first))[0, 0, 0, 0]), 0.48)
        self.assertAlmostEqual(float(combine(step(first))[0, 0, 0, 0]), 0.52)
        z = own.features([[3, 0, 1, 0.3]] * 3, b, a)
        self.assertTrue((p.choose(z) == 0).all())
        p.weights[0][0, 5, 1] = 1.0
        self.assertEqual(p.choose(z).tolist(), [[1, 0, 0, 0]] * 3)
