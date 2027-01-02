import unittest

import rtm_repair_memodaydory_ribbonfish as r
import torch


class Test(unittest.TestCase):
    def test_classes(self):
        self.assertEqual([int(mask.sum()) for mask in r.masks()], [8, 8, 64, 176])
        self.assertTrue(
            torch.equal(
                sum(mask.long() for mask in r.masks()),
                torch.ones(256, dtype=torch.long),
            )
        )

    def test_free(self):
        y = torch.tensor([1.0, -1.0], dtype=r.D)
        w = 4 + 3 * y[:, None] * r.TABLE.T[0]
        z = r.beliefs(
            torch.ones(8, dtype=r.D) / 8, "free", w, torch.zeros(2, dtype=torch.long), 1
        )
        self.assertTrue(torch.equal(z.mean[:, 0], y * 0.75))
        self.assertFalse(z.mean[:, 1:].any())

    def test_mixture(self):
        p = torch.arange(1, 9, dtype=r.D) / 36
        w = 4 + 3 * r.TABLE.T[[4, 6]]
        z = r.beliefs(p, "mix", w, torch.zeros(2, dtype=torch.long), 1)
        prior = torch.ones(256, dtype=r.D) / (256 * 8)
        prior[r.OLD] += 7 * p / 8
        direct = prior * w
        self.assertTrue(
            torch.allclose(z.mean, (direct @ r.TABLE) / direct.sum(1, keepdim=True))
        )

    def test_gate(self):
        p = torch.ones(8, dtype=r.D) / 8
        w = torch.full((2, 256), 1.0, dtype=r.D)
        w[0, ~r.OLD] = 25
        g = r.beliefs(p, "gate", w, torch.tensor([0, 1]), 4)
        self.assertEqual(g.opened.tolist(), [4, 1])

    def test_query_and_score_separation(self):
        data = r.make(r.schedule(9308701, 1)[0], 3, 10, 16)
        first = r.run(data, "mix", True)
        second = r.run(data._replace(questions=(data.questions + 1) % 8), "mix", True)
        self.assertTrue(torch.equal(first.actions, second.actions))
        self.assertTrue(torch.equal(first.obs, second.obs))
        self.assertTrue(torch.equal(first.final, second.final))
