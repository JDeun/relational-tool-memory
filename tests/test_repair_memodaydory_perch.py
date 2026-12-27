import unittest

import rtm_repair_memodaydory_perch as p
import torch


def tensor(x):
    return torch.tensor(x, dtype=p.DT)


class Test(unittest.TestCase):
    def test_no_evidence(self):
        z = tensor([[0, 0], [1, 0]])
        self.assertEqual(p.likelihood(z, tensor([0.2, 0.3]), 0.8), 0)

    def test_missing(self):
        z = tensor([[1, 0, -1]])
        ll = p.likelihood(z, tensor([0.25]), 0.5)
        self.assertAlmostEqual(float((-ll * 3).exp()), 1 - 1 / 16)

    def test_threshold(self):
        self.assertFalse(p.gate(tensor([0.625 - 2 * p.COST]), 0.625).item())
        self.assertTrue(p.gate(tensor([0]), 0.625).item())

    def test_skip(self):
        env = p.World(915151, 3, 4, (0.2,))
        r = p.simulate(
            env, tensor([0.04, 0.3]), 0.7, forced=torch.zeros((3, 4), dtype=torch.bool)
        )
        self.assertEqual(int(r.scores.count_nonzero()), 0)
        self.assertTrue((r.mass == 0.5).all())

    def test_time(self):
        env = p.World(915152, 1, 3, (0.2,))
        mask = torch.tensor([[True, False, False]])
        rates = tensor([0.125, 0.25])
        a = p.simulate(env, rates, 0.8, forced=mask)
        b = p.simulate(env, rates, 0.8, "pair", forced=mask)
        self.assertAlmostEqual(float(a.scores[0, -1].abs()), 0.4 * (0.75**2 + 0.5**2))
        torch.testing.assert_close(a.prior, b.prior)
        self.assertTrue((a.trace[:, 1:] == 0).all())

    def test_no_future(self):
        e = p.World(915153, 5, 4, (0.4,))
        h = tensor([0.2])
        a = p.simulate(e, h, 0.7)
        e._report[:, -1] *= -1
        b = p.simulate(e, h, 0.7)
        self.assertTrue(torch.equal(a.paid, b.paid))
        torch.testing.assert_close(a.scores[:, :-1], b.scores[:, :-1])
