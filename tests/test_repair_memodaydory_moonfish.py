import unittest

import rtm_repair_memodaydory_moonfish as m
import torch


class Separate(unittest.TestCase):
    def test_seed(self):
        with self.assertRaises(ValueError):
            m.audit([2307801, 2307801])
        self.assertEqual(len(m.audit([2307802])[0]["environments"]), 10)

    def test_features(self):
        u = torch.tensor([[0.5, -0.125, 0.25], [-0.1, 0.23, 0.73]], dtype=m.DT)
        q = torch.tensor([[0.5, 0.4, -0.4], [0.76, 0.1, 0.2]], dtype=m.DT)
        explicit = (m.g.distribution(u) * m.g.signed(q @ m.g.CUBE.T)).sum(1)
        self.assertTrue(torch.allclose(explicit, (m.odd(u) * m.query(q)).sum(1)))
        with self.assertRaises(ValueError):
            m.query(torch.zeros_like(q))

    def test_basis(self):
        u = torch.tensor([[1.0, 0.125, -0.25]], dtype=m.DT)
        self.assertTrue(
            torch.equal(
                m.column(torch.eye(4, dtype=m.DT).flatten(), "full", u), m.odd(u)
            )
        )
        self.assertTrue(
            torch.equal(m.column(torch.ones(2, dtype=m.DT), "two", u), m.odd(u))
        )

    def test_reads(self):
        m.o.t.setup()
        s = m.o.t.make(4003011)
        d = m.examples({"wire": 4003012, "past": 4003013, "test": 4003014}, 8)
        prep = m.prep(s, d)
        w = torch.linspace(-0.11, 0.21, 11, dtype=m.DT, requires_grad=True)
        score, states = m.sequence(s, w, "two", d)
        self.assertEqual(m.check(s, d, states), [8, 8])
        direct = m.scores(s, w, "two", d.mu, prep)
        self.assertTrue(torch.allclose(score, direct, atol=1e-8))
        self.assertGreater(
            float(torch.autograd.grad(direct.square().sum(), w)[0][:2].norm()), 0.0
        )
        x = d.questions.clone()
        x[:, 1] *= -1
        alt, _ = m.sequence(s, w, "two", d._replace(questions=x))
        self.assertTrue(torch.equal(alt[:, 0], score[:, 0]))
