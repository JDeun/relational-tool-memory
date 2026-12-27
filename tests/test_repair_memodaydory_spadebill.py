import unittest

import rtm_repair_memodaydory_spadebill as b
import torch


class Plan(unittest.TestCase):
    def test_no_orientation(self):
        p = b.Params(0.5625, 0.5625, 1.0)
        w = b.initial(p)
        torch.testing.assert_close(w[:, 0].sum(1), torch.full((64,), 0.5, dtype=b.D))
        policy = b.tree(p, 1.0)
        self.assertTrue((policy.first == -1).all())

    def test_index(self):
        def pair(x):
            return torch.stack((x, torch.ones_like(x)), 2)

        data = b.Observed(pair(b.SIGNS[:, :3]), pair(b.SIGNS[:, 3:]))
        self.assertTrue(torch.equal(b.index(data), torch.arange(64)))

    def test_independent(self):
        law = b.Law(1 / 3, 0.23, 0.18)
        p = b.parameters(law)
        data, ask, _ = b.world(22101098, 4, law)
        log = b.collect(data, ask, b.tree(p))
        torch.testing.assert_close(b.posterior(log, p), b.direct(log, p))
        self.assertTrue(torch.equal(log.responses, b.damage(b.damage(log)).responses))
        self.assertTrue(torch.equal(log.responses.prod(2) == 0, log.actions < 0))

    def test_no_signal(self):
        p = b.Params(0.0, 0.0, 0.5)
        self.assertTrue((b.tree(p, 0.0).first == -1).all())
