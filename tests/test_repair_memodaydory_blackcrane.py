import unittest

import numpy as np
import rtm_repair_memodaydory_blackcrane as r


class Circuit(unittest.TestCase):
    def test_equal(self):
        rng = np.random.default_rng(107199001)
        args, _ = r.m.f.draw(107199002)
        net, rho = r.gen.train(rng)
        dev, obs = r.gen.draw(rng, 64, r.gen.links(rng), 26)
        event = r.gen.start(rng, dev)
        a = r.gen.signed(rng.dirichlet(np.ones(35), 64), rho, obs)
        general, j, ctx, _, _ = r.circuit(args, a, net, dev.task, event)
        clean, _, _, _, _ = r.circuit(args, a * 0, net, dev.task, event)
        np.testing.assert_allclose(general.numpy(), clean.numpy(), atol=1.0e-11)
        self.assertEqual(len(j), 64)
        np.testing.assert_array_equal(ctx[0], a)

    def test_ties(self):
        rng = np.random.default_rng(107199003)
        net, _ = r.gen.train(rng)
        dev, _ = r.gen.draw(rng, 16, r.gen.links(rng), 2)
        event = r.gen.start(rng, dev)._replace(due=np.zeros(16))
        j, ctx = r.intervene(net, dev.task, event, np.zeros((16, 11)))
        self.assertFalse(ctx[-1].any())
        np.testing.assert_array_equal(j, np.where(event.i // 2 == 0, 2, 0))
