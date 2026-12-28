import unittest

import numpy as np
import rtm_repair_memodaydory_quartztern as a


class Compact(unittest.TestCase):
    def test_dense(self):
        rng = np.random.default_rng(114999001)
        net, _rho = a.g.train(rng)
        aux = a.prepare(net)
        dev, _obs = a.layer.data.draw(rng, a.g.links(rng), 22, 0.25)
        event = a.g.start(rng, dev)
        for _ in range(12):
            post = rng.dirichlet(np.ones(96) * 0.3, 16)
            ref = a.g.d0.util.contraction(post, dev.task, net, event, False)[0]
            code, ctx = a.plan(post, dev.task, event, aux, False)
            np.testing.assert_allclose(a.finish(code, ctx), ref, atol=1.0e-12, rtol=0)
            code, ctx = a.plan(post, dev.task, event, aux)
            j = a.b.t.choose(event, a.finish(code, ctx))
            best = a.b.t.choose(event, ref)
            np.testing.assert_allclose(
                ref[np.arange(16), j], ref[np.arange(16), best], atol=2.0e-12, rtol=0
            )
