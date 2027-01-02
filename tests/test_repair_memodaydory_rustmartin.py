import unittest

import numpy as np
import rtm_repair_memodaydory_rustmartin as m


class Conditional(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(95399001)
        net, _ = m.z.train(rng)
        v, _, event = m.z.future(rng, m.z.links(rng), 1, 19)
        for p in (np.eye(96)[:19], m.b.d.norm(rng.random((19, 96)))):
            expected = m.b.t.utility(p, v.task, net, m.b.t.possible(net, event))
            for sparse in (True, False):
                y, _ = m.contraction(p, v.task, net, event, sparse)
                np.testing.assert_allclose(y, expected, rtol=0, atol=1e-11)
