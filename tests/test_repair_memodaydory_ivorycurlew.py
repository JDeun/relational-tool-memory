import unittest

import numpy as np
import rtm_repair_memodaydory_ivorycurlew as m


class Cost(unittest.TestCase):
    def test_tree(self):
        rng = np.random.default_rng(95599001)
        tab = rng.dirichlet(np.ones(16))
        bits = m.b.f.S
        state, idx, _ = m.b.prev.write(tab, bits)
        np.testing.assert_allclose(m.tree(tab, bits), m.b.prev.restore(state, idx))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 5)
        with self.assertRaises(AssertionError):
            m.validate([], [])

    def test_single_pass(self):
        import torch

        rng = np.random.default_rng(95599002)
        _, _, base, _ = m.b.i.j.r.init(95599003)
        x, y = m.b.i.j.queries(rng, 24)
        p = m.w.capture(base, x)
        cue = y[:, :4]
        r = m.b.vec(rng.uniform(-1, 1, size=(4,)))
        real = m.w.write(p, r)
        changed = m.w.tail(p, real)[0]
        normal = m.w.tail(p, p.normal)[0]
        score = m.z.evidence(
            changed, normal, cue[..., None] * p.q[:, 3], m.z.unit_response(p)
        )
        output, val = m.internal(base, x, cue, r)
        torch.testing.assert_close(val, score, atol=1e-10, rtol=0)
        torch.testing.assert_close(
            output, m.w.patch(base, x, p, real, changed), atol=1e-10, rtol=0
        )
