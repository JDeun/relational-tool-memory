import unittest

import numpy as np
import rtm_repair_memodaydory_maplegate as m
import torch


class Later(unittest.TestCase):
    def test_rank(self):
        rng = np.random.default_rng(94999001)
        _, _, base, _ = m.b.i.j.r.init(94999002)
        x, y = m.b.i.j.queries(rng, 24)
        p = m.w.capture(base, x)
        j = m.unit_response(p)
        cue = y[:, :4]
        r = m.b.vec(rng.uniform(-1, 1, size=(4,)))
        real = m.w.tail(p, m.w.write(p, r))[0]
        normal = m.w.tail(p, p.normal)[0]
        score = m.evidence(real, normal, cue[..., None] * p.q[:, 3], j)
        torch.testing.assert_close(score, m.gain(j) * cue * r, atol=1e-10, rtol=0)
        torch.testing.assert_close(
            m.evidence(normal, normal, p.q[:, 3], j), r[None].expand(24, 4) * 0
        )

    def test_wires(self):
        q = m.links(np.random.default_rng(94999003))
        self.assertEqual(len(np.unique(q, axis=0)), 6)

    def test_update(self):
        rng = np.random.default_rng(94999004)
        old, _, first = m.past(rng, m.links(rng), 1, 0)
        with self.assertRaises(AssertionError):
            m.execute(old, first, first.i)
