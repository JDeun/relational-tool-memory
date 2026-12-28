import unittest

import numpy as np
import rtm_repair_memodaydory_violetgull as m
import torch


class Continue(unittest.TestCase):
    def test_sparse(self):
        rng = np.random.default_rng(95799001)
        _, _, base, _ = m.b.i.j.r.init(95799002)
        x, y = m.b.i.j.queries(rng, 24)
        p = m.w.capture(base, x)
        cue = y[:, :4]
        r = m.b.vec(np.repeat([0.0, 0.75], 12))[:, None]
        state = m.w.write(p, r)
        last, _value, stop, _, _, counts = m.route(p, state, cue, "adaptive")
        self.assertTrue(0 < int(stop.sum()) <= 12)
        self.assertEqual(counts, [24] + [int((~stop).sum())] * 2)
        long, _, history = m.w.tail(p, state)
        torch.testing.assert_close(long[~stop], last[~stop])
        torch.testing.assert_close(history[stop, 0], last[stop])
