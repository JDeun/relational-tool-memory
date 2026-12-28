import unittest

import numpy as np
import rtm_repair_memodaydory_tideowl as t


class Access:
    def __init__(self, x):
        self.x = x
        self.counts = np.zeros(x.shape[:2], int)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        self.counts[index] += 1
        return self.x[index]


class Stopping(unittest.TestCase):
    def test_only_prefix(self):
        rng = np.random.default_rng(88445)
        m = t.c.fit(rng, 24)
        g = t.gates(m, rng, 32)
        o, _ = t.c.g.panel(rng, 3, 18)
        for name in g:
            a = Access(o.events)
            k, p = t.read(m, a, g[name])
            np.testing.assert_array_equal(a.counts, np.arange(8) < k[:, None])
            np.testing.assert_allclose(p, t.read(m, o.events, force=k)[1])

    def test_offpolicy(self):
        j = np.array(
            [
                [
                    [[0.4, 0.1, 0, 0], [0.3, 0.2, 0, 0]],
                    [[0.4, 0.1, 0, 0], [0.2, 0.3, 0, 0]],
                ]
            ]
        )
        r = [
            t.rewards(j, np.array([i]), np.array([0]), np.array([0]))["corrected"][0]
            for i in (0, 1)
        ]
        self.assertAlmostEqual(sum(r) / 2, 1.0)
