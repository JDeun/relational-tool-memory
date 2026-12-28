import unittest

import numpy as np
import rtm_repair_memodaydory_berryjay as t


class Intervene(unittest.TestCase):
    def test_different(self):
        o, z = t.panel(np.random.default_rng(88441), 1, 3)
        c = np.arange(3)
        z = z._replace(cause=c, original=o.y[:, 0] ^ (c != 0), draw=np.ones(3))
        np.testing.assert_array_equal(t.probe(o, z, c * 0), [0, 1, 1])
        np.testing.assert_array_equal(t.probe(o, z, c * 0 + 1), [0, 0, 1])
        self.assertEqual(
            (t.target(o, z) ^ t.values(z.rule, o.targets)).sum(1).tolist(), [0, 1, 2]
        )

    def test_unique(self):
        o, _z = t.panel(np.random.default_rng(88442), 3, 32)
        self.assertTrue(
            all(len(set(v)) == 22 for v in np.column_stack((o.x, o.targets)))
        )
