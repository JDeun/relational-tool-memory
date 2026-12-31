import unittest

import numpy as np
import rtm_repair_memodaydory_driftmeadowchat as r


class Movement(unittest.TestCase):
    def test_group(self):
        np.testing.assert_array_equal(r.AGAIN[r.FIRST], r.SECOND)
        np.testing.assert_array_equal(r.BACK[r.FIRST], np.arange(10))
        for key in ("timed", "even"):
            np.testing.assert_allclose(
                np.sum([r.rates(n, key) for n in range(1, 25)], 0), [0.75, 0.25, 0.25]
            )
            g = np.eye(40).reshape(40, 2, 10, 2)
            for n in (3, 7, 15, 18):
                for state in g:
                    y = r.transport(state, n, key)
                    self.assertAlmostEqual(y.sum(), 1)
                    self.assertGreaterEqual(y.min(), 0.0)

    def test_replay(self):
        seed = 282566001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        bank = r.lut.catalog(w)
        value = r.run(seed, 1, "again", True, w, m, bank, r.q.j.h.fit(seed))
        for seq in value["loss"].values():
            self.assertEqual(len(seq), 24)
            self.assertAlmostEqual(seq[0][0], 0.5)
            self.assertTrue(np.min(seq) > -1e-10)
