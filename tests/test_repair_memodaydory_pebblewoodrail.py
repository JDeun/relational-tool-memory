import unittest

import numpy as np
import rtm_repair_memodaydory_pebblewoodrail as m


class TestB(unittest.TestCase):
    def test_xor(self):
        v = np.arange(256)[:, None] & (2 ** np.arange(8)) != 0
        x = 1.0 - 2.0 * m.augment(v)
        np.testing.assert_array_equal(x.T @ x, 256 * np.eye(36))

    def test_cases(self):
        seed = 204356001
        trained = m.a.c.fit(seed + 50)
        state = m.train(seed)
        for k in (0, 2, 3, 7):
            row = m.trial(seed + 100 * k, k, trained, 64, state)
            idx = row["info"]["policy"].index(1)
            self.assertEqual(
                row["scores"]["protected"],
                row["scores"][("eight", "both", "ignore", "fixedprior")[idx]],
            )

    def test_mask(self):
        seed = 204356015
        m0 = m.original(seed, 0)[2]
        m1 = m.circuit(seed, 0)[2]
        col = int(m.u.stream(seed, 4).choice(8, size=2, replace=False)[1])
        self.assertTrue(np.any((m.augment(m1)[:, 8:] == m0[:, col, None]).all(0)))
