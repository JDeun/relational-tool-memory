import unittest

import numpy as np
import rtm_repair_memodaydory_quartzprion as r


class Window(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(99599001)
        p, a = rng.dirichlet(np.ones(81), 2)
        y = rng.uniform(0.01, 0.99, (16, 81))
        gates = r.changed(r.priors("gate", p, p, y, a))
        self.assertFalse(gates[0].any())
        for i in range(16):
            y2 = y.copy()
            y2[i:] = 1
            np.testing.assert_array_equal(
                gates[: i + 1], r.changed(r.priors("gate", p, p, y2, a))[: i + 1]
            )

    def test_events(self):
        rng = np.random.default_rng(99599002)
        x = {k: rng.random((32, 4, 2)) < 0.5 for k in r.ARMS}
        q = rng.integers(3, size=(32, 4))

        def batch(i):
            s = slice(i, i + 16)
            ok = {k: v[s] for k, v in x.items()}
            return {"scores": r.grade(ok, q[s])}, ok, q[s], np.ones((16, 4), bool)

        for i in (4, 8, 12):
            self.assertEqual(
                r.splice(batch(0), batch(16), i)["scores"], batch(i)[0]["scores"]
            )
