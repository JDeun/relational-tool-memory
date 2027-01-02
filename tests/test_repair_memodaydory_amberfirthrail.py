import unittest

import numpy as np
import rtm_repair_memodaydory_amberfirthrail as w


class TestMenu(unittest.TestCase):
    def test_channels(self):
        s = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        s /= s.sum()
        for bits in ((0, 1, 0), (1, 0, 1)):
            for n in (0, 4, 11, 17, 19):
                signs = [0] * n
                states = np.stack([s] * 6)
                fast = w.joint(states, signs, bits, False)
                np.testing.assert_allclose(
                    fast, w.joint(states, signs, bits, True), atol=1e-12, rtol=0
                )
                for i, bit in enumerate(bits):
                    for t in (0, 1):
                        expected = w.u.mode(w.u.step(s, np.ones(2), [*signs, bit, t]))[
                            1
                        ]
                        self.assertAlmostEqual(
                            fast[2 * i, t].sum(), expected, places=12
                        )

    def test_restricted(self):
        seed = 260966001
        params = w.fit(seed)
        for pack in params[1].values():
            curve = pack[0]
            actual = (
                w.immediate(np.column_stack([1 - w.GRID, w.GRID]), pack).max(1).mean(1)
            )
            np.testing.assert_allclose(curve, actual, atol=1e-12, rtol=0)
        row = w.compare(seed, 5, *params, w.ARMS, w.choose)
        self.assertEqual(row["diag"]["live"], 22)
