import unittest

import numpy as np
import rtm_repair_memodaydory_juniperbanktern as m


class Prospective(unittest.TestCase):
    def test_upper(self):
        for k in range(8):
            m.trial(168156001 + k, k, 64)

    def test_gate(self):
        job = m.Task(168156101, 1, 32)
        w = job.observe()
        self.assertTrue((m.choice(m.values(w)[1]) == 3).all())
        job.reveal()
        with self.assertRaises(AssertionError):
            job.ask(np.zeros(64, dtype=int))

    def test_different(self):
        o, r, q, d, u, l = -0.7, 0.2, 0.5, 0.9, 0.8, 0.2
        gains = []
        for z, c in [
            (o, q + (1 - q) * o * r),
            (r, 1 - q + q * o * r),
            (2 * q - 1, q * o - (1 - q) * r),
        ]:
            v = 0
            for x in m.SIGNS:
                a = 1 - u + u * l * x
                b = u + (1 - u) * l * x
                v += (
                    max(
                        0,
                        abs(0.6 * (a * z + b * d * c))
                        - abs(a + b * d * (q * o + (1 - q) * r)),
                    )
                    / 4
                )
            gains.append(v)
        np.testing.assert_allclose(gains, [0.007168, 0.02938, 0.0217], atol=1e-12)
