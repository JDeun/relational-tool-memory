import unittest

import numpy as np
import rtm_repair_memolinkfeedback_policy as p


class History(unittest.TestCase):
    def test_paired_noise(self):
        side, bounds, past, current, cal, flip = p.noise(384)
        for i, b in enumerate(bounds):
            for j, idx in enumerate(np.split(np.arange(i * 256, i * 256 + 256), b)):
                if j != 1:
                    np.testing.assert_array_equal(
                        past[idx] ^ current[idx], side[i] ^ (j == 2)
                    )
        np.testing.assert_array_equal(cal[past == 1, :, 0], cal[past == 1, :, 1])
        np.testing.assert_array_equal(flip[current == 1, 0], flip[current == 1, 1])

    def test_advance(self):
        x = np.zeros((8192, 5), int)
        with self.assertRaises(ValueError):
            p.run(
                x,
                x,
                x,
                x,
                x[:, :2],
                lambda a, b, c, ask: ask(1, 0, np.full((32, 6), 2)),
            )
