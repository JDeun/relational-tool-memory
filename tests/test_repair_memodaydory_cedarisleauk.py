import unittest

import numpy as np
import rtm_repair_memodaydory_cedarisleauk as z


class TestProbe(unittest.TestCase):
    def test_output(self):
        f = np.array([1, 0, 1, 0])
        y = np.array([0, 0, 1, 1])
        mode = np.array([0, 1, 1, 0])
        port = z.fixed(0, None, f, y, mode)
        ix = np.arange(4)
        np.testing.assert_array_equal(port(ix, 1 - f), y ^ mode)
        np.testing.assert_array_equal(port(ix, f), y)

    def test_unchanged(self):
        for k in (0, 7):
            left = z.job(206556001 + 100 * k, k, 48)
            right = z.BASE(206556001 + 100 * k, k, 48)
            for key in ("ans", "flag"):
                np.testing.assert_array_equal(
                    getattr(left._episode.task, key), getattr(right._episode.task, key)
                )

    def test_gate(self):
        base = 206556001
        trained = z.a.c.fit(base + 50)
        for k in (0, 4, 7):
            w = z.run(base + 100 * k, k, trained, 64)
            info = w["info"]
            self.assertLessEqual(info["review"][3], info["fees"][2])
            self.assertEqual(info["signals"][4], info["review"][3])
            self.assertEqual(info["safeoriginal"][3], 0)
