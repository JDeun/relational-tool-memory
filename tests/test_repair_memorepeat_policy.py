import unittest

import numpy as np
import rtm_repair_memorepeat_policy as p


class RepeatTest(unittest.TestCase):
    def test_existing_only(self):
        seen = []

        def fn(x):
            seen.append(x)
            return x + 1

        result = p.history((fn, fn), (2,), (3,))
        self.assertEqual(seen, [2, 2, 3, 3])
        self.assertEqual(result[1], ("(3,)", "4", "4"))
        self.assertEqual(p.rerun().shape, (32, 2, 3))

    def test_choose(self):
        x = np.ones((3, 32, 8, 2, 2))
        x[..., 0, 0] += 1e-13
        x[..., 1, 1] += 1
        y = p.choices(x)
        self.assertTrue((y[..., 0, 0] == 0.5).all())
        self.assertTrue((y[..., 1, 0] == 0).all())
        x[:2, ..., 0, 1] = 3
        z = p.choices(x)
        self.assertTrue((z[:2, ..., 1, 1, 0] == 1).all())
        self.assertTrue((z[..., 5] == y[..., 5]).all())
        x[0, 0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            p.choices(x)

    def test_unobserved(self):
        rng = np.random.default_rng(7530)
        x = rng.random((3, 32, 8, 2, 2))
        y = p.choices(x)
        x[..., 0, 1] = 2
        self.assertTrue(np.array_equal(y[..., 0, :, :], p.choices(x)[..., 0, :, :]))
