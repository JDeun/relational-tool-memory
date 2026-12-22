import unittest

import numpy as np
import rtm_repair_memoselective_policy as p


class TestSelection(unittest.TestCase):
    def test_symmetric(self):
        x = np.zeros((4, 29, 1024, 2))
        x[0, 25:29, 0, 0] = [8, 2, 1, 3]
        np.testing.assert_equal(p.symmetric({"logits": x}, 25)[0, 0], 2.0)
        np.testing.assert_array_equal(p.symmetric({"logits": x}, 16), 0)

    def test_frozen(self):
        rng = np.random.default_rng(115)
        old = {
            "signals": rng.normal(size=(4, 1024, 2, 6)),
            "logits": rng.normal(size=(4, 25, 1024, 2)),
        }
        x = rng.normal(size=(4, 1024, 2, 6))
        a, b = p.distilled(old, {"signals": x})
        x[..., 0, 3:] *= -1
        x[..., :3] = 0
        c, d = p.distilled(old, {"signals": x})
        np.testing.assert_array_equal(c, a)
        np.testing.assert_allclose(b, -d)
        self.assertEqual(a.shape, (2, 3, 3))

    def test_shape(self):
        self.assertEqual(len(p.METHODS), 24)
        with self.assertRaises(ValueError):
            p.policy({}, [], [], [])
        with self.assertRaises(ValueError):
            p.policy({}, [{}] * 2, [{}] * 2, [{"logits": np.zeros(1)}] * 2)
