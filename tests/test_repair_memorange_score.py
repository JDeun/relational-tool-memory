import unittest

import numpy as np
import rtm_repair_memorange_score as s
from test_repair_memorange_policy import example


class BoundTest(unittest.TestCase):
    def test_any_answer(self):
        _, z = example()
        v = z["actions"]
        v.fill(1)
        ref = {"mix": np.full((2, 11), 0.5)}
        y = s.evaluate(z, ref)
        np.testing.assert_array_equal(y["ceiling"], 0.5)
        v[..., 4] = -1
        y = s.evaluate(z, ref)
        np.testing.assert_array_equal(y["ceiling"][..., 1, 1], y["free"])
        self.assertLess(y["free"], 1)
        self.assertGreater(y["free"], 0.75)
        np.testing.assert_array_equal(y["ceiling"][..., 0], 0.5)

    def test_one_experience(self):
        _, z = example()
        v = z["actions"]
        for a in (0, 1):
            v[:, :, :, :, a] = 1 - 2 * a
        ref = {"mix": np.full((2, 11), 0.5)}
        y = s.evaluate(z, ref)
        np.testing.assert_allclose(y["ceiling"], 0.81)
        with self.assertRaises(ValueError):
            s.evaluate(z, {"mix": np.ones((2, 11))})

    def test_exhaustive(self):
        _, z = example()
        v = z["actions"][:, :, :, :, :, :, :3]
        law = s.joint(z)
        tilt = law - law[:, ::-1, ::-1]
        u, plan = s.maximize(v, tilt)
        m = v[0, 1].astype(np.int64)
        for i in (0, 40, 55, 80):
            res = (tilt[i][..., None] * m).sum(axis=(0, 1, 2, 3))
            self.assertEqual(res[plan[0, 1, i]], res.max())
        brute = sum((m * t[..., None]).max(-1).sum() for t in tilt)
        self.assertEqual(u[0, 1, 1], brute)
