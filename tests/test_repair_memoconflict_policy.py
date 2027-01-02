import unittest

import numpy as np
import rtm_repair_memoconflict_policy as p


def sample():
    rng = np.random.default_rng(7509)
    paths = rng.integers(-1, 2, size=(2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8)
    paths[..., 14] = paths[..., ::-1, 0]
    paths[..., 10] = paths[..., ::-1, 13]
    d = {"testPhi": rng.normal(size=(32, 3, 2, 6)), "runs": np.full((32, 3, 3), "a")}
    return d, {"paths": paths}


class ObservableTest(unittest.TestCase):
    def test_invariance(self):
        d, x = sample()
        z = p.policy(d, x, d["runs"][:, 0])
        self.assertTrue(np.isin(z["pick"], (0, 0.5, 1)).all())
        np.testing.assert_array_equal(z["pick"][2, ..., 0], z["pick"][2, ..., 4])
        x["paths"][..., 14] = 0
        with self.assertRaises(ValueError):
            p.policy(d, x, d["runs"][:, 0])

    def test_priority(self):
        v = np.zeros((3, 32, 8, 2, 2, 3), np.int8)
        v[1, 0, ..., 1] = 1
        u = p.choices(v, np.zeros((32, 2, 2)))
        self.assertTrue((u[1, 0, ..., 0] == 1).all())
        self.assertTrue((u[1, 0, ..., 2] == 0).all())
        self.assertTrue((u[1, 0, ..., 4] == 0.5).all())

    def test_rerun(self):
        d, x = sample()
        with self.assertRaises(ValueError):
            p.policy(d, x, d["runs"][:, 1:])
