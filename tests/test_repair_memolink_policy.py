import unittest

import numpy as np
import rtm_repair_memolink_policy as p


def fixture(seed=8):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, 3, 2, 12))
    return {
        "testPhi": x / np.linalg.norm(x, axis=-1, keepdims=True),
        "runs": np.tile(["(12,3)", "2", "7"], (32, 3, 1)),
    }


class LinkTest(unittest.TestCase):
    def test_exchange(self):
        d = fixture()
        a = p.features(d)
        d["testPhi"][:, 2] = d["testPhi"][:, 2, ::-1]
        d["testPhi"][:, :2] = d["testPhi"][:, 1::-1]
        np.testing.assert_allclose(a, p.features(d), atol=1e-12)

    def test_only_observed(self):
        d = fixture()
        f = p.features(d)
        d["testPhi"][3, 0, 1] *= -1
        g = p.features(d)
        np.testing.assert_array_equal(f[:, :, 0], g[:, :, 0])
        np.testing.assert_array_equal(f[:, :3], g[:, :3])
        self.assertFalse(np.array_equal(f, g))

    def test_train_only(self):
        f = p.features(fixture())
        z = p.predict(f, f)
        u = p.predict(f, p.features(fixture(9)))
        np.testing.assert_array_equal(u["cut"], z["cut"])
        np.testing.assert_array_equal(u["parameters"], z["parameters"])
        self.assertEqual(z["parameters"][1, 6], 0)
