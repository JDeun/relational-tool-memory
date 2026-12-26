import unittest

import numpy as np
import rtm_repair_roletrust_policy as study


class RoleFit(unittest.TestCase):
    def test_symmetric(self):
        x = np.array([[-1.0, 0], [1.0, 2], [0.0, 2], [1.0, -3]])
        y = np.array([-1, 1, -1, 1])
        w = study.fit(x, y)
        np.testing.assert_allclose(w, study.fit(-x, -y))
        np.testing.assert_allclose(w, study.fit(x * [5, 1], y) * [5, 1])
        np.testing.assert_allclose(w, study.fit(np.repeat(x, 8, 0), np.repeat(y, 8)))
        self.assertGreater(w[0], 0)
        self.assertTrue(np.isfinite(w).all())

    def test_bad(self):
        with self.assertRaises(ValueError):
            study.fit(np.zeros((12, 1)), np.ones(12))
        with self.assertRaises(ValueError):
            study.fit(np.ones((12, 1)), np.zeros(12))

    def test_reader_ablation(self):
        d, u, z = study.base.read.layer.rows(64).T
        raw = {}
        for key, stride in [("shared", 1), ("blank", 8), ("route", 8)]:
            raw[key + "Logits"] = np.column_stack([d, -d])[::stride]
        raw["sharedPlane"] = np.column_stack([u, u * z])
        route = np.array(
            [["A. blue\nB. green\nRequest: blue", "A. green\nB. blue\nRequest: blue"]]
            * 64
        )
        coef = np.zeros((7, 4))
        coef[0, 0] = 1.5
        choice, role = study.predict(
            raw, route, np.eye(2), coef, np.array([-0.9, 0, 0.9])
        )
        self.assertEqual(choice.shape, (21, 3, 2, 2, 2, 64, 2))
        for j in (14, 15, 18):
            np.testing.assert_array_equal(choice[7], choice[j])
        np.testing.assert_array_equal(
            choice[16],
            np.broadcast_to(np.array([-1, 1])[:, None, None], choice[16].shape),
        )
        np.testing.assert_array_equal(role[7], role[18])
        np.testing.assert_array_equal(role[17], np.sign(role[7]))
