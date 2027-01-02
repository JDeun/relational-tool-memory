"""R3162. Independent checks for direction agreement, exclusion and projection."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_agree as study


class Agreement(unittest.TestCase):
    def test_clipped_probabilities(self):
        p = np.array([0.5] * 6)
        b = np.array([0.2, 0.8, 0.2, 0.8, 0.5, 0.2])
        f = 1 - b
        updates = [
            np.array([2.0, -2.0, -0.5, 0.5, 1.0, study.EPS]),
            np.array([0.25, -0.25, 0.2, -0.2, 1.0, 0.4]),
        ]
        (avg, agree, small), ok = study.combine(iter(updates), p, b, f)
        np.testing.assert_array_equal(ok, [True, True, False, False, True, False])
        np.testing.assert_allclose(avg[:2], [0.725, 0.725])
        np.testing.assert_allclose(agree, [0.725, 0.725, 0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(small, [0.65, 0.65, 0.5, 0.5, 0.5, 0.5])

    def test_nested(self):
        models = {
            idx: (idx, None)
            for k in (3, 4, 5)
            for idx in study.combinations(range(5), k)
        }
        for held in range(6):
            single, members, sets = study.select(models, held)
            self.assertNotIn(held, single)
            self.assertEqual(members, sets)
            self.assertEqual(
                {tuple(sorted(set(single) - set(s))) for s in sets},
                {(j,) for j in single},
            )

    def test_raw(self):
        rng = np.random.default_rng(316201)
        x = rng.normal(size=(3, 9, 8, 10))
        z = rng.normal(size=(3, 9, 13, 5))
        z[..., 0] = 1.0
        t = rng.normal(size=(13, 5, 10))
        u = study.raw_update(x, z, t)
        b, p, f = rng.random((3, 3, 9, 8))
        p = b + p * (f - b)
        actual = study.signed.outputs(x, z, t, p, b, f, np.ones_like(p, bool))[0]
        expected = np.clip(p + u * (f - b), np.minimum(b, f), np.maximum(b, f))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
