import unittest

import numpy as np
import rtm_trust_pool_grade as grade


class Grades(unittest.TestCase):
    def test_shift(self):
        x = np.arange(14)[None, :]
        r = grade.model.reverse
        np.testing.assert_array_equal(r(r(x)), x)
        np.testing.assert_array_equal(x[:, 5:9], r(x)[:, 5:9])
        p = grade.model.prior_odds(np.zeros(3), np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(p, [-np.inf, 0.0, np.inf])

    def test_mixtures(self):
        m = np.tile([True, False], (8, 8))
        loss = np.broadcast_to(m[:, None], (8, 14, 16)).astype(float)
        for flip in (False, True):
            v = grade.estimate(loss, m, flip)
            expected = np.tile(np.arange(5)[:, None] / 4, (1, 4))
            np.testing.assert_array_equal(v, 1 - expected if flip else expected)
        a = grade.compare(np.tile(np.arange(4), (5, 1)))
        self.assertEqual(a["gain"], 1.5)
        self.assertEqual(a["families"], [0.0, 1.0, 2.0, 3.0])

    def test_guard(self):
        y = np.ones((8, 16, 64))
        phase = np.zeros_like(y, dtype=int)
        phase[..., :5] = np.arange(5)
        m = np.tile([True, False], (8, 8))
        p = np.ones((8, 14, 16, 64))
        names = [
            "pooled_off",
            "interaction",
            "posterior",
            "pooled_opposite",
            "simple",
            "known_rate",
            *map(str, range(37)),
        ]
        arms = dict.fromkeys(names, 0.5 * p)
        arms["pooled"] = arms["pooled_off"] = 0.8 * p
        arms[grade.MAIN] = p
        r = grade.grade(y, m, phase, arms)
        self.assertTrue(r["pass"] and r["estimatePass"])
        p[..., 3] = 0.7
        r = grade.grade(y, m, phase, arms)
        self.assertFalse(r["pass"] or r["guard"])
        self.assertGreater(r["vs"]["pooled_off"]["gain"], 0.0)
