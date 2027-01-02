"""Sign, ties, changes from the shared response, and opposite-policy controls."""

import unittest

import numpy as np
import rtm_repair_memodaysecant_data as d
import rtm_repair_memodaysecant_score as s


class ResponseSplitTest(unittest.TestCase):
    def sample(self, positive, negative, f=1.0):
        sign = np.tile(np.array([1, -1])[:, None], (1, 64))
        axis = np.full((64, 4), float(f))
        yes, no = np.full_like(axis, positive), np.full_like(axis, negative)
        mid, delta, actions = d.split(yes, no, sign, axis)
        np.testing.assert_allclose(mid + delta, yes)
        np.testing.assert_allclose(mid - delta, no)
        return s.grade(
            {
                "axis": np.stack([axis, axis]),
                "positive": np.tile(yes, (2, 2, 1, 1)),
                "negative": np.tile(no, (2, 2, 1, 1)),
                "delta": np.tile(delta, (2, 2, 1, 1)),
                "actions": np.tile(actions, (2, 2, 1, 1, 1, 1)),
                "sign": np.stack([sign, sign]),
            },
            np.ones((2, 64, 4), int),
        )

    def test_strong_midpoint(self):
        a = self.sample(3, 1)
        self.assertTrue(a["exact"])
        np.testing.assert_array_equal(a["hits"][0, 0], [256, 512, 512])
        self.assertTrue((a["sameDelta"] == -256).all())
        self.assertFalse(a["otherDelta"].any())

    def test_opposite_slope(self):
        a = self.sample(-1, 1)
        self.assertFalse(a["exact"])
        self.assertTrue((a["disagree"] == 512).all())
        self.assertTrue((a["ci"] == -512).all())
        self.assertTrue((a["otherDelta"] == -512).all())

    def test_ties_excluded_even_when_actions_agree(self):
        for pair in [(1, 0), (0, -1)]:
            a = self.sample(*pair)
            self.assertFalse(a["exact"])
            self.assertFalse(a["disagree"].any())
            self.assertTrue((a["ties"] == 256).all())
        self.assertFalse(self.sample(1, -1, 0)["exact"])
        self.assertFalse(self.sample(1, 1)["exact"])
