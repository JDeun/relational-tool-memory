"""R1488. Independent control cases for signed decomposition of decision gains."""

import unittest

import numpy as np
from rtm_trust_receipt_attribution import split


class TestAttribution(unittest.TestCase):
    def test_paths(self):
        c = np.tile(np.array([[0.8, 0.6], [0.9, 0.2]]), (4, 1, 1))
        off = np.zeros((4, 2), int)
        a = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        count, part = split(c, off, a)
        self.assertEqual(
            count,
            {
                "earlier": 0,
                "later": 2,
                "swapped": 2,
                "both": 1,
                "changed": 3,
                "better": 2,
                "worse": 1,
            },
        )
        np.testing.assert_allclose(part["time"], [0, -0.1, 0, 0.15])
        np.testing.assert_allclose(part["record"], [0, 0, 0.2, 0.45])
        for k, v in (("timeLimit", 0), ("recordLimit", 0.2), ("jointLimit", 0.6)):
            np.testing.assert_allclose(part[k], v)
        _, rev = split(c, a, off)
        for k in ("time", "record", "total"):
            np.testing.assert_allclose(rev[k], -part[k], atol=1e-12)

    def test_equal(self):
        off = np.zeros((2, 2), int)
        counts, d = split(np.ones((2, 3, 2)), off, off + 1)
        self.assertEqual(counts["better"] + counts["worse"], 0)
        self.assertTrue(all((x == 0).all() for x in d.values()))
        with self.assertRaises(AssertionError):
            split(np.ones((2, 3, 2)), off, off - 1)
