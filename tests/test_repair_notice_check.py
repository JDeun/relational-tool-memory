"""Synthetic checks against all four initial settings and possible changes."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_notice_check import expected


def exhaustive(topic, links, choice):
    success = 0.0
    for source, prior in enumerate((0.65, 0.35)):
        risky = links[source] if topic == 0 else 1 - links[source]
        for old in product(range(2), repeat=2):
            for new in product(range(2), repeat=2):
                mass = prior / 4
                for axis in range(2):
                    flip = 0.5 if axis == risky else 0.125
                    mass *= flip if old[axis] != new[axis] else 1 - flip
                predicted = list(old)
                predicted[choice] = new[choice]
                if tuple(predicted) == new:
                    success += mass
    return success


class RepairNoticeCheckTest(unittest.TestCase):
    def setUp(self):
        self.topic = np.array([0, 1, 1])
        self.links = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
        self.choice = np.zeros((3, 4), dtype=np.uint8)

    def test_both_topics_and_conflicting_links(self):
        p = expected(self.topic, self.links, self.choice)
        self.assertEqual(p.shape, (3, 4))
        self.assertEqual(p.dtype, np.float64)
        np.testing.assert_array_equal(p[0], [0.74375, 0.5, 0.875, 0.63125])
        np.testing.assert_array_equal(p[1], [0.63125, 0.875, 0.5, 0.74375])
        np.testing.assert_array_equal(
            expected(1 - self.topic, self.links, 1 - self.choice), p
        )

    def test_independent_enumeration_and_batches(self):
        choice = np.random.default_rng(6254).integers(2, size=(2, 3, 3, 4))
        prob = expected(self.topic, self.links, choice)
        self.assertEqual(prob.shape, choice.shape)
        for index in np.ndindex(choice.shape):
            row, column = index[-2:]
            reference = exhaustive(self.topic[row], self.links[column], choice[index])
            self.assertAlmostEqual(prob[index], reference, places=14)
        best = expected(self.topic, self.links, self.topic[:, None] ^ self.links[:, 0])
        self.assertTrue((best >= prob).all())
        self.assertAlmostEqual(best.mean(), 0.809375)

    def test_invalid_inputs(self):
        t, l, c = self.topic, self.links, self.choice
        for args in (
            (t[:, None], l, c),
            (t + 1, l, c),
            (t.astype(float), l, c),
            (t, l[:3], c),
            (t, l + 1, c),
            (t, l[[0, 0, 2, 3]], c),
            (t, l, c.T),
            (t, l, c + 2),
            (t, l, c.astype(float)),
            (t, l, c[..., None]),
        ):
            with self.assertRaises(ValueError):
                expected(*args)
