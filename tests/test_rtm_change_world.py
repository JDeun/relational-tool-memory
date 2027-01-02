import unittest

import numpy as np
from rtm_change_world import FAMILIES, PUBLIC, Query, held_path, rng, train_set


class WorldTests(unittest.TestCase):
    def test_isolation(self):
        other = np.array([[[1, 0, 1], [0, 1, 0]], [[1, 1, 1], [0, 0, 0]]])
        q = Query(other)
        for action in ([0], [0, 3], [-1, 0], [1.0, 0.0]):
            with self.assertRaises(ValueError):
                q(action)
        self.assertEqual(q.used, 0)
        self.assertEqual(q([0, 1]).tolist(), [1, 1])
        self.assertEqual(q([0, 1]).tolist(), [1, 0])
        with self.assertRaises(ValueError):
            q([0, 0])

    def test_unseen_design(self):
        for family in FAMILIES:
            w = held_path(rng(317, 4), family)
            changes = (w[:-1] != w[1:]).sum(1)
            jumps = np.flatnonzero(changes) + 1
            self.assertTrue((abs(jumps - 50 * np.arange(1, 6)) <= 10).all())
            self.assertEqual(
                changes[jumps - 1].tolist(),
                {"single": [1] * 5, "coupled": [3] * 5, "break": [3, 3, 1, 1, 1]}[
                    family
                ],
            )
            self.assertFalse(np.isin(w, [0.15, 0.5, 0.85]).any())

    def test_public(self):
        for x in PUBLIC:
            self.assertEqual(np.argmax(x, axis=1).tolist(), [2, 2, 0, 0, 0])

    def test_training_exposure(self):
        history = next(train_set(404, 1, 8, 9))
        self.assertEqual(history.shape, (9, 8, 2))
        self.assertTrue(np.isin(history[:, :, 1], [0, 1]).all())
        np.testing.assert_array_equal(history, next(train_set(404, 1, 8, 9)))
