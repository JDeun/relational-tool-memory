import unittest

import numpy as np
from rtm_repair_memodayimpact_policy import panel, replay


class FrozenBindings(unittest.TestCase):
    def setUp(self):
        self.w = np.array([0.75, 0.6, 0.8])
        shape = (6, 64, 4)
        p = np.broadcast_to(
            np.stack([1 - self.w, self.w], 1).reshape(6, 1, 1), shape
        ).copy()
        gate = p > 0.5
        left = np.full(shape, -2.0)
        right = np.where(gate, -0.25, 1.0)
        self.plain = np.stack((left[0], right[0]), axis=-1)
        self.raw = {
            "plain": self.plain.copy(),
            "interventionP": p,
            "interventionScore": np.where(gate, right, left),
            "interventionLeft": left,
            "interventionRight": right,
            "interventionA": np.full(shape, -1.0),
            "interventionB": np.full(shape, 0.01),
            "interventionGate": gate.astype(np.int64),
        }

    def test_readers_and_opposing_direction(self):
        pred = panel(self.w, self.plain, self.raw)
        self.assertEqual(pred.shape, (3, 3, 2, 64, 4))
        np.testing.assert_array_equal(
            pred[:, :, :, 0, 0],
            [
                [[0, 0], [0, 0], [0, 0]],
                [[0, 1], [0, 1], [0, 1]],
                [[0, 1], [0, 0], [0, 1]],
            ],
        )
        ep = {"group": np.arange(64) % 3, "choice": np.arange(64) % 2}
        pred[0] = pred[1]
        old = np.stack([pred[:, i % 3, i % 2, i] for i in range(64)], axis=1)
        np.testing.assert_array_equal(replay(pred, ep, old, 1 - old[0]), [256] * 4)
        old[0, 4, 1] ^= 1
        np.testing.assert_array_equal(
            replay(pred, ep, old, 1 - old[0]), [255, 256, 256, 255]
        )

    def test_corruption(self):
        for key in ("Gate", "P", "Score", "Left", "Right", "A", "B"):
            with self.subTest(key=key):
                a = self.raw["intervention" + key]
                a[0, 0, 0] += 1
                with self.assertRaises((AssertionError, ValueError)):
                    panel(self.w, self.plain, self.raw)
                a[0, 0, 0] -= 1
        self.raw["plain"][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            panel(self.w, self.plain, self.raw)
