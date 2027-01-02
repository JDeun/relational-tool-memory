"""Small hand-checked FP32 edits, including signed zero and bin crossings."""

import unittest

import numpy as np
from rtm_repair_memodaydory_undo import apply, restore, summarize


class Undo(unittest.TestCase):
    def test_lost_half_ulp(self):
        x = np.ones((1, 2, 8), np.float32)
        step = np.zeros((1, 8), np.float32)
        step[0, 0] = 2**-24
        w, naive, m, s = apply(x, step)
        self.assertEqual(w[0, 0, 0], 1.0)
        self.assertLess(naive[0, 0, 0], 1.0)
        self.assertEqual(m.tolist(), [[[1], [0]]])
        self.assertEqual(s.tolist(), [1.0])
        self.assertEqual(restore(w, step, m, s).tobytes(), x.tobytes())
        a = summarize(x, step, w, naive, m)
        self.assertEqual(a["lost"], 1)
        self.assertEqual(a["driftCoordinates"], 1)
        self.assertEqual(a["correctionBytes"], 6)

    def test_noncontiguous_pairs(self):
        x = np.tile(
            np.array([0.0, -0.0, 1.0, -1.0, 2.0, np.pi, -0.1, -0.01], np.float32),
            (3, 2, 2),
        )
        x = x[::-1, :, ::-1]
        step = np.linspace(-0.2, 0.2, 48, dtype=np.float32).reshape(3, 16)
        initial = x.tobytes()
        w, _, m, s = apply(x, step)
        self.assertEqual(initial, x.tobytes())
        self.assertEqual(restore(w, step, m, s).tobytes(), initial)
        with self.assertRaises(ValueError):
            restore(w, step, m, s[1:])

    def test_bad_inputs(self):
        x = np.ones((1, 2, 8), np.float32)
        step = np.ones((1, 8), np.float32)
        for a, b in (
            (x.astype(float), step),
            (x, step * np.inf),
            (x[:, :, :7], step[:, :7]),
            (x, step[:, 1:]),
        ):
            with self.assertRaises(ValueError):
                apply(a, b)
        with self.assertRaises(FloatingPointError):
            apply(x * np.finfo(np.float32).max, step * np.finfo(np.float32).max)
