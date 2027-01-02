import unittest

import numpy as np
import rtm_repair_noisyaudit_policy as p


class Evidence(unittest.TestCase):
    def test_inclusive(self):
        act, prob = p.posterior(-4, 0, 1)
        self.assertEqual(prob[1], 0.5)
        self.assertEqual(act[0, 1], 1)
        self.assertEqual(act[1, 1], 0)
        for c in range(-16, 17):
            for r in (-1, 1):
                acts, a = p.posterior(c, 0, r)
                other, b = p.posterior(c, 1, r)
                self.assertTrue(np.array_equal(a, b[::-1]))
                np.testing.assert_array_equal(acts, other[:, ::-1])
                self.assertFalse((acts[1] < 0).any())

    def test_independent_actions(self):
        c = np.full((4, 16), 2)
        slot = np.repeat(np.arange(16), 8)
        history = np.tile([["x", "a"], ["x", "a"], ["x", "b"], ["x", "b"]], (16, 1))
        request = np.tile(["X", "A"], (128, 1))
        v = np.arange(64) % 2
        labels = p.STATES[:4, v] * np.tile([1, 1, -1, -1], 16)
        past = np.tile(["a", "b"], (16, 2, 1))
        live = np.tile(["A", "B"], (128, 1))
        strength = np.tile([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], (4, 16))
        args = (history, request, slot, labels, v, c, strength)
        a, s, _ = p.actions(*args, past, live)
        self.assertTrue((s[:, :, :, 1] == s[:, :, :, 5]).all())
        self.assertTrue((s[:, :, 0, 5, 1::8] == 1).all())
        self.assertTrue((s[:, :, 1, 1, 1::8] == -1).all())
        b, t, _ = p.actions(*args, past[..., ::-1], live)
        np.testing.assert_equal(s, t)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_equal(a[:, :, :, 5], b[:, :, :, 5])
        b, t, _ = p.actions(*args, past, live[..., ::-1])
        np.testing.assert_equal(a, b)
        np.testing.assert_equal(s, -t)

    def test_measured_and_off(self):
        fixed = {
            "readers": np.ones((6, 12, 128)),
            "damaged": np.ones((2, 6, 5, 128)),
            "extra": np.ones((2, 2, 128)),
            "values": -np.ones((2, 32, 128)),
            "choice": -np.ones((2, 32, 128)),
        }
        choices = p.bank(fixed)
        np.testing.assert_equal(choices[:, 6:8, 0], 1)
        np.testing.assert_equal(choices[:, 6:8, 1:13], -1)
        np.testing.assert_equal(choices[:, 8], -1)
        edit = np.ones((4, 2, 2, 8, 16, 2), np.int8)
        edit[:, :, :, 7] = 0
        live = np.zeros((4, 2, 2, 8, 128), np.int8)
        live[:, :, :, 1, 0] = -1
        state, decision = p.lookup(edit, live, np.repeat(np.arange(16), 8), choices)
        np.testing.assert_equal(state[:, :, :, 7], 8)
        np.testing.assert_equal(decision[:, :, :, :, 7], -1)
        np.testing.assert_equal(decision[:, :, :, :, 1, :, 0], -1)
