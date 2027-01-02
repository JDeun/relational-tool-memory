"""Small analytic counterexample with two keys and two value coordinates."""

import unittest

import numpy as np
import rtm_repair_memodaydory_keel as keel


class Keel(unittest.TestCase):
    def test_one_handmade_example(self):
        u = np.array([1.0, 0.0])
        key = np.array([1.0, 1.0]) / np.sqrt(2)
        value = np.array([0.0, 1.0])
        delta = np.outer(keel.DECAY * u, u)
        states = {}
        for mode in keel.MODES:
            before = np.outer(key, keel.response(value, mode))
            after = np.outer(key, keel.response(value - delta.T @ key, mode))
            target = delta + keel.BETA * (after - before)
            actual = keel.direct_step(delta, key, value, mode)
            np.testing.assert_allclose(actual, target, atol=1e-15)
            states[mode] = actual
        self.assertEqual(np.linalg.matrix_rank(states["fixed"]), 1)
        self.assertEqual(np.linalg.matrix_rank(states["projected"]), 1)
        self.assertEqual(np.linalg.matrix_rank(states["soft"]), 2)
        self.assertLess(np.linalg.det(states["soft"]), 0.0)

        sample = (
            u,
            np.array([[key, value, u]]),
            np.array([[value, u, key]]),
            np.array([key]),
            np.array([value]),
        )
        for mode in keel.MODES:
            out = keel.trajectory(sample, mode, (1,))
            report = keel.summarize([out])
            self.assertEqual(report["updates"], 3)
            self.assertLess(report["maxDirectAbsError"], 1e-14)
            end = out["endpoints"][1]
            self.assertLessEqual(end["rank1FroError"], end["axisFroError"] + 1e-14)
            if mode == "soft":
                self.assertGreater(end["axisReadError"], 1e-6)
                self.assertGreater(end["rank1RelativeFroError"], 1e-6)
            else:
                self.assertLess(report["maxAxisAbsError"], 1e-14)
                self.assertEqual(end["axisSignMismatch"], 0)
