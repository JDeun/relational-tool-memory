import unittest

import numpy as np
import rtm_repair_echo_verify as check
import rtm_repair_echotime_game as game
import rtm_repair_echotime_policy as plan
import rtm_repair_echotime_score as grade


class Timing(unittest.TestCase):
    def test_game_tie_and_nonuniform(self):
        for p in (
            np.eye(3) + 0.5,
            np.array([[5, 2], [1, 4], [1, 4], [0.1, 0.1]]),
            np.ones((10, 5)),
        ):
            a, b = game.matrix_game(p)
            self.assertAlmostEqual(a.sum(), 1)
            self.assertAlmostEqual(b.sum(), 1)
            self.assertLessEqual((p @ b).max() - (a @ p).min(), 1e-12)
        with self.assertRaises(ValueError):
            game.matrix_game(np.array([[1.0, 0.0]]))

    def test_schedule_before_and_after_change(self):
        law = check.analytic()
        x = plan.coefficients(law)
        for j in range(8):
            for k, (t, act) in enumerate(plan.ACTIONS):
                np.testing.assert_allclose(
                    x[j, k, t], law["first"][:, act].mean(0), rtol=0, atol=1e-14
                )
                if t:
                    np.testing.assert_allclose(
                        x[j, k, t - 1],
                        np.outer(law["mass"][:, act].mean(0), law["mu"].mean(0)),
                        rtol=0,
                        atol=1e-14,
                    )
        self.assertFalse(np.allclose(x[0, 1, 1], x[7, 1, 1]))
        np.testing.assert_allclose(x[0, 10, 2:], x[7, 10, 2:])

    def test_no_pretreatment_information_and_value_of_waiting(self):
        law = check.analytic()
        p = plan.forecast(np.array([0.2, 0.7, 0.755, 0.8]), plan.coefficients(law))
        self.assertTrue((p["value"][:, 3] >= p["value"][:, 2] - 1e-10).all())
        for a, (t, _) in enumerate(plan.ACTIONS):
            np.testing.assert_allclose(
                p["signed"][:, :, a, :t, 0],
                p["signed"][:, :, a, :t, 1],
                rtol=0,
                atol=1e-14,
            )
        self.assertTrue((p["mass"][:, 2, 9:] == 0).all())

    def test_minimum_after_averaging(self):
        r = np.full((2, 5, 2, 2, 2, 64, 4, 8), 0.5)
        r[:, 0, :, :, :, :, 3, :4] += 0.02
        r[:, 0, 0, :, :, :, 3, :4] -= 0.04
        pair = np.stack((np.arange(64) % 8, (np.arange(64) + 1) % 8), axis=1)
        x = grade.screen(r, pair)
        np.testing.assert_allclose(x["gap"], 0, atol=1e-14)
        self.assertFalse(x["unique"].any())
