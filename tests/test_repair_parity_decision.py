import unittest

import numpy as np
import rtm_repair_parity_decision as rule
import rtm_repair_parity_score as grade


class ParityDecisionTest(unittest.TestCase):
    def test_replay_equal_axes(self):
        ticket = np.repeat(np.arange(24), 2)
        table = np.arange(96).reshape(6, 2, 4, 2).astype(str)
        law = np.broadcast_to(np.array([0.5, 0.0, 0.0, 0.5]), (2, 24, 64, 4))
        select = np.random.default_rng(11).integers(
            2, size=(2, 2, 48, 64), dtype=np.uint8
        )
        answers = np.broadcast_to(
            np.arange(2, dtype=np.uint8), (5, 3, 2, 2, 48, 64, 2)
        ).copy()
        answers[:, 2] = 0
        answers[3, 0] = 0
        answers[4, 0] = 1 - answers[4, 0]
        plan = {
            "select": select,
            "answers": answers,
            "start": np.random.default_rng(12).integers(
                4, size=(2, 24, 64), dtype=np.uint8
            ),
        }
        score = grade.measure(plan, ticket, table, law)
        for n, v in enumerate([1, 0.9, 0.75, 0.5, 1]):
            np.testing.assert_allclose(score["rate"][n, 0], v)
        result = rule.evaluate(score, np.arange(48).reshape(6, 2, 2, 2))
        np.testing.assert_array_equal(result["screen"], [False, True])
        np.testing.assert_allclose(result["lead"][1], 0.4)
        np.testing.assert_allclose(result["interval"][:, 1], 0.4)

    def test_pairs(self):
        with self.assertRaises(ValueError):
            rule.evaluate(
                {"rate": np.zeros((5, 3, 2, 2, 48, 64))}, np.zeros((6, 2, 2, 2), int)
            )
