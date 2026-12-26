"""Predeclared priority changes and independent checks."""

import unittest

import numpy as np
import rtm_repair_priority_verify as verify

score = verify.score


class TestRepairPriority(unittest.TestCase):
    def setUp(self):
        avg = np.full((2, 2, 2, 3, 11), 0.60)
        avg[..., 0] = np.array([0.64, 0.645, 0.65])
        same = np.zeros((2, 2, 3, 11, 24))
        same[:, :, :, 0] = np.array([0.50, 0.45, 0.40])[:, None]
        self.y = {
            "avg": avg,
            "same": same,
            "base": np.repeat(avg[:, :, 0, ..., None], 9, -1),
            "shift": np.repeat(avg[:, :, 1, ..., None], 8, -1),
        }

    def test_exact_gates(self):
        a = verify.compare.compare(self.y)
        self.assertTrue(a["adopted"].all())
        self.y["shift"][1, 1, 1, 0, 3] = 0.634
        self.y["shift"][1, 1, 1, 0, 4] = 0.656
        b = verify.compare.compare(self.y)
        np.testing.assert_array_equal(b["adopted"], [False, True, True, True])

    def test_uncentered_external_reused(self):
        self.y["avg"][0, 0, 0, 1, 8] = 0.647
        a = verify.compare.compare(self.y)
        np.testing.assert_array_equal(a["adopted"], [True, True, False, False])

    def test_one_seed_can_block_neutral_change(self):
        self.y["same"][1, 0, 2, 0] = 0.401
        a = verify.compare.compare(self.y)
        np.testing.assert_array_equal(a["adopted"], [True, False, True, True])

    def test_direct_factorization(self):
        x = np.array([[1.0, -2.0], [0.0, 0.0], [-1.0, 3.0]])
        r = verify.direct_scores(x, np.array([0, 1]), np.array([1.0, 0.5]))
        np.testing.assert_allclose(
            r, [[0.8275, 0.61375], [0.61375, 0.61375], [0.4, 0.61375]]
        )

    def test_question_change_is_reversible_only_once(self):
        x = np.array(["one old", "two old"])
        np.testing.assert_array_equal(
            score.data.replace(x, "old", "new"), ["one new", "two new"]
        )
        for bad in ("no question", "old old"):
            with self.assertRaises(ValueError):
                score.data.replace(np.array([bad]), "old", "new")

    def test_centering_is_before_the_sign(self):
        anchor = {"text": np.full((5, 2), 2.0), "external": np.full((2, 2, 2, 2), 2.0)}
        x = {k: v - 1 for k, v in anchor.items()}
        u = {
            "base": np.ones(2),
            "neutralBase": np.array([0.0, 2.0]),
            "margin": np.ones((2, 2, 2)),
            "neutral": np.full((2, 2, 2), 2.0),
        }
        v = {"part": np.array([[0.25, 0.25], [-0.5, -0.25]]), "pure": np.array([0, 1])}
        y, _ = score.policy.calibrated(x, anchor, u, v, np.array([1, 0]))
        self.assertTrue((y[:, 0] == -1).all())
        np.testing.assert_array_equal(y[0, 1, :, 0], [-1, 1])
        np.testing.assert_array_equal(y[0, 2, 0], [-1, 1])
        self.assertTrue((y[:, 7:9] == -1).all())
