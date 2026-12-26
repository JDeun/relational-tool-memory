import unittest
from itertools import product

import numpy as np
import rtm_repair_memoroute_verify as verify


def phrases():
    # Each two-character training phrase spans one orthogonal coordinate.
    train = [chr(ord("A") + n) + "?" for n in range(16)]
    return np.array([train, [x + "x" for x in train]]).reshape(2, 4, 2, 2)


def capture(invert=False):
    h = np.zeros((2, 2048, 2), dtype=np.float32)
    hidden = h.reshape(2, 32, 4, 2, 2, 2, 2, 2)
    hidden[..., 0] = [[3, -5], [5, -3]]
    hidden[0, ..., 1] = 1
    hidden[1, ..., 1] = 2
    if invert:
        hidden[1, :, :, 0, ..., 0] *= -1
    logits = np.zeros((2, 3, 2048, 2), dtype=np.float32)
    held = logits[1].reshape(3, 32, 4, 2, 2, 2, 2, 2)
    # Off always follows the literal. Memory always follows the function.
    held[0, ..., 0] = np.array([1, -1])[:, None, None] * [1, -1]
    held[1, ..., 0] = [1, -1]
    held[2, ..., 0] = [-1, 1]
    return {"h": h, "logits": logits}


class MemoRouteVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = {"phrases": phrases(), "runs": np.tile(["(2, 8)", "2", "8"], (2, 32, 3, 1))}
        cls.z = verify.decisions(d, [capture(), capture(True)])
        cls.y = verify.rebuild(cls.z)

    def test_character_counts_and_unseen_test_norm(self):
        self.assertEqual(verify._grams("aaaa"), {"aa": 3, "aaa": 2, "aaaa": 1})
        self.assertEqual(verify._grams("A ?"), {"A ": 1, " ?": 1, "A ?": 1})
        self.assertNotIn("abcdef", verify._grams("abcdef"))
        self.assertEqual(verify._grams("abcdef")["bcdef"], 1)
        # The training gram and two new grams have equal test weight.
        expected = np.tile([-1.0, 1.0], (4, 2, 1)) / (1.01 * np.sqrt(3))
        np.testing.assert_allclose(self.z["char"], expected, atol=1e-12, rtol=0)

    def test_average_before_normalization_no_intercept(self):
        # The display offsets cancel first. Each training direction occurs
        # 512 times, and the two training directions are orthogonal.
        magnitude = 512 / 512.01 * np.sqrt(2 / 5)
        expected = np.tile([-1.0, 1.0], (2, 32, 4, 2, 2, 1)) * magnitude
        expected[1, :, :, 0] *= -1
        np.testing.assert_allclose(self.z["hidden"], expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(self.y["routing"], [[1, 1], [0, 1], [1, 1]])

    def test_source_specific_targets_and_preservation(self):
        self.assertEqual(self.z["votes"].shape, (2, 32, 4, 2, 2, 2, 2, 8))
        np.testing.assert_array_equal(
            self.y["accuracy"][0], [0.75, 0.75, 1, 1, 1, 1, 1, 1]
        )
        np.testing.assert_array_equal(
            self.y["byRoute"][0, :, :3], [[1, 0.5, 1], [0.5, 1, 1]]
        )
        np.testing.assert_array_equal(self.y["preserve"], [1, 0.75])
        # Model zero beats both constant policies on all 32 pairs. The other
        # comparisons are tied, so the two-sided numerator is two before Holm.
        np.testing.assert_array_equal(
            self.y["adjusted"][0], [12 / 2**32, 12 / 2**32, 1]
        )
        np.testing.assert_array_equal(self.y["adjusted"][1], 1)

    def test_empty_preservation_and_exact_ties(self):
        votes = np.zeros_like(self.z["votes"])
        hidden = np.full_like(self.z["hidden"], 1e-10)
        y = verify.rebuild({**self.z, "votes": votes, "hidden": hidden})
        np.testing.assert_array_equal(y["preserve"], 0)
        np.testing.assert_array_equal(y["accuracy"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1)
        np.testing.assert_array_equal(y["routing"][:2], 0.5)
        np.testing.assert_array_equal(
            verify._vote(np.array([-1.1e-12, -1e-12, 0, 1e-12, 1.1e-12])),
            [-1, 0, 0, 0, 1],
        )

    def test_inclusive_two_sided_large_differences(self):
        for d in ([128, -64, -7, 2, 0], [96, -96], [-128, -121, 104, 7]):
            count = sum(
                abs(np.dot(signs, d)) >= abs(sum(d))
                for signs in product((-1, 1), repeat=len(d))
            )
            self.assertEqual(verify._two_sided(d), count)
        self.assertEqual(verify._two_sided([-128] * 32), 2)
        self.assertEqual(verify._two_sided([0] * 32), 2**32)

    def test_invalid_capture(self):
        with self.assertRaises(ValueError):
            verify._hidden(np.zeros((2, 2048, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            verify._char(np.full((2, 4, 2, 2), "x"))
        with self.assertRaises(ValueError):
            verify.rebuild({**self.z, "votes": self.z["votes"][:, :-1]})
