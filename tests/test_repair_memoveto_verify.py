"""Synthetic decision, decomposition and cut-off checks for R7580."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memoveto_verify as audit
from test_repair_memoaudit_verify import fixture


def _case():
    x = fixture()
    for first, last in np.ndindex(2, 2):
        a, b = 1 - 2 * first, 1 - 2 * last
        v = x["paths"][:, :, :, first, last]
        # Hide the audit to follow the first record. The old learner follows
        # a favorable first audit and abstains when the other side wins.
        v[..., 0] = [a, a, 0]
        v[..., 4] = a
        v[..., 5] = [0, a, b]
        v[..., 6] = [-b, 0, a]
        v[..., 7] = [b, -a, a]
        v[..., 0, 3] = -b
    return x


class MemoVetoVerify(unittest.TestCase):
    def test_each_readers_own_conflict_and_fallback(self):
        x = _case()
        z = audit.decisions(x)
        chosen = z["paths"][0, 0, 0, 0, 1]
        np.testing.assert_array_equal(
            chosen,
            [
                [1, 1, 0, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, -1, 1, -1],
                [-1, 0, -1, 0, 1, 1, 1, 1],
            ],
        )
        np.testing.assert_array_equal(z["opposite"][0, 0, 0, 0, 1], [1, 0, 1])
        # Agreement leaves the learned reader hidden for every signal.
        np.testing.assert_array_equal(z["paths"][0, 0, 0, 0, 0, :, 3], 1)
        x["paths"][..., 1, 5] = 0
        x["paths"][..., 1, 6] = -1
        changed = audit.decisions(x)["paths"][0, 0, 0, 0, 1]
        np.testing.assert_array_equal(changed[:, 0], 1)
        np.testing.assert_array_equal(changed[:, 3], 1)
        np.testing.assert_array_equal(changed[:, 6], [1, -1, 1])

    def test_direction_and_exposure(self):
        x = _case()
        z = audit.decisions(x)
        y = audit.recount(z)
        expected = np.zeros(2)
        for p, q in x["rates"]:
            wins = 0
            for i, j in np.ndindex(5, 5):
                if j < i:
                    wins += (
                        comb(4, i)
                        * p**i
                        * (1 - p) ** (4 - i)
                        * comb(4, j)
                        * q**j
                        * (1 - q) ** (4 - j)
                    )
            expected += (wins * 0.5 + (1 - wins) * (1 - np.array([p, q]))) / 5
        np.testing.assert_allclose(y["expected"][..., 1], np.tile(expected, (2, 1)))
        np.testing.assert_allclose(
            y["direction"], np.tile((expected - expected[::-1]) / 2, (2, 1))
        )
        np.testing.assert_allclose(y["exposure"], expected.mean() - 0.81)
        np.testing.assert_allclose(
            y["direction"] + y["exposure"], y["expected"][..., 1] - 0.81
        )
        np.testing.assert_allclose(y["conflict"][..., 4], 0.5)
        np.testing.assert_allclose(y["expected"][..., 7], y["expected"][:, ::-1, 0])
        audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, direction=-y["direction"]))
        z["opposite"][0, 0, 0, 0, 1, 1] = -1
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)

    def test_inclusive_bars_and_reversed_loss_limit(self):
        p = np.zeros((2, 2, 32, 8, 8), np.int64)
        p[0, 0, ..., 0] = audit._UNIT // 200
        p[1, 0, ..., 0] = audit._UNIT // 50
        p[:, 1, ..., 4] = audit._UNIT // 200
        adjusted, passed = audit._paired(p)
        np.testing.assert_array_equal(adjusted, 28 / 65536)
        np.testing.assert_array_equal(passed[0], [1, 1, 1, 1, 0, 0, 1])
        self.assertTrue(passed[1].all())
        p[1, 1, 0, 0, 4] += 1
        p[0, 0, ..., 0] -= 1
        _, passed = audit._paired(p)
        self.assertFalse(passed[1].any())
        np.testing.assert_array_equal(passed[0], [0, 0, 0, 0, 0, 0, 1])

    def test_paired_styles_and_language_bar(self):
        p = np.zeros((2, 2, 32, 8, 8), np.int64)
        p[0, 0, :, :4, 0] = audit._UNIT
        p[1, 0, :16, :, 0] = audit._UNIT
        p[1, 0, 16:, :, 1:] = audit._UNIT
        adjusted, passed = audit._paired(p)
        np.testing.assert_array_equal(adjusted[1], 1)
        self.assertFalse(passed.any())

    def test_reject_inconsistent_hidden_decisions(self):
        x = _case()
        x["paths"][..., 1, 4] = 0
        with self.assertRaises(ValueError):
            audit.decisions(x)


if __name__ == "__main__":
    unittest.main()
