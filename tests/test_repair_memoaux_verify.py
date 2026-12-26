"""Synthetic R7646 parity and calibrated-side controls."""

import unittest

import numpy as np
import rtm_repair_memoaux_verify as audit
from test_repair_memojoin_verify import _fixture as join_fixture


def _fixture():
    d, base = join_fixture()
    data = {k: np.concatenate([f, f]) for k, f in d.items()}
    rows = np.array(list(np.ndindex(64, 2, 2, 2, 2)))
    raw = []
    for r in base:
        off = np.tile(r["off"], (2, 1))
        logits = np.tile(r["logits"], (1, 1, 2, 1))
        # With no auxiliary loss the synthetic joint change is reversed.
        noaux = logits[:, 3:4]
        side = np.empty((4, 2, 1024, 2))
        for world, (a, b) in enumerate(np.ndindex(2, 2)):
            first = 1 - 2 * (rows[:, 2:4] ^ np.array([a, b]))
            side[world, 0] = np.log(3) * first
            side[world, 1] = -side[world, 0]
        raw.append(
            {
                "logits": np.concatenate([logits, noaux], 1),
                "off": off,
                "sideLogit": side,
            }
        )
    return data, raw


class MemoAuxVerify(unittest.TestCase):
    def test_parity_and_probability_controls(self):
        d, raw = _fixture()
        vote, acc, brier = audit.decisions(d, raw)
        y = dict(audit.recount(vote), sideAccuracy=acc, brier=brier)
        np.testing.assert_array_equal(
            y["expected"],
            [[1, 0, 0.5, 0, 1, 1, 0, 1, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]] * 2,
        )
        np.testing.assert_array_equal(acc, [[1, 0]] * 2)
        np.testing.assert_allclose(brier, [[1 / 16, 9 / 16]] * 2, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(vote[..., 7], vote[..., 0])
        z = {"vote": vote}
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, brier=brier[:, ::-1]))
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": -vote}, y)

    def test_mean_of_products_and_tied_sides(self):
        logits = np.zeros((4, 2, 1024, 2))
        product, accuracy, brier = audit._side(logits)
        np.testing.assert_array_equal(product, 0)
        np.testing.assert_array_equal(accuracy, 0.5)
        np.testing.assert_array_equal(brier, 0.25)
        # The product of the means is positive, the mean of products negative.
        logits[0, 0, :2] = 2 * np.arctanh([[0.8, 0.1], [-0.5, 0.7]])
        product, _, _ = audit._side(logits)
        self.assertAlmostEqual(product[0, 0], (0.8 * 0.1 - 0.5 * 0.7) / 2)
        self.assertLess(product[0, 0], 0)
        logits.fill(1e-12)
        logits[0, 1, 0, 0] = 1.01e-12
        _, accuracy, _ = audit._side(logits)
        self.assertEqual(accuracy[0], 0.5)
        self.assertEqual(accuracy[1], 0.5 + 0.5 / (4 * 1024 * 2))

    def test_extreme_logits_and_both_signs_reversed(self):
        d, raw = _fixture()
        raw[0]["sideLogit"][:, 0] *= -10000
        with np.errstate(over="raise"):
            vote, acc, brier = audit.decisions(d, raw)
        self.assertEqual(acc[0, 0], 0)
        self.assertEqual(brier[0, 0], 1)
        np.testing.assert_array_equal(vote[0, ..., 7], vote[1, ..., 7])

    def test_family_and_language_at_final_item(self):
        d, raw = _fixture()
        # Only the very last display changes for the raw bilinear control.
        raw[1]["logits"][3, 4, -1, 1] -= 2
        v, _, _ = audit.decisions(d, raw)
        y = audit.recount(v)
        self.assertEqual(y["groups"][1, 15, 4], 1 - 1 / 128)
        self.assertEqual(y["language"][1, 1, 4], 1 - 1 / 1024)
        self.assertEqual(y["expected"][1, 4], 1 - 1 / 2048)
        self.assertEqual(y["expected"][0, 4], 1)

    def test_opposite_rule_independence(self):
        for key, idx in (
            ("logits", (1, 1, 1, slice(None))),
            ("logits", (2, 2, 0, slice(None))),
            ("sideLogit", (2, 1, 0, 1)),
            ("sideLogit", (1, 0, 0, 0)),
        ):
            d, raw = _fixture()
            raw[0][key][idx] += 1
            with self.assertRaises(AssertionError):
                audit.decisions(d, raw)

    def test_invalid_and_leaking_controls(self):
        d, raw = _fixture()
        raw[0]["sideLogit"][1, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        bad = np.zeros((2, 64, 8, 4, 17), np.int8)
        bad[1, 23, 4, 3, 11] = 1
        with self.assertRaises(ValueError):
            audit.recount(bad)


if __name__ == "__main__":
    unittest.main()
