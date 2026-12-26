"""Known joint action laws and strict site isolation for the direct baseline."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memoquotaact_direct import ceiling, predict


def synthetic():
    rows = []
    for site, transport, lane, reliability, old, mode in product(
        ("north", "south"),
        ("openapi", "mcp"),
        ("amber", "slate"),
        range(2),
        range(2),
        range(4),
    ):
        current, probe = divmod(mode, 2)
        rows.append(
            {
                "site": site,
                "transport": transport,
                "preferred": lane,
                "reliability": reliability,
                "past": bool(old),
                "current": bool(current),
                "probe": bool(probe),
                "weight": 1 / 64,
                "target": (
                    (lane == "slate") ^ (1 - probe),
                    1 + 4 * old + 2 * current + reliability,
                ),
            }
        )
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


class Guard:
    """Allow a single site's labels and mass to be read, rejecting all other slices."""

    def __init__(self, column, mask):
        self.column = column
        self.mask = mask

    def __getitem__(self, rows):
        np.testing.assert_array_equal(rows, self.mask)
        return self.column[rows]


class Direct(unittest.TestCase):
    def test_uniform_ties_and_relative_order(self):
        d = synthetic()
        predictions = predict(d)
        self.assertEqual(predictions.shape, (64, 5, 2))
        self.assertEqual(predictions.dtype.kind, "i")
        for i, row in enumerate(predictions, 64):
            lane = int(d["preferred"][i] == "slate")
            quantity = 1 + 2 * int(d["current"][i])
            exact, amount = d["target"][i]
            np.testing.assert_array_equal(
                row,
                [
                    [exact, amount],
                    [lane, amount],
                    [exact, quantity],
                    [exact, amount - d["reliability"][i]],
                    [lane, quantity],
                ],
            )
        np.testing.assert_array_equal(ceiling(d), [1, 1 / 2, 1 / 4, 1 / 2, 1 / 8])

    def test_joint_mode_and_lane_before_amount_tie(self):
        d = synthetic()
        d["probe"][:] = d["past"][:] = d["current"][:] = False
        d["reliability"][:] = 0
        preferred = (d["preferred"] == "slate").astype(int)
        # Tie: the preferred lane at eight beats the other lane at one.
        d["target"][:32, 0], d["target"][:32, 1] = preferred[:32], 8
        d["target"][32:64, 0], d["target"][32:64, 1] = 1 - preferred[32:64], 1
        out = predict(d)
        self.assertTrue((out[..., 0] == preferred[64:, None]).all())
        self.assertTrue((out[..., 1] == 8).all())
        # The preferred lane has higher total mass but no single winning amount.
        d["target"][20:40, 0], d["target"][20:40, 1] = preferred[20:40], 7
        out = predict(d)
        self.assertTrue((out[..., 0] == 1 - preferred[64:, None]).all())
        self.assertTrue((out[..., 1] == 1).all())

    def test_weighted_prediction_and_separate_oracle(self):
        d = synthetic()
        # North favors old=1, probe=0, reliability=1. South favors their
        # opposites. No row counts change, only their probabilities.
        for field, favored in (("past", 1), ("probe", 0), ("reliability", 1)):
            match = (d[field] == favored) == (d["site"] == "north")
            d["weight"] *= np.where(match, 1.5, 0.5)
        out = predict(d)
        preferred = (d["preferred"][64:] == "slate").astype(int)
        np.testing.assert_array_equal(out[:, 1, 0], 1 - preferred)
        np.testing.assert_array_equal(out[:, 4, 0], 1 - preferred)
        np.testing.assert_array_equal(out[:, 4, 1], 6 + 2 * d["current"][64:])
        correct = (out == d["target"][64:, None, :]).all(axis=-1)
        actual = d["weight"][64:] @ correct
        np.testing.assert_array_equal(actual, [1, 1 / 4, 1 / 16, 1 / 4, 1 / 64])
        np.testing.assert_array_equal(ceiling(d), [1, 3 / 4, 9 / 16, 3 / 4, 27 / 64])

    def test_no_leakage_or_private_fields(self):
        d = synthetic()
        index = np.random.default_rng(5).permutation(128)
        shuffled = {k: v[index] for k, v in d.items() if k != "transport"}
        south = shuffled["site"] == "south"
        for fn, mask, expected in (
            (predict, ~south, predict(d)[index[south] - 64]),
            (ceiling, south, ceiling(d)),
        ):
            guarded = dict(shuffled)
            for name in ("target", "weight"):
                guarded[name] = Guard(shuffled[name], mask)
            np.testing.assert_array_equal(fn(guarded), expected)

    def test_missing_support_and_invalid_training_data(self):
        d = synthetic()
        d["probe"][:64] = False
        with self.assertRaises(ValueError):
            predict(d)
        d = synthetic()
        d["weight"][:64] = np.where(d["probe"][:64], 1 / 32, 0)
        with self.assertRaises(ValueError):
            predict(d)
        for field, bad in (
            ("weight", -0.01),
            ("weight", np.nan),
            ("weight", 0.5),
            ("target", [2, 1]),
            ("target", [1, 0]),
            ("reliability", 2),
        ):
            d = synthetic()
            d[field][0] = bad
            with self.assertRaises(ValueError):
                predict(d)


if __name__ == "__main__":
    unittest.main()
