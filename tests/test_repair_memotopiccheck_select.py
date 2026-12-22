"""R8095 selection guards on synthetic predictions, with no execution labels."""

import unittest

import numpy as np
from rtm_repair_memotopiccheck_select import select


def captures():
    def actions(arms, offset):
        model, row, arm = np.indices((2, 256, arms))
        return np.stack(
            (
                (row + arm + model + offset) % 2,
                1 + (row + 3 * arm + model + offset) % 8,
            ),
            axis=-1,
        )

    pred = actions(8, 0)
    lane = np.zeros((2, 256, 8, 2), dtype=np.float32)
    amount = np.zeros((2, 256, 8, 8), dtype=np.float32)
    np.put_along_axis(lane, pred[..., :1], np.log(3), axis=-1)
    np.put_along_axis(amount, pred[..., 1:] - 1, np.log(7), axis=-1)
    y = {
        "pred": pred,
        "direct": actions(9, 3),
        "laneLogits": lane,
        "amountLogits": amount,
        "sim": np.zeros((2, 512, 2, 6), dtype=np.float32),
    }
    h = {"margin": np.ones((2, 256, 3)), "action": actions(3, 5)}
    return y, h


class Selection(unittest.TestCase):
    def test_action_order_and_common_tie_priority(self):
        y, h = captures()
        # Use identical denominators at any chosen index for exact ties.
        y["laneLogits"].fill(0)
        y["amountLogits"].fill(0)
        z = select(y, h)
        self.assertEqual(set(z), {"action", "confidence", "selected"})
        self.assertEqual(z["action"].shape, (2, 32, 4, 15, 2))
        self.assertEqual(z["action"].dtype.kind, "i")
        self.assertEqual(z["confidence"].shape, (2, 32, 6))
        self.assertEqual(z["confidence"].dtype, np.float64)
        self.assertEqual(z["selected"].shape, (2, 32, 7))
        self.assertEqual(z["selected"].dtype, np.bool_)
        for pair in range(32):
            rows = slice(8 * pair + 4, 8 * pair + 8)
            for i, j in enumerate((0, 2, 1)):
                np.testing.assert_array_equal(
                    z["action"][:, pair, :, i], y["pred"][:, rows, j]
                )
            np.testing.assert_array_equal(
                z["action"][:, pair, :, 3:12], y["direct"][:, rows]
            )
            np.testing.assert_array_equal(
                z["action"][:, pair, :, 12:], h["action"][:, rows]
            )
        choose = np.zeros(32, bool)
        choose[np.random.default_rng(809501).permutation(32)[:8]] = True
        np.testing.assert_array_equal(
            z["selected"], np.broadcast_to(choose[None, :, None], (2, 32, 7))
        )
        np.testing.assert_array_equal(z["confidence"][..., :2], 1 / 16)

    def test_joint_probabilities_and_per_signal_worst_row(self):
        y, h = captures()
        # The weakest two fields on different rows must not be multiplied.
        y["laneLogits"][0, 4, 0] = 0
        y["amountLogits"][0, 5, 0] = 0
        y["laneLogits"][0, 6, 2] = 0
        y["amountLogits"][0, 6, 2] = 0
        for name in ("laneLogits", "amountLogits"):
            y[name][1, 4:8, 0] *= 10000
        h["margin"][0, 4:8] = [[1, -0.4, 1], [0.8, 1, 1], [1, 1, -0.2], [1, -0.7, 0.9]]
        y["sim"][0, 260:264, 0] = 1
        y["sim"][0, 262, 0] = [1, 1, 1, -1, 0, 0]
        z = select(y, h)
        np.testing.assert_allclose(
            z["confidence"][0, 0],
            [0.75 / 8, 1 / 16, 0.4, 0.2, 0.8, 1 / 3],
            atol=1e-8,
            rtol=0,
        )
        self.assertEqual(z["confidence"][1, 0, 0], 1)
        np.testing.assert_allclose(z["confidence"][1, 0, 1], 0.375, atol=1e-8, rtol=0)

    def test_lowest_eight_and_partial_ties(self):
        y, h = captures()
        priority = np.random.default_rng(809501).permutation(32)
        for group in range(32):
            row = 8 * group + 4 + group % 4
            h["margin"][0, row] = [group % 3, group / 32, (32 - group) / 32]
            h["margin"][1, row] = [-group / 32, 1, 1]
            y["sim"][0, 256 + row, 0, : group % 7] = 1
        z = select(y, h)
        np.testing.assert_array_equal(z["selected"].sum(1), 8)
        np.testing.assert_array_equal(
            np.flatnonzero(z["selected"][0, :, 2]), np.arange(8)
        )
        np.testing.assert_array_equal(
            np.flatnonzero(z["selected"][0, :, 3]), np.arange(24, 32)
        )
        np.testing.assert_array_equal(
            np.flatnonzero(z["selected"][1, :, 4]), np.arange(8)
        )
        # Four strict winners plus the four earliest tied pairs.
        h["margin"][0, :, 0] = 1
        h["margin"][0, np.arange(4) * 8 + 7, 0] = 0
        tied = select(y, h)["selected"][0, :, 4]
        expected = np.r_[np.arange(4), priority[priority >= 4][:4]]
        np.testing.assert_array_equal(np.flatnonzero(tied), np.sort(expected))

    def test_no_clear_or_north_influence(self):
        y, h = captures()
        baseline = select(y, h)
        clear = np.arange(256) % 8 < 4
        y["sim"][:, :256] = 0.5
        y["sim"][:, 256:][:, clear] = 0.3
        y["laneLogits"][:, clear] = 0
        y["amountLogits"][:, clear] = 0
        y["pred"][:, clear] = [0, 1]
        h["margin"][:, clear] = 0
        h["action"][:, clear] = [1, 8]
        for k, v in select(y, h).items():
            np.testing.assert_array_equal(v, baseline[k])

    def test_bad_captures(self):
        for field in (
            "pred",
            "direct",
            "sim",
            "laneLogits",
            "amountLogits",
            "margin",
            "action",
        ):
            y, h = captures()
            source = y if field in y else h
            source[field] = source[field][:, :-1]
            with self.subTest(field=field), self.assertRaises(ValueError):
                select(y, h)
        for field in ("pred", "margin"):
            y, h = captures()
            if field == "pred":
                y[field][1, 255, 0, 1] = 0
            else:
                h[field][1, 255, 0] = np.nan
            with self.assertRaises(ValueError):
                select(y, h)
