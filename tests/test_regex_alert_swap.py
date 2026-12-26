import unittest

import numpy as np
import rtm_regex_alert_swap as m


class TestAlertSwap(unittest.TestCase):
    def test_interaction_is_split_equally(self):
        cost = np.array([[[0.02], [0.06]], [[0.07], [0.09]]])
        np.testing.assert_allclose(
            m.split(cost)[:, 0], [0.04, 0.03], atol=1e-12, rtol=0
        )
        with self.assertRaises(ValueError):
            m.split(cost[:1])

    def test_mixed_arms_from_locked_cost_table(self):
        with (
            np.load(m.DEST.with_suffix(".npz")) as v,
            np.load(m.s.DEST.with_suffix(".npz")) as base,
        ):
            for i, j in np.ndindex(2, 2):
                action = v["actions"][:, :, i]
                rows = base["loss"][:, :, m.ARMS[j]]
                oracle = np.zeros_like(action, dtype=float)
                for k in range(3):
                    cond = action == k
                    oracle[cond] = rows[:, :, k + 1][cond]
                np.testing.assert_allclose(
                    v["loss"][:, :, i, j], oracle, atol=1e-12, rtol=0
                )
            np.testing.assert_array_equal(
                v["different"].sum(-1), [[63, 38, 82], [93, 45, 69]]
            )
            net = base["loss"][:, :, 7, 0] - base["loss"][:, :, 0, 0]
            np.testing.assert_allclose(
                v["contribution"].sum(-2), net, atol=1e-12, rtol=0
            )
