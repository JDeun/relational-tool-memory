"""Independent selection and decision diagnostics on constructed signed rules."""

import unittest

import numpy as np
from rtm_repair_memomentor_routing import replay, routing


def panel():
    rng = np.random.default_rng(552)
    group, rule = divmod(rng.permutation(128), 8)
    state = np.stack([rng.permutation(8) for _ in range(128)])
    q, m, p = state // 4, (state // 2) % 2, state % 2
    positive = np.stack((q, m, p, m == p), axis=1)
    target = positive[np.arange(128), rule // 2] ^ (rule[:, None] % 2 == 0)
    excluded = rng.integers(8, size=(2, 128))
    reply = target[np.arange(128), excluded]
    keep = np.arange(8) != excluded[..., None]
    scores = np.zeros((2, 128, 2, 8, 3, 8))
    actions = np.broadcast_to(target[None, :, :, None], (2, 128, 8, 34)).astype(bool)
    states = np.stack((state, state))
    for model, i in np.ndindex(2, 128):
        r = rule[i]
        report = reply[model, i]
        row = (excluded[model, i] + 1) % 8
        scores[model, i, report, :, :, r] = 1
        scores[model, i, 1 - report, :, :, r ^ 1] = 2
        # Make the unscored state wrong for all arms.
        scores[model, i, report, excluded[model, i], :, r ^ 1] = 3
        actions[model, i, excluded[model, i]] ^= True
        distributed = group[i] < 8 and r == 0
        concentrated = group[i] == 12
        if (distributed, concentrated)[model]:
            scores[model, i, report, row, 1, r ^ 1] = 2
        if (concentrated, distributed)[model]:
            actions[model, i, row, 1] ^= True
        if r in (0, 1):
            scores[model, i, report, row, 2, r ^ 1] = 2
        if r in (0, 2):
            actions[model, i, row, 2] ^= True
    return (scores, reply, target, keep, actions, group, states), rule


class RoutingTest(unittest.TestCase):
    def test_candidate_order_joint_counts_and_paired_families(self):
        args, rule = panel()
        draws = np.random.default_rng(823004).integers(8, size=(4096, 2, 8))
        clustered = (draws[:, 1] == 4).sum(axis=1) * 8
        ci = np.percentile(clustered / 128, [2.5, 97.5])
        expected = np.array([[[1 / 16, 1 / 16], ci], [ci, [1 / 16, 1 / 16]]])
        for solve in (routing, replay):
            z = solve(*args)
            np.testing.assert_array_equal(z["label"], np.stack((rule, rule)))
            np.testing.assert_array_equal(z["selected"], [[128, 120, 96]] * 2)
            np.testing.assert_array_equal(z["selectedRows"], [[896, 888, 864]] * 2)
            np.testing.assert_array_equal(z["joint"][:, 2], [[80, 16, 16, 16]] * 2)
            np.testing.assert_array_equal(z["joint"].sum(axis=-1), 128)
            np.testing.assert_array_equal(z["delta"], np.full((2, 2), 1 / 16))
            np.testing.assert_array_equal(z["interval"], expected)
            np.testing.assert_array_equal(z["betterSelection"], [True, False])
            np.testing.assert_array_equal(z["betterAction"], [False, True])

    def test_first_tie_and_model_specific_state_codes(self):
        args, rule = panel()
        args[0].fill(0)
        args[6][1] ^= 4
        for solve in (routing, replay):
            z = solve(*args)
            np.testing.assert_array_equal(
                z["label"][1], np.where(rule < 2, rule ^ 1, rule)
            )
            np.testing.assert_array_equal(z["selected"], 16)
            np.testing.assert_array_equal(z["selectedRows"], 112)

    def test_withheld_target_and_nonchosen_report_are_ignored(self):
        args, _ = panel()
        scores, reply, target, keep, actions, _, _ = args
        keep[1] = keep[0]
        expected = routing(*args)
        target[~keep[0]] ^= 1
        scores[np.arange(2)[:, None], np.arange(128), 1 - reply] = 100
        actions[~keep] ^= True
        for solve in (routing, replay):
            z = solve(*args)
            for key, value in expected.items():
                np.testing.assert_array_equal(z[key], value)

    def test_invalid_target_and_state_coverage(self):
        args, _ = panel()
        for solve in (routing, replay):
            target = args[2].copy()
            target[0] = 0
            with self.assertRaisesRegex(ValueError, "rule"):
                solve(*args[:2], target, *args[3:])
            states = args[-1].copy()
            states[0, 0, 0] = states[0, 0, 1]
            with self.assertRaisesRegex(ValueError, "state"):
                solve(*args[:-1], states)
