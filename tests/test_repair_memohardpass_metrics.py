"""Controlled whole-wording scores and independent reproduction of R8264."""

import unittest

import numpy as np
from rtm_repair_memohardpass_check import check
from rtm_repair_memohardpass_metrics import metrics


def _fixture():
    rng = np.random.default_rng(785)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = rng.integers(8, size=(2, 128, 1)) != np.arange(8)
    perfect = np.zeros((2, 2, 128, 28), dtype=bool)
    perfect[..., 0] = member < 6
    perfect[..., 1] = member < 5
    perfect[1, :, :, 1] = member < 6
    perfect[..., 2] = member < 4
    perfect[:, 0, :, 3] = member < 6
    perfect[:, 1, :, 3] = member < 5
    # Two rival direct readers win in different families. Nearest (5) is
    # deliberately unrelated to the selected candidate's direct output (3).
    perfect[..., 4] = (group % 2 == 0) & (member < 6)
    perfect[..., 27] = (group % 2 == 1) & (member < 6)
    perfect[..., 5] = member == 7
    actions = np.broadcast_to(
        target[None, None, :, :, None], (2, 2, 128, 8, 28)
    ).astype(bool)
    for m, i in np.ndindex(2, 128):
        actions[:, m, i, keep[m, i].argmax()] ^= ~perfect[:, m, i]
    return actions, target, keep, group


class HardPassMetricsTest(unittest.TestCase):
    def test_independent_criteria_and_paired_reselection(self):
        args = _fixture()
        result = metrics(*args)
        check(*args, result)
        self.assertEqual(result["counts"].shape, (2, 2, 28))
        self.assertEqual(result["interval"].shape, (2, 2, 4, 2))
        np.testing.assert_array_equal(result["rows"], result["counts"] + 768)
        np.testing.assert_array_equal(result["disagreed"], [[0, 16], [0, 16]])
        np.testing.assert_array_equal(
            result["improved"], [[True, True], [False, False]]
        )
        np.testing.assert_array_equal(
            result["faithful"], [[True, False], [True, False]]
        )
        np.testing.assert_array_equal(
            result["internal"], [[False, True], [False, True]]
        )
        count_gaps = np.array(
            [[[16, 32, 0, 48], [16, 32, 16, 48]], [[0, 32, 0, 48], [0, 32, 16, 48]]]
        )
        np.testing.assert_array_equal(result["delta"], count_gaps / 128)
        draw = np.random.default_rng(826304).integers(8, size=(4096, 2, 8))
        odd = (draw % 2).sum(axis=(1, 2))
        gain = 6 * np.minimum(odd, 16 - odd)
        expected = np.repeat(result["delta"][..., None], 2, axis=-1)
        expected[..., 3, :] = np.quantile(gain / 128, (0.025, 0.975))
        np.testing.assert_array_equal(result["interval"], expected)
        args[0][..., 0] ^= ~args[2][None]
        check(*args, result)

    def test_fidelity_tolerates_eight_rows_and_one_net_loss(self):
        actions, target, keep, group = _fixture()
        actions[..., :4] = target[None, None, :, :, None]
        # The first failed sentence contributes seven differing actions.
        # Another sentence fails for both readers, on overlapping subsets.
        for s, m in np.ndindex(2, 2):
            actions[s, m, 0, keep[m, 0], 0] ^= True
            kept = np.flatnonzero(keep[m, 1])
            actions[s, m, 1, kept[: 2 + m], 0] ^= True
            actions[s, m, 1, kept[0], 3] ^= True
            if s:
                actions[s, m, 2, keep[m, 2].argmax(), 0] ^= True
                actions[s, m, 0, keep[m, 0].argmax(), 0] ^= True
        z = metrics(actions, target, keep, group)
        check(actions, target, keep, group, z)
        np.testing.assert_array_equal(z["disagreed"], [[8, 9], [8, 9]])
        np.testing.assert_array_equal(z["delta"][..., 2] * 128, [[-1, -1], [-2, -2]])
        np.testing.assert_array_equal(z["faithful"], [[True, False], [False, False]])

    def test_positive_margin_not_enough_when_lower_endpoint_zero(self):
        actions, target, keep, group = _fixture()
        # Only two families have a lead over the adaptive reader.
        subset = group >= 2
        actions[0, :, subset, :, 1] = actions[0, :, subset, :, 0]
        z = metrics(actions, target, keep, group)
        check(actions, target, keep, group, z)
        np.testing.assert_array_equal(z["delta"][0, :, 0], 2 / 128)
        np.testing.assert_array_equal(z["interval"][0, :, 0, 0], 0)
        self.assertFalse(z["improved"][0].any())

    def test_invalid_inputs_and_corrupt_report(self):
        args = _fixture()
        original = metrics(*args)
        for key, expected in original.items():
            altered = expected.copy()
            if altered.dtype.kind == "b":
                altered.flat[-1] = not altered.flat[-1]
            else:
                altered.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args, {**original, key: altered})
        for i, invalid in enumerate(
            (args[0].astype(int), args[1] + 2, np.ones_like(args[2]), args[3] % 15)
        ):
            changed = list(args)
            changed[i] = invalid
            with self.subTest(index=i):
                with self.assertRaises(ValueError):
                    metrics(*changed)
                with self.assertRaises(ValueError):
                    check(*changed, original)
