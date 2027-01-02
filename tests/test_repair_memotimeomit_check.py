"""Synthetic corruption masks with known joint outcomes and competing controls."""

import unittest

import numpy as np
from rtm_repair_memotimeomit_check import check


def fixture():
    rng = np.random.default_rng(4302)
    group = rng.permutation(128) // 8
    target = rng.integers(2, size=(128, 8))
    reply = rng.integers(2, size=(256, 128))
    probe = rng.integers(8, size=(256, 128))
    keep = np.arange(8) != probe[:, :, None]
    degree = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    wins = rng.random((256, 128, 4)) < (0.42 + 0.04 * (group[None, :, None] % 8))

    # Set up several contrasts where the criteria succeed or fail separately.
    wins[degree == 0] = [1, 1, 1, 1]
    wins[degree == 2] = [1, 0, 0, 1]
    wins[degree == 3] = [0, 0, 0, 1]
    wins[degree == 4] = [1, 0, 0, 1]
    wins[degree == 4, :, 0] = group % 2 == 0
    wins[degree == 8] = [0, 0, 0, 0]
    wins[255, 0, 0] = True

    # The observed row is always wrong, and a loss has just one additional
    # wrong row. The unobserved reply branch has the opposite success pattern.
    actions = np.empty((256, 128, 2, 8, 4), bool)
    extra = np.arange(8) == ((probe + 1) % 8)[:, :, None]
    for r in (0, 1):
        fail = wins ^ (reply[:, :, None] == r)
        actions[:, :, r] = (
            target[None, :, :, None].astype(bool)
            ^ ~keep[:, :, :, None]
            ^ (extra[:, :, :, None] & fail[:, :, None, :])
        )

    # Compute a reference by explicitly gathering the eight sampled families.
    family_wins = np.empty((9, 8, 4), int)
    totals = 128 * np.array([1, 8, 28, 56, 70, 56, 28, 8, 1])
    for k in range(9):
        by_request = wins[degree == k].sum(axis=0)
        for family in range(8):
            family_wins[k, family] = by_request[group % 8 == family].sum(axis=0)
    draws = np.random.default_rng(832304).integers(8, size=(4096, 8))
    counts = family_wins.sum(axis=1)
    sample = family_wins[:, draws].sum(axis=2)
    rates = np.concatenate((counts[:, None], sample), axis=1) / totals[:, None, None]
    a, b, c, d = np.moveaxis(rates, 2, 0)
    contrasts = np.stack((a - b, a - c, d - b, d - c, d - a), axis=-1)
    delta = contrasts[:, 0]
    ci = np.quantile(contrasts[:, 1:], (0.025, 0.975), axis=1).transpose(1, 2, 0)
    passed = np.empty((9, 2), bool)
    for k in range(9):
        for j, columns in enumerate(((0, 1), (2, 3, 4))):
            passed[k, j] = all(delta[k, i] >= 0.01 and ci[k, i, 0] > 0 for i in columns)
    z = {
        "counts": counts,
        "totals": totals,
        "delta": delta,
        "interval": ci,
        "passed": passed,
    }
    return actions, reply, keep, target, group, z


class TestTimeOmitCheck(unittest.TestCase):
    def test_all_degrees_and_selection_gates(self):
        args = fixture()
        result = check(*args)
        self.assertEqual(set(result), set(args[-1]))
        np.testing.assert_array_equal(result["counts"][0], [128] * 4)
        np.testing.assert_array_equal(result["counts"][8], [1, 0, 0, 0])
        np.testing.assert_array_equal(
            result["passed"][[0, 2, 3, 4, 8]],
            [
                [False, False],
                [True, False],
                [False, True],
                [True, True],
                [False, False],
            ],
        )
        self.assertEqual(result["totals"].sum(), 128 * 256)

    def test_unselected_reply_and_omitted_row_do_not_count(self):
        actions, reply, keep, target, group, z = fixture()
        i, j = np.indices(reply.shape)
        actions[i, j, 1 - reply] ^= True
        actions[i, j, reply, (~keep).argmax(axis=-1)] ^= True
        check(actions, reply, keep, target.astype(bool), group, z)
        actions[0, 0, reply[0, 0], keep[0, 0].argmax(), 0] ^= True
        with self.assertRaises(AssertionError):
            check(actions, reply, keep, target, group, z)

    def test_detect_each_stored_metric(self):
        args = fixture()
        for key, value in args[-1].items():
            bad = value.copy()
            if key == "passed":
                bad.flat[-1] ^= True
            else:
                bad.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:-1], dict(args[-1], **{key: bad}))

    def test_bad_inputs(self):
        args = fixture()
        for i, bad in (
            (0, args[0][:254]),
            (1, args[1] + 1),
            (2, np.ones_like(args[2])),
            (3, args[3] - 1),
            (4, args[4] % 8),
            (4, args[4].astype(float)),
        ):
            trial = list(args)
            trial[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(*trial)
