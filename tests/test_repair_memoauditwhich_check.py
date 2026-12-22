"""Synthetic policy crossings with exact mixture rates and resampled winners."""

import unittest

import numpy as np
from rtm_repair_memoauditwhich_check import check


def _fixture():
    rng = np.random.default_rng(893)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    wins = np.zeros((2, 2, 128, 3, 26), dtype=bool)
    wins[:, 0, :, 0, 0] = member < 6
    wins[:, 1, :, 0, 0] = member < 7
    for memory in (0, 1):
        wins[memory, :, :, 1, 0] = member < (3 if memory else 7)
        wins[memory, :, :, 2, 0] = member < (7 if memory else 3)
    # The disabled writer is perfect but must never be a direct opponent.
    wins[..., 1] = True
    # Model zero has different direct winners in even and odd families.
    wins[:, 0, :, 0, 2] = (group % 2 == 0) & (member < 6)
    wins[:, 0, :, 2, 25] = (group % 2 == 1) & (member < 6)
    # Model one has perfect direct readers in disjoint corruption regimes.
    # Choosing the better one before mixing would give a spurious 100%.
    wins[0, 1, :, 1, 8] = True
    wins[1, 1, :, 2, 10] = True
    actions = np.broadcast_to(
        target[None, None, :, :, None, None], (2, 2, 128, 8, 3, 26)
    ).astype(bool)
    for j, i in np.ndindex(2, 128):
        actions[:, j, i, keep[j, i].argmax()] ^= ~wins[:, j, i]

    counts = np.zeros((2, 2, 3, 26), dtype=np.int64)
    counts[:, :, 0, 0] = [96, 112]
    counts[0, :, 1:, 0] = [112, 48]
    counts[1, :, 1:, 0] = [48, 112]
    counts[..., 1] = 128
    counts[:, 0, 0, 2] = counts[:, 0, 2, 25] = 48
    counts[0, 1, 1, 8] = counts[1, 1, 2, 10] = 128

    rate = np.stack(
        [((1 - p) * counts[0] + p * counts[1]) / 128 for p in (0.1, 0.5, 0.9)]
    )
    delta = (
        np.array(
            [
                [[-0.6, 2.6, 3], [0.4, 3.6, -0.2]],
                [[1, 1, 3], [2, 2, 3]],
                [[2.6, -0.6, 3], [3.6, 0.4, -0.2]],
            ]
        )
        / 8
    )
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(826604).integers(8, size=(4096, 2, 8))
    odd = (draw % 2).sum(axis=(1, 2))
    interval[:, 0, 2] = np.quantile(6 * np.minimum(odd, 16 - odd) / 128, [0.025, 0.975])
    z = {
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": np.array([[False, True], [True, True], [False, True]]),
        "internal": np.array([[False, False], [True, True], [False, False]]),
    }
    return actions, target, keep, group, z


class AuditWhichCheckTest(unittest.TestCase):
    def test_paired_averaging_reselection_and_exclusion(self):
        args = _fixture()
        actual = check(*args)
        self.assertEqual(set(actual), set(args[-1]))
        self.assertGreater(actual["delta"][1, 1, 2], 0)
        self.assertLess(actual["interval"][1, 0, 2, 0], actual["delta"][1, 0, 2])
        args[0][...] ^= (~args[2])[None, ..., None, None]
        check(*args)

    def test_zero_lower_bound_prevents_usefulness_and_internal(self):
        actions, target, keep, group, z = _fixture()
        # A gain in only two families disappears when neither is sampled.
        for i, family in enumerate(group):
            actions[:, 0, i, :, 1, 0] = actions[:, 0, i, :, 0, 0]
            if family < 2 and (actions[0, 0, i, :, 0, 0] == target[i]).all():
                actions[:, 0, i, keep[0, i].argmax(), 1, 0] ^= True
        # All six successes in each of two families were removed.
        z["counts"][:, 0, 1, 0] = 84
        z["rate"][:, 0, 1, 0] = 84 / 128
        z["delta"][:, 0, 0] = 12 / 128
        draws = np.random.default_rng(826604).integers(8, size=(4096, 2, 8))
        z["interval"][:, 0, 0] = np.quantile(
            (draws[:, 0] < 2).sum(1) * 6 / 128, [0.025, 0.975]
        )
        z["useful"][:, 0] = z["internal"][:, 0] = False
        out = check(actions, target, keep, group, z)
        np.testing.assert_array_equal(out["interval"][:, 0, 0, 0], 0)

    def test_bad_claims_and_bad_inputs(self):
        args = _fixture()
        for key, expected in args[-1].items():
            wrong = expected.copy()
            if wrong.dtype.kind == "b":
                wrong.flat[0] = not wrong.flat[0]
            else:
                wrong.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:-1], {**args[-1], key: wrong})
        for i, invalid in enumerate(
            (args[0][..., :-1], args[1] + 2, np.ones_like(args[2]), args[3] % 15)
        ):
            broken = list(args)
            broken[i] = invalid
            with self.subTest(index=i), self.assertRaises(ValueError):
                check(*broken)
