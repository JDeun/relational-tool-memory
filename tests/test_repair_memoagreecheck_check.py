"""R8208 synthetic agreement, preservation and selection checks."""

import unittest

import numpy as np
from rtm_repair_memoagreecheck_check import check


def fixture():
    rng = np.random.default_rng(428)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    omitted = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != omitted[..., None]
    per_family = np.zeros(34, int)
    per_family[:9] = [6, 2, 4, 5, 5, 6, 5, 5, 3]
    per_family[33] = 4
    wins = np.tile(member[:, None] < per_family, (2, 1, 1))
    # Same total for both nearest-first controls, but the second backbone
    # loses one of their previously correct sentences per family.
    wins[1, :, 7] = (member < 4) | (member == 6)
    wins[:, :, 9] = (group % 2 == 0) & (member < 4)
    wins[:, :, 32] = (group % 2 == 1) & (member < 4)
    wins[:, :, 10] = member == 6
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 34)).copy()
    for m, i in np.ndindex(2, 128):
        row = (omitted[m, i] + 1) % 8
        actions[m, i, row] ^= ~wins[m, i]
        if member[i] == 7:
            # Both readers fail here, but on two distinct states.
            actions[m, i, [row, (row + 1) % 8], 10] ^= 1
    actions[..., 0][~keep] ^= 1
    counts = np.tile(16 * per_family, (2, 1))
    counts[:, [9, 10, 32]] = [32, 16, 32]
    delta = np.tile(np.array([1, 1, 2, 4, 2, 3, 4]) / 8, (2, 1))
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(820304).integers(8, size=(4096, 2, 8))
    odd = (draw % 2).mean(axis=(1, 2))
    strongest = 0.5 * np.maximum(odd, 1 - odd)
    interval[:, -1] = np.quantile(0.75 - strongest, [0.025, 0.975])
    score = {
        "counts": counts,
        "rows": 768 + counts,
        "rescued": np.array([16, 32]),
        "lost": np.array([0, 16]),
        "disagreed": np.array([144, 144]),
        "fixedDirect": np.array([96, 96]),
        "harmedDirect": np.array([16, 16]),
        "delta": delta,
        "interval": interval,
        "improved": np.array([True, False]),
        "repair": np.array([True, True]),
        "internal": np.array([True, False]),
        "extra": 0,
    }
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool), score


class TestAgreementCheck(unittest.TestCase):
    def test_zero_loss_and_disagreement_unit(self):
        args = fixture()
        result = check(*args)
        self.assertEqual(set(result), set(args[-1]) - {"extra"})
        self.assertGreater(
            result["disagreed"][0], result["fixedDirect"][0] + result["harmedDirect"][0]
        )
        np.testing.assert_array_equal(result["delta"][0], result["delta"][1])
        np.testing.assert_array_equal(result["improved"], [True, False])
        args[0][~args[2]] ^= 1
        check(*args)

    def test_agreeing_direct_cannot_be_beaten(self):
        args = fixture()
        actions, score = args[0], args[-1]
        actions[..., 10] = actions[..., 0]
        for key in ("counts", "rows"):
            score[key][:, 10] = score[key][:, 0]
        for key in ("disagreed", "fixedDirect", "harmedDirect"):
            score[key][:] = 0
        score["delta"][:, -1] = score["interval"][:, -1] = 0
        score["internal"][:] = False
        result = check(*args)
        self.assertTrue(result["improved"][0])
        self.assertFalse(result["internal"].any())

    def test_restoration_is_required_for_repair(self):
        args = fixture()
        args[4][0] = args[5][1] = False
        args[-1]["repair"][:] = False
        args[-1]["internal"][:] = False
        self.assertTrue(check(*args)["improved"][0])

    def test_bad_claims(self):
        args = fixture()
        for key in args[-1].keys() - {"extra"}:
            wrong = args[-1][key].copy()
            if wrong.dtype.kind == "b":
                wrong.flat[-1] = not wrong.flat[-1]
            else:
                wrong.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:-1], {**args[-1], key: wrong})

    def test_one_omitted_state_per_model(self):
        args = fixture()
        args[2][0, 6] = True
        with self.assertRaises(ValueError):
            check(*args)
