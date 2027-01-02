"""Synthetic checks of presentation order, selection, paired intervals and gates."""

import unittest

import numpy as np
import rtm_repair_memotopicfresh_verify as replay


def fixture():
    rows = np.arange(256, 512).reshape(32, 8)[:, 4:].copy()
    rows[1::2] ^= 2
    target = np.zeros((512, 2), int)
    target[rows, 1] = [6, 7, 6, 7]
    allowed = np.zeros((512, 2, 8), bool)
    allowed[rows, 0, 6] = target[rows, 1] == 7
    d = {"rows": rows.ravel(), "target": target, "allowed": allowed}
    score = np.zeros((2, 32, 4, 16))
    score[0, :, :, 0] = [3, -1, -1, 3]
    score[1, :, :, 0] = [1, -1, 1, -1]
    contrast = np.zeros((2, 32, 16))
    contrast[1, :, 0] = 4
    amount = np.full((2, 32, 4, 16, 3), 6)
    amount[:, :, 1::2, :, 2] = 7
    amount[0, :, :, 0, 0] = [7, 6, 6, 7]
    amount[0, :, :, 0, 1] = 7
    amount[1, :, :, 0, :] = np.array([7, 6, 7, 6])[:, None]
    selected = np.zeros((2, 32, 16), bool)
    selected[:, np.random.default_rng(809803).permutation(32)[:8]] = True
    y = {"score": score, "contrast": contrast, "amount": amount, "selected": selected}
    wins = np.zeros((2, 32, 16, 3), bool)
    wins[..., 2] = True
    wins[1, :, 0, 2] = False
    delta = np.array([[0.0] * 3, [-1.0] * 3])
    z = {
        "receipt": np.where(selected, 0, -1),
        "wins": wins,
        "fixed": wins[..., 2] | selected,
        "expectation": np.where(wins[:, 0, :, 2], 32.0, 8.0),
        "counts": wins.sum(1),
        "delta": delta,
        "interval": np.repeat(delta[..., None], 2, axis=-1),
        "improved": np.array([True, False]),
        "internal": np.zeros(2, bool),
        "audit": np.zeros(2, bool),
    }
    return d, y, z


class FreshReplay(unittest.TestCase):
    def test_exact_ties_and_swapped_presentations(self):
        d, y, z = fixture()
        result = replay.verify(d, y, z)
        for key, expected in z.items():
            np.testing.assert_array_equal(result[key], expected)
        for archive, field in (
            (y, "contrast"),
            (y, "amount"),
            (y, "selected"),
            (z, "receipt"),
            (z, "fixed"),
            (z, "audit"),
        ):
            original = archive[field]
            archive[field] = original.copy()
            archive[field].flat[0] = 1 - archive[field].flat[0]
            with self.subTest(field=field), self.assertRaises(AssertionError):
                replay.verify(d, y, z)
            archive[field] = original

    def test_best_direct_is_reselected_in_every_draw(self):
        wins = np.zeros((2, 32, 16, 3), bool)
        wins[:, :24, 0, 2] = True
        wins[:, :20, 0, 0] = True
        wins[:, :22, 0, 1] = True
        wins[:, :16, 6, 2] = True
        wins[:, 16:, 7, 2] = True
        wins[1, :24, 5, 2] = True
        z = replay._inference(wins)
        np.testing.assert_array_equal(z["improved"], True)
        rows = np.random.default_rng(809802).integers(32, size=(4096, 32))
        left = (rows < 16).sum(1)
        diff = ((rows < 24).sum(1) - np.maximum(left, 32 - left)) / 32
        bounds = np.quantile(diff, [0.025, 0.975])
        np.testing.assert_array_equal(z["interval"][:, 2], np.tile(bounds, (2, 1)))
        self.assertFalse(z["internal"][1])
        wins[:, 16:, 7, 2] = False
        np.testing.assert_array_equal(
            replay._inference(wins)["internal"], [True, False]
        )
        wins[0, 20, 0, 0] = True
        wins[1, 22, 0, 1] = True
        np.testing.assert_array_equal(replay._inference(wins)["improved"], False)

    def test_recheck_advantage_is_independent(self):
        d, y, _ = fixture()
        score = y["score"]
        score.fill(0)
        score[:, :, 0] = 4
        score[:, 8:, 0, 0] = -5
        score[0, 8:, 1::2, 0] = 2
        score[1, :8, 0, 0] = -1
        _, amount, selected = replay._decide(score)
        z = replay._grade(d, amount, selected)
        np.testing.assert_array_equal(z["counts"][:, 0, 2], [24, 32])
        np.testing.assert_array_equal(z["fixed"][:, :, 0], True)
        np.testing.assert_array_equal(z["expectation"][:, 0], [26, 32])
        np.testing.assert_array_equal(z["audit"], [True, False])
        np.testing.assert_array_equal(z["improved"], [False, True])

    def test_malformed_cases(self):
        d, y, z = fixture()
        for key in ("score", "amount", "selected"):
            with self.assertRaises(ValueError):
                replay.verify(d, {**y, key: y[key][:1]}, z)
        with self.assertRaises(AssertionError):
            replay.verify({**d, "rows": d["rows"][::-1].copy() + 1}, y, z)
        y["score"][0, 1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            replay.verify(d, y, z)
