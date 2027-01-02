"""Synthetic paired views with known source and bootstrap distributions."""

import unittest

import numpy as np
from rtm_repair_memodaypack_grade import grade, recount


def fixture(seed=47):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    days = rng.integers(8, size=32)
    pairs = np.column_stack([days, (days + rng.integers(1, 8, size=32)) % 8])
    signs = np.array([1, -1, -1, 1])[perm % 4]
    target = pairs.T[(signs < 0).astype(int)]
    pred = rng.integers(8, size=(2, 3, 22, 256, 32))
    dual = rng.integers(-2, 3, size=(2, 3, 11, 256)).astype(np.float32)
    pred[:, :, 17] = np.where(dual[:, :, 2, :, None] >= 0, pairs[:, 0], pairs[:, 1])
    return {"prediction": pred, "dual": dual}, pairs, perm, signs, target


def both(frozen, pairs, perm):
    original = {k: v.copy() for k, v in frozen.items()}
    out = grade(frozen, pairs, perm)
    replay = recount(frozen, pairs, perm)
    assert out.keys() == replay.keys()
    for k in out:
        np.testing.assert_array_equal(out[k], replay[k], strict=True, err_msg=k)
    for k, v in original.items():
        np.testing.assert_array_equal(frozen[k], v)
    return out


class PairedReadoutTest(unittest.TestCase):
    def test_columns_pairing_and_zero_margins(self):
        frozen, pairs, perm, signs, target = fixture()
        pred = frozen["prediction"]
        pred[:, :, 16, :, :12] = target[:, :12]
        out = both(frozen, pairs, perm)
        np.testing.assert_array_equal(out["target"], target)
        self.assertEqual(out["rate"].shape, (2, 2, 10))
        self.assertEqual(out["interval"].shape, (2, 2, 2))
        for k in ("bestDirect", "delta", "passed"):
            self.assertEqual(out[k].shape, (2, 2))
        hit = pred[:, :, 16] == target
        ordered = hit[:, :, perm.argsort()].reshape(2, 3, 64, 2, 2, 32)
        np.testing.assert_array_equal(out["rate"][:, 0, 0], hit.mean((1, 2, 3)))
        np.testing.assert_array_equal(
            out["rate"][:, 1, 0], ordered.all(3).mean((1, 2, 3, 4))
        )
        opposite = perm.argsort()[perm ^ 2]
        for i, j in enumerate([3, 4, 7, 8, 9, 10, 6, 2, 1], start=1):
            right = (frozen["dual"][:, :, j] >= 0) == (signs > 0)
            expected = np.stack(
                [right.mean((1, 2)), (right & right[:, :, opposite]).mean((1, 2))],
                axis=1,
            )
            np.testing.assert_array_equal(out["rate"][..., i], expected)
        pooled = out["rate"][..., 1:]
        np.testing.assert_array_equal(out["bestDirect"], pooled.argmax(-1) + 1)
        np.testing.assert_allclose(out["delta"], out["rate"][..., 0] - pooled.max(-1))

    def test_reselect_best_direct_per_draw_and_pool_before_selection(self):
        frozen, pairs, perm, signs, target = fixture()
        pred, dual = frozen["prediction"], frozen["dual"]
        pred[:, :, 16] = target
        pred[:, :, 16, :, :8] = (target[:, :8] + 1) % 8
        dual[:] = -signs
        pred[:, :, 17] = np.where(signs[:, None] < 0, pairs[:, 0], pairs[:, 1])
        # Different readers win on disjoint halves of the families. Three
        # other readers are perfect on one seed each, but never win pooled.
        dual[:, :, 3] = signs * np.where(perm < 128, 1, -1)
        dual[:, :, 1] = -dual[:, :, 3]
        for j, idx in enumerate((4, 7, 8)):
            dual[:, j, idx] = signs
        out = both(frozen, pairs, perm)
        np.testing.assert_array_equal(out["bestDirect"], np.ones((2, 2), dtype=int))
        np.testing.assert_array_equal(out["delta"], np.full((2, 2), 0.25))
        draw = np.random.default_rng(859803).integers(32, size=(4096, 2, 32))
        share = (draw[:, 0] < 16).mean(1)
        gap = (draw[:, 1] >= 8).mean(1) - np.maximum(share, 1 - share)
        q = np.quantile(gap, [0.025, 0.975])
        np.testing.assert_array_equal(out["interval"], np.broadcast_to(q, (2, 2, 2)))
        np.testing.assert_array_equal(
            out["passed"], (out["delta"] >= 0.02) & (out["interval"][..., 0] > 0)
        )

    def test_require_both_point_margin_and_strict_interval(self):
        frozen, pairs, perm, signs, target = fixture()
        pred, dual = frozen["prediction"], frozen["dual"]
        pred[:, :, 16] = target
        dual[:] = -signs
        pred[:, :, 17] = np.where(signs[:, None] < 0, pairs[:, 0], pairs[:, 1])
        # Model 0 wins on only one family. Model 1 gains one notice in
        # every family for only one of the three seeds.
        dual[0, :, 3] = np.where(perm < 8, -signs, signs)
        dual[1, :, 3] = signs
        dual[1, 0, 3] = np.where(perm % 8 == 0, -signs, signs)
        out = both(frozen, pairs, perm)
        np.testing.assert_array_equal(out["delta"][0], [1 / 32, 1 / 32])
        np.testing.assert_array_equal(out["interval"][0, :, 0], [0, 0])
        self.assertTrue((out["interval"][1, :, 0] > 0).all())
        np.testing.assert_array_equal(out["passed"], [[False, False], [True, True]])
        # Retain the improvement on just eight orders per family.
        pred[1, 0, 16, :, :24] = np.where(
            (perm % 8 == 0)[:, None], (target[:, :24] + 1) % 8, target[:, :24]
        )
        out = both(frozen, pairs, perm)
        self.assertTrue((out["interval"][1, :, 0] > 0).all())
        self.assertLess(out["delta"][1, 0], 0.02)
        self.assertGreater(out["delta"][1, 1], 0.02)
        np.testing.assert_array_equal(out["passed"][1], [False, True])

    def test_corruption_is_rejected(self):
        frozen, pairs, perm, _, _ = fixture()
        altered = frozen["prediction"].copy()
        altered[0, 1, 17, 3, 5] = (altered[0, 1, 17, 3, 5] + 1) % 8
        dual = frozen["dual"]
        for f in (grade, recount):
            for key, bad in (
                ("prediction", altered),
                ("dual", dual[:, :, :10]),
                ("dual", dual * np.nan),
                ("dual", dual.astype(int)),
            ):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    f({**frozen, key: bad}, pairs, perm)
            for q, p in ((pairs[:, [0, 0]], perm), (pairs, perm % 255)):
                with self.assertRaises(ValueError):
                    f(frozen, q, p)
