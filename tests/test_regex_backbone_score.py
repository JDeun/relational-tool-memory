"""R5792. Budget, ablation, sample selection and paired uncertainty checks."""

import unittest

import numpy as np
import rtm_regex_backbone_score as s


class TestConditionalScore(unittest.TestCase):
    def test_87_competitors_matter(self):
        gain = np.full((2, 3, 11, 2, 4), 0.001)
        gain[:, :, 0, 0, 2] = 0
        self.assertTrue(s.gate(gain).all())
        for arm, weight, rule in np.ndindex(11, 2, 4):
            if (arm, weight, rule) == s.MAIN:
                continue
            a = gain.copy()
            a[1, 1, arm, weight, rule] = 0.00099
            self.assertEqual(s.gate(a).sum(), 5)

    def test_scores_by_original_equation(self):
        rng = np.random.default_rng(57)
        f = rng.integers(0, 3, size=(2, 1, 2, 2, 4, 30, 5), dtype=np.uint8)
        use = f[..., 0] % 2 == 1
        f[..., 0] = use
        f[~use, 2:] = f[~use, 1, None]
        match = rng.random(30)
        rate = rng.random(30)
        small = rng.random((2, 3))
        large = rng.random((2, 3))
        decoded = np.tile([0, 1], (30, 1))
        decoded[::2] = [1, 0]
        observed = s.charge(f, decoded, match, rate, small, large)
        result = np.zeros_like(observed)
        for j in (0, 1):
            branch = decoded[:, j]
            first = f[..., np.arange(30), 1 + branch]
            next_policy = f[..., np.arange(30), 3 + branch]
            a = small[0, first] * rate + small[1, first] * (1 - rate)
            b = large[0, next_policy] * rate + large[1, next_policy] * (1 - rate)
            result += (match if j else 1 - match) * np.where(
                use, (0.02 + a + 15 * b) / 16, b
            )
        np.testing.assert_allclose(observed, result, atol=1e-12, rtol=0)

    def test_paired_groups_and_restore(self):
        with np.load(s.DEST.with_suffix(".npz")) as v:
            self.assertEqual(v["novelMask"].sum(), 1706)
            loss = v["loss"]
            np.testing.assert_allclose(
                v["novel"], loss[..., v["novelMask"]].mean(-1), rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(v["means"], loss.mean(-1), rtol=0, atol=1e-12)
            np.testing.assert_array_equal(loss[0, :, 7:], loss[1, :, 7:])
            diff = loss[1, 1, 7, 0, 2] - loss[1, 1, 0, 0, 2]
            self.assertAlmostEqual(v["gain"][1, 1, 7, 0, 2], diff.mean())
            expected = (
                sum(np.var(g, ddof=1) / 512 for g in np.split(diff, 4)) ** 0.5 / 4
            )
            self.assertAlmostEqual(v["pairedSE"][1, 1, 7, 0, 2], expected)
            self.assertTrue((v["decoded"] == [0, 1]).all())
            self.assertTrue((v["checkRate"][..., 0] == 0).all())
            self.assertTrue((v["checkRate"][..., 1] == 1).all())

    def test_ledger_overlap(self):
        with (
            np.load(s.pack.DEST.with_suffix(".npz")) as v,
            np.load(s.pack.plan.m.DEST.with_suffix(".npz")) as earlier,
            np.load(s.DEST.with_suffix(".npz")) as saved,
        ):
            training = set(map(tuple, earlier["train"][:, :31, 8]))
            training.update(map(tuple, v["x"][:8192, :, 8]))
            unseen = [tuple(x) not in training for x in v["x"][8192:10240, :, 8]]
            np.testing.assert_array_equal(saved["novelMask"][saved["order"]], unseen)
