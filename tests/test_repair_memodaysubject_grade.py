"""Synthetic bilingual families with paired agreement and conflict decisions."""

import unittest

import numpy as np
from rtm_repair_memodaysubject_grade import grade, recount


class SubjectGradeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(181)
        self.target = rng.integers(8, size=(256, 32, 4))
        self.bad = (self.target + 1) % 8
        self.pred = np.broadcast_to(self.target, (2, 3, 17, 256, 32, 4)).copy()
        signs = rng.choice([-1, 1], size=(256, 32, 1))
        grid = np.stack([rng.permutation([-1, 1, 1, -1]) for _ in range(32)])
        self.conflict = signs * grid < 0

    def _check(self):
        args = self.pred, self.target, self.conflict
        result = grade(*args)
        other = recount(*args)
        self.assertEqual(result.keys(), other.keys())
        for k, v in result.items():
            np.testing.assert_allclose(v, other[k], rtol=0, atol=1e-12, err_msg=k)
        self.assertEqual(result["rate"].shape, (2, 3, 17))
        self.assertEqual(result["byLanguage"].shape, (2, 2, 3, 17))
        self.assertEqual(result["bySeed"].shape, (2, 3, 3, 17))
        self.assertEqual(result["delta"].shape, (2, 3, 16))
        self.assertEqual(result["interval"].shape, (2, 3, 16, 2))
        return result

    def test_strata_seed_language(self):
        self.pred[0, :, 1] = np.where(self.conflict, self.bad, self.target)
        self.pred[0, :, 2] = np.where(self.conflict, self.target, self.bad)
        ko = np.arange(256) // 4 % 2 == 1
        self.pred[1, 2, 0, ko] = self.bad[ko]
        out = self._check()
        np.testing.assert_array_equal(
            out["rate"][0, :, :3], [[1, 0.5, 0.5], [1, 0, 1], [1, 1, 0]]
        )
        np.testing.assert_array_equal(out["byLanguage"][1, 0], 1)
        np.testing.assert_array_equal(out["byLanguage"][1, 1, :, 0], 2 / 3)
        np.testing.assert_array_equal(out["bySeed"][1, :2], 1)
        np.testing.assert_array_equal(out["bySeed"][1, 2, :, 0], 0.5)
        np.testing.assert_array_equal(out["delta"][1], -1 / 6)
        for tail in (0, 1):
            np.testing.assert_array_equal(out["interval"][..., tail], out["delta"])

    def test_family_resampling_keeps_both_languages_and_arms_together(self):
        self.pred[:, :, 16, :72] = self.bad[:72]
        self.pred[:, :, 0, 232:] = self.bad[232:]
        self.pred[:, :, 1] = self.pred[:, :, 0]
        out = self._check()
        draw = np.random.default_rng(868104).integers(32, size=(4096, 32))
        gap = (draw < 9).mean(axis=1) - (draw >= 29).mean(axis=1)
        bounds = np.quantile(gap, [0.025, 0.975])
        np.testing.assert_array_equal(out["delta"][..., -1], 6 / 32)
        np.testing.assert_array_equal(out["interval"][..., 0, :], 0)
        np.testing.assert_array_equal(
            out["interval"][..., -1, :], np.broadcast_to(bounds, (2, 3, 2))
        )

    def test_shuffled_states(self):
        rng = np.random.default_rng(813)
        self.pred[:] = rng.integers(8, size=self.pred.shape)
        one = self._check()
        order = rng.permutation(4)
        two = grade(
            self.pred[..., order], self.target[..., order], self.conflict[..., order]
        )
        for k, v in one.items():
            np.testing.assert_array_equal(v, two[k])

    def test_invalid_panels(self):
        p, y, c = self.pred, self.target, self.conflict
        wrong = c.copy()
        wrong[2, 7] = False
        for fn in (grade, recount):
            for args in (
                (p[:, :, :-1], y, c),
                (p, y + 8, c),
                (p, y.astype(float), c),
                (p, y, c.astype(int)),
                (p, y, c[:-1]),
                (p, y, wrong),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)
