"""Independent synthetic checks for instruction routing and source rechecks."""

import unittest

import numpy as np
import rtm_repair_directive_budget as budget
import rtm_repair_recheck_score as score
from test_repair_directive_cost import verify_cost
from test_repair_recheck_reference import reference

policy = score.policy
p = budget.p


class DirectiveTests(unittest.TestCase):
    def test_no_training_held_overlap_or_answer_columns(self):
        _, d = p.data.report()
        self.assertEqual(
            set(d),
            {"items", "check", "ticket", "which", "ordinary", "index", "fold", "train"},
        )
        self.assertEqual(len(set(d["items"])), 144)
        self.assertEqual(d["check"].shape, (2, 144, 2))
        np.testing.assert_array_equal(np.bincount(d["which"]), np.full(48, 2))
        np.testing.assert_array_equal(np.bincount(d["index"]), np.full(48, 2))
        a = p.io.load(p.data.old.DEST, p.PINS[6480])
        b = p.io.load(p.data.old.previous.DEST, p.PINS[6462])
        ids = policy.match.locate(d, a, b)
        self.assertEqual(len(set(ids)), 72)
        self.assertEqual(np.sum(ids >= 192), 24)

    def test_fold_and_centering_exclude_whole_question(self):
        rng = np.random.default_rng(6502)
        x = rng.normal(size=(144, 13))
        f = np.repeat(np.arange(24), 3)
        y = np.tile([1.0, -1.0, -1.0], 24)
        _, w, held = p.predict([x], y, f)
        x[72:] += 100.0
        np.testing.assert_array_equal(p.predict([x], y, f)[1], w)
        y[:3] *= -1
        np.testing.assert_allclose(
            p.predict([x], y, f)[2][:3], held[:3], atol=1e-12, rtol=0
        )

    def test_text_vocabulary_only_from_development(self):
        a = np.array(["abc"] * 72 + ["def"])
        x = p.train_only_grams(a)
        self.assertEqual(x.shape, (73, 1))
        np.testing.assert_array_equal(x[-1], 0)

    def test_random_cost_controls_include_ordinary(self):
        rng = np.random.default_rng(65)
        first, both, review = rng.random((3, 2, 120)) > 0.4
        price = rng.integers(100, 1000, (2, 120))
        out = budget.compare(first, both, review, price)
        for m in range(2):
            verify_cost(first[m], both[m], review[m], price[m], out["expected"][m, :3])
        self.assertNotEqual(out["prob"][0, 0], out["prob"][0, 1])

    def test_probability_uses_effect_size_and_matches_cost(self):
        q = np.array([0.5, 0.3, 0.8])
        xy = np.array([[[[0.6, -0.6], [0.6, 0.6], [-0.6, -0.6], [-0.6, 0.6]]]])
        weights = np.array([2.0, 1.0, 0.0])
        checks, rate = policy.targets(q, xy, weights)
        np.testing.assert_allclose(rate, 0.34)
        np.testing.assert_allclose(checks[0, 0, ..., 0], 0.3)
        np.testing.assert_allclose(checks[0, 1, ..., 1], 0.42)
        paid = checks.sum(-1).mean((-1, -2, -3)) @ weights
        np.testing.assert_allclose(paid[:3], rate[0] * 3)
        self.assertAlmostEqual(paid[3], paid[4])
        with self.assertRaises(ValueError):
            policy.targets(q, np.zeros_like(xy), weights)

    def test_recovery_after_damage_uses_observed_checkpoint(self):
        rng = np.random.default_rng(93)
        t, g, d = 5, 2, 7
        on = rng.integers(-1, 2, (t, g, d, 4), dtype=np.int8)
        off = rng.integers(-1, 2, (2, t), dtype=np.int8)
        gate = rng.random((2, t)) < 0.5
        target = rng.integers(0, 2, t)
        c = rng.uniform(-1, 1, (g, d, 4, 2))
        inspect = rng.random((3, t, g, d, 4, 2)) * 0.5
        parts = score.contracts(gate, off, target, c)
        got = score.estimates(on, parts, inspect)
        for i, r in np.ndindex(3, 3):
            want = reference(on, off, gate, target, c, inspect[r], score.ERROR[i])
            np.testing.assert_allclose(got[i, r], want, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got[0, 1, :, :2], got[0, 0, :, :2])

    def test_head_and_population_axes(self):
        rng = np.random.default_rng(96)
        y = rng.random((2, 3, 8, 2, 43, 2, 4))
        res = score.verdict(y)
        np.testing.assert_allclose(
            res["margins"][..., 2],
            y[:, :, :, :, 0, :, 0] - y[:, :, :, :, 34:42, :, 0].max(4),
        )
        np.testing.assert_array_equal(
            res["advantage"], y[:, 2, 0, :, 0] - y[:, 2, 1, :, 0]
        )
