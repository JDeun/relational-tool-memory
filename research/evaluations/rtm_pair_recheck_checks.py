"""R859. Budget symmetry, time visibility and no routing by index."""

import unittest

import numpy as np
import rtm_pair_recheck as policy


class Recheck(unittest.TestCase):
    def test_boundary(self):
        row = [-1, 2, 3, 2, 0, -1, 2, 2]
        scores = np.tile(row, (4, 4))
        w = policy.allocate(scores)
        np.testing.assert_array_equal(w, np.tile([0, 0.25, 1, 0.25, 0, 0, 0.25, 0.25], (4, 4)))
        np.testing.assert_array_equal(policy.allocate(np.zeros_like(scores)), np.full((4, 32), 0.25))
        self.assertEqual(w.sum(), 32)

    def test_future_blind(self):
        data = policy.read_data()
        x = np.array([s["x"] for s in data])
        hidden = x.copy()
        hidden[:, :, 2:, :] = np.nan
        hidden[:, :, :2, :8] = np.nan
        np.testing.assert_array_equal(policy.encode(x), policy.encode(hidden))
        r, off, on, _ = policy.temporal.trust.decode(x)
        scores = policy.direct_scores(policy.encode(x))
        np.testing.assert_array_equal(scores["crossing"], (r[:, :, 0] > 0.5) != (r[:, :, 1] > 0.5))
        np.testing.assert_allclose(scores["value"], (r * (1 - r) * (on - off) ** 2)[:, :, 1], rtol=0, atol=1e-12)

    def test_permutation(self):
        rng = np.random.default_rng(859)
        raw = policy.encode(np.array([s["x"] for s in policy.read_data()]))
        state = {k: rng.normal(size=raw.shape) for k in ("aligned", "random")}
        y = rng.normal(size=(4, 32, 1))
        original = policy.select(raw, state, y)
        ids = np.arange(32).reshape(4, 8)[:, rng.permutation(8)].ravel()

        def permute(data):
            return np.concatenate([data[:4], data[4:, ids]])

        changed = policy.select(permute(raw), {k: permute(v) for k, v in state.items()}, y)
        for k, v in original.items():
            np.testing.assert_array_equal(v[:, ids], changed[k])


class Balanced(unittest.TestCase):
    def test_all_assignments(self):
        import rtm_pair_balanced as panel

        self.assertEqual(panel.ASSIGN.shape, (40320, 8))
        np.testing.assert_array_equal(panel.conditional(np.ones((8, 8))), np.full((8, 8), 0.25))
        rng = np.random.default_rng(860)
        scores = rng.integers(0, 5, size=(8, 8))
        delta = rng.normal(size=(8, 8))
        p = panel.conditional(scores)
        # Independent order-statistic identity: if the top is unique, split
        # the remaining slot over all second-place ties. Otherwise split both.
        x = scores[panel.SLOTS, panel.ASSIGN]
        high = x == x.max(-1, keepdims=True)
        n = high.sum(-1, keepdims=True)
        second = np.where(high, -1, x).max(-1, keepdims=True)
        tied = x == second
        w = np.where(n >= 2, 2 * high / n, high + tied / np.maximum(1, tied.sum(-1, keepdims=True)))
        self.assertAlmostEqual(float((w * delta[panel.SLOTS, panel.ASSIGN]).mean()), float((p * delta).mean()))
        order = rng.permutation(8)
        np.testing.assert_allclose(panel.conditional(scores[order]), p[order], rtol=0, atol=1e-12)

    def test_input_visibility(self):
        import rtm_pair_balanced as panel

        rng = np.random.default_rng(860)
        x = rng.dirichlet(np.ones(8), size=(32, 4, 8, 2)).reshape(32, 4, 8, 16) / 2
        flags = rng.integers(2, size=(32, 4, 2)).astype(bool)
        before, after = panel.design(x, flags)
        x[:, :, 2:] = np.nan
        np.testing.assert_array_equal(panel.design(x, flags), [before, after])
        for i in (0, 1):
            changed = flags.copy()
            changed[..., 1 - i] ^= True
            first, last = panel.design(x, changed)
            np.testing.assert_array_equal(before, first)
            np.testing.assert_array_equal(after.reshape(32, 4, 2, 16)[:, :, i], last.reshape(32, 4, 2, 16)[:, :, i])

    def test_crossing_booleans(self):
        import rtm_pair_balanced as panel

        flags = np.tri(8, dtype=bool)
        np.testing.assert_array_equal(panel.conditional(flags), panel.conditional(flags.astype(float)))

    def test_variance(self):
        import rtm_pair_balanced as panel

        rng = np.random.default_rng(861)
        r, off, on = rng.uniform(size=(3, 256))
        p = off + (on - off) * r
        expected = (1 - r) * (off - p) ** 2 + r * (on - p) ** 2
        np.testing.assert_allclose(expected, r * (1 - r) * (on - off) ** 2, atol=1e-12, rtol=0)
        observed = policy.read_data()
        raw = policy.encode(np.array([s["x"] for s in observed]))
        current = policy.direct_scores(raw)["value"]
        r, off, on, _ = panel.policy.temporal.trust.decode(raw)
        np.testing.assert_allclose(current, r * (1 - r) * (on - off) ** 2, atol=1e-12, rtol=0)

    def test_action_axis(self):
        from unittest.mock import patch

        import rtm_pair_balanced as panel

        rng = np.random.default_rng(860)
        base, full = rng.random((2, 4, 32, 8))
        weights = np.zeros_like(base)
        weights[:, :, :2] = 1
        scores = {k: np.full_like(base, 0.25) for k in ("linear", "value", "removed", "uniform")}
        scores["internal"] = weights
        with patch.object(panel, "allocation", side_effect=lambda p: p):
            result = panel.evaluate(scores, base, full, np.ones((4, 32), bool), True)
        expected = np.concatenate([full[:, :, :2], base[:, :, 2:]], axis=-1)
        self.assertAlmostEqual(result["brier"]["internal"], expected.mean())

    def test_ceiling(self):
        import rtm_pair_information_bound as bound

        rng = np.random.default_rng(863)
        values = rng.uniform(size=(4, 32, 8))
        maximum = bound.ceiling(values)
        weight = bound.panel.allocation(values)
        stats = bound.account(weight, values, 2 * values, maximum)
        self.assertAlmostEqual(stats["headroom"]["mean"], 0)
        self.assertAlmostEqual(stats["residual"]["mean"], maximum.mean())
        constant = np.full_like(values, 0.17)
        np.testing.assert_allclose(bound.ceiling(constant), 0.17 / 4, atol=1e-12, rtol=0)

    def test_cross_training(self):
        import rtm_pair_crossed as crossed

        rng = np.random.default_rng(862)
        x = rng.normal(size=(8, 32, 8, 16))
        label = rng.normal(size=x.shape[:-1])
        scores = crossed.scores(x, label, "one")
        subsample = crossed.single(x)
        expected = policy.fit.utility.internal.ridge(
            subsample[:4], crossed.single(label)[:4, ..., None], subsample[4:]
        )[..., 0]
        np.testing.assert_allclose(crossed.fixed(scores), expected, atol=1e-12, rtol=0)
        label[4:] = np.nan
        np.testing.assert_array_equal(scores, crossed.scores(x, label, "one"))


class Rejection(unittest.TestCase):
    def setUp(self):
        import rtm_pair_update as update

        rng = np.random.default_rng(865)
        raw = rng.dirichlet(np.ones(8), size=(32, 2)).reshape(32, 16) / 2
        self.x = update.encode(raw, np.zeros((32, 2), bool))[:, 0, 1]

    def test_swap(self):
        import rtm_pair_invalidated as audit

        y = audit.swap(self.x)
        self.assertTrue(np.any(y != self.x))
        np.testing.assert_array_equal(audit.swap(y), self.x)
        np.testing.assert_array_equal(y[:, [0, 1, 4, 5]], self.x[:, [0, 1, 4, 5]])
        for k in (8, 10):
            invalid = self.x.copy()
            invalid[0, k] += 0.1
            with self.assertRaises(AssertionError):
                audit.swap(invalid)

    def test_tolerance(self):
        import rtm_pair_invalidated as audit

        a = np.zeros(512)
        b = a.copy()
        b[:5] = [1e-6, 1e-5, 0.01, 0.5, 0.51]
        item = audit.metrics(a, b)
        self.assertEqual([item[k] for k in ("aboveTolerance", "abovePoint01", "flips")], [4, 2, 1])

    def test_supported(self):
        import rtm_pair_supported as repair

        x = self.x
        prior = np.tile(x[:, :8], (1, 2))
        post = np.tile(x[:, 8:], (1, 2))
        r, off, on = repair.support_check(prior, post)
        np.testing.assert_allclose(repair.correct(r, off, on, 0), 2 * x[:, 9::2].sum(-1), rtol=0, atol=1e-12)
        for state, expected in enumerate((off, on)):
            np.testing.assert_allclose(repair.correct(state, off, on, 1e5), expected, rtol=0, atol=1e-12)
        with self.assertRaises(AssertionError):
            repair.support_check(prior, np.roll(post, 1, axis=0))

    def test_symmetric(self):
        import rtm_pair_symmetric as model

        x = self.x.copy()
        y = model.symmetric(x)
        x[:, :8] = np.nan
        np.testing.assert_array_equal(y, model.symmetric(x))
        y = y.reshape(32, 2, 2, 2, 2)
        np.testing.assert_array_equal(y[:, 0, :, :, :].sum(-2), y[:, 1, :, :, :].sum(-2))
        np.testing.assert_array_equal(y[:, 0, :, 0, :], y[:, 0, :, 1, :])
        x[:, 8:] = y[:, 0].reshape(-1, 8)
        with self.assertRaises(AssertionError):
            model.symmetric(x)

    def test_invalidated_inputs(self):
        import rtm_pair_invalidated as audit
        import rtm_pair_symmetric as model

        for run in (865, 867):
            data = audit.b.fresh.read(audit.ROOT / f"rtm-autoresearch-{run}-inputs.json.gz")
            old, new = (np.asarray(data[k]) for k in ("original", "changed"))
            self.assertTrue(np.any(old != new))
            np.testing.assert_array_equal(model.symmetric(old).astype("f"), model.symmetric(new).astype("f"))


class Duplicates(unittest.TestCase):
    def test_split(self):
        import rtm_pair_identify as test

        for c in (0.0, 0.25, 0.8, 0.99):
            for e in (0.01, 0.1, 0.18, 0.4):
                np.testing.assert_allclose(test.invert(*test.moments(c, e)), [c, e], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            test.invert(*test.moments(1, 0.1))
        self.assertTrue(test.identify()["pass"])

    def test_counts(self):
        import rtm_pair_pattern as test

        for n in (1, 4, 16, 64):
            table = test.complete(n)
            self.assertEqual(table.shape, (2, (n + 1) * (n + 2) // 2))
            self.assertTrue((table >= 0).all())
            tied = test.trial.calibration(n, test.trial.rates("tie"))
            self.assertLessEqual(table.min(0).sum(), tied.min(0).sum() + 1e-12)

    def test_repeated(self):
        import rtm_pair_duplicates as test

        for bit in (0, 1):
            np.testing.assert_allclose(test.law([bit] * 3, 1.0), test.law([bit], 0.0))
            np.testing.assert_allclose(test.law([bit] * 3, 0.0), test.law([bit], 0.0) ** 3)
            np.testing.assert_array_equal(test.law([bit, bit, 1 - bit], 1.0), [0.0, 0.0])

    def test_calibration(self):
        import rtm_pair_finite as test

        rng = np.random.default_rng(871)
        shape = (4, 2, 32, 2, 2, 8)
        r, off, on = rng.uniform(0.1, 0.9, size=(3, *shape))
        pairs = np.stack([off + r * (on - off), off, on, r], axis=2)
        y = rng.uniform(size=(4, 32, 8))
        equal = test.risks(pairs, y, np.ones((2, 1)))
        duplicated = test.risks(pairs, y, test.calibration(16, [0.3, 0.3]))
        np.testing.assert_allclose(equal, duplicated, rtol=0, atol=1e-12)
        known = test.risks(pairs, y, np.eye(2))
        for i, (copy, error) in enumerate(test.task.WORLDS.values()):
            total = np.zeros((4, 32))
            for bits in test.task.BITS:
                prob = test.repeated.law(bits, copy, error)
                q = off + test.repeated.posterior(r, prob) * (on - off)
                total += (prob[None, :, None, None, None, None] * (q - y[:, None, :, None, None, :]) ** 2).mean(
                    (1, 3, 4, 5)
                )
            np.testing.assert_allclose(known[i], total, rtol=0, atol=1e-12)


class TrustRange(unittest.TestCase):
    def test_range(self):
        import rtm_pair_hull as study

        z = np.array([0.8, 0.5, 0.1, 1])
        off = np.array([0.1, 0.1, 0.4, 0.5])
        on = np.array([0.7, 0.6, 0.6, 0.5])
        expected = np.array([0.7, 0.5, 0.4, 0.5])
        for a, b in ((off, on), (on, off)):
            np.testing.assert_array_equal(study.constrain(z, a, b), expected)
            np.testing.assert_array_equal(study.constrain(expected, a, b), expected)
            for r in (0.0, 0.3, 0.9, 1.0):
                candidate = a + r * (b - a)
                np.testing.assert_allclose(study.constrain(candidate, a, b), candidate, atol=1e-12, rtol=0)

    def test_triangle(self):
        import rtm_pair_triangle as study

        x = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        for y, expected in (
            ([0.25, 0.5], [0.25, 0.5]),
            ([1, 1], [0.5, 0.5]),
            ([-1, -1], [0, 0]),
            ([0.5, -1], [0.5, 0]),
        ):
            pred, w = study.nearest(x, np.asarray(y))
            np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-12)
            self.assertAlmostEqual(w.sum(), 1)
            self.assertTrue(np.all(w >= 0))
        p, _ = study.nearest(np.zeros_like(x), np.ones(2))
        np.testing.assert_array_equal(p, np.zeros(2))
        p, _ = study.nearest(x[:, [0, 1, 1]], np.full(2, 0.75))
        np.testing.assert_allclose(p, [0.75, 0], rtol=0, atol=1e-12)


class Drift(unittest.TestCase):
    def test_transition(self):
        import rtm_pair_decay as test

        t = test.trial.calibration(4, [0.2, 0.08])
        np.testing.assert_array_equal(test.switch(t, 1.0), t[::-1])
        np.testing.assert_allclose(test.switch(t, 0.5), np.broadcast_to(t.mean(0), t.shape), rtol=0, atol=1e-12)
        np.testing.assert_allclose(test.switch(test.switch(t, 0.25), 0.25), test.switch(t, 0.375), rtol=0, atol=1e-12)
        x = np.array([[[0.1]], [[0.5]]])
        self.assertAlmostEqual(test.crossing(x, np.full_like(x, 0.2)), 0.25)

    def test_history_and_current(self):
        import rtm_pair_recent as test

        p = test.trial.rates("verified")
        a, b = [test.trial.calibration(n, p) for n in (4, 3)]
        baseline = test.joint(a, b, 0).reshape(2, 5, 4)
        total = np.zeros((2, 8))
        for i in range(5):
            total[:, i : i + 4] += baseline[:, i]
        np.testing.assert_allclose(total, test.trial.calibration(7, p), rtol=0, atol=1e-12)
        for rate in (0.0, 0.25, 1.0):
            joint = test.joint(a, b, rate).reshape(2, 5, 4)
            np.testing.assert_allclose(joint.sum(1), b, rtol=0, atol=1e-12)
            np.testing.assert_allclose(joint.sum(2), test.decay.switch(a, rate), rtol=0, atol=1e-12)
