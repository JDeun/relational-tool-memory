"""Synthetic comparisons for the crossed instruction and body experiment."""

import unittest

import numpy as np
import rtm_repair_crossbody_decision as decision
import rtm_repair_crossbody_frontier as frontier
import rtm_repair_crossbody_paths as paths


class FrontierTest(unittest.TestCase):
    def test_crossed_subsets(self):
        order = np.random.default_rng(6680).permutation(48)
        language, family = order % 2, order // 8
        keep = frontier.subsets(language, family)
        self.assertEqual(keep.shape, (10, 18, 48))
        self.assertEqual(keep.dtype, np.bool_)
        for style, ticket in np.ndindex(18, 48):
            original = style < 6
            english = language[ticket] == 0
            sort = style == 4 and english
            pygments = family[ticket] == 4
            other = original and english and style != 4
            expected = {
                "novel": style >= 14,
                "original": original,
                "classified": 6 <= style < 14,
                "noEnglishSort": original and not sort,
                "noPygments": original and not pygments,
                "neither": original and not (sort or pygments),
                "sortOnly": sort,
                "sortWithoutPygments": sort and not pygments,
                "otherEnglish": other,
                "otherEnglishWithoutPygments": other and not pygments,
            }
            self.assertEqual(tuple(expected), frontier.SUBSETS)
            self.assertEqual(tuple(keep[:, style, ticket]), tuple(expected.values()))
        self.assertTrue(np.all(keep[:3].sum(0) == 1))
        self.assertRaises(ValueError, frontier.subsets, language + 1, family)

    def test_points_and_strengths_by_role_and_reader(self):
        rng = np.random.default_rng(668001)
        keep = frontier.subsets(np.arange(48) % 2, np.arange(48) // 8)
        self.assertEqual(
            frontier.score.policy.HEADS,
            ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty"),
        )
        # Integer margins include exact ties. Both roles have separate masks.
        margin = rng.integers(-2, 3, (7, 18, 2, 48, 16)).astype(float)
        mask = rng.random((18, 2, 48)) < 0.47
        edge = rng.uniform(-1, 1, (48, 16))
        truth = rng.choice([-1, 1], (18, 48))
        primary, menu = frontier.points(margin, mask, edge, truth, keep)
        self.assertEqual(primary.shape, (10, 7, 2))
        self.assertEqual(menu.shape, (10, 4, 41, 2))
        np.testing.assert_array_equal(frontier.STRENGTH, np.arange(41) / 20)

        def reference(head, strength):
            z = margin[0].copy()
            z[mask] += strength * (margin[head][mask] - z[mask])
            action = np.sign(z[:, 0])
            correct = np.sign(z[:, 1]) == truth[:, :, None]
            prior = np.sign(margin[0, :, 1]) == truth[:, :, None]
            gain = 0.61375 + 0.21375 * edge * action
            return np.array(
                [[gain[k].mean(), (prior[k] & ~correct[k]).mean()] for k in keep]
            )

        for h in range(7):
            np.testing.assert_allclose(
                primary[:, h], reference(h, 1), atol=1e-12, rtol=0
            )
        for h in range(4):
            for i in range(41):
                np.testing.assert_allclose(
                    menu[:, h, i], reference(h + 2, i / 20), atol=1e-12, rtol=0
                )
        self.assertRaises(
            ValueError, frontier.points, margin, mask.astype(int), edge, truth, keep
        )


def contrast(means):
    """One replicate, averaged after selecting a reader in every cell."""
    result = np.zeros((2, 9, 4))
    for model, seed, condition, group in np.ndindex(2, 2, 4, 2):
        v = means[model, seed, :, :, condition, group]
        off, internal, linear, tanh, shared, fitted, empty = v[0, :, 0]
        loss = v[0, 1, 1]
        result[model, :, condition] += (
            np.array(
                [
                    internal - off,
                    internal - max(linear, tanh, shared, fitted),
                    internal - empty,
                    internal - shared,
                    internal - fitted,
                    loss,
                    v[1, 1, 1] - loss,
                    v[0, 1, 2],
                    internal,
                ]
            )
            / 4
        )
    return result


class PathTest(unittest.TestCase):
    def test_parity_strata_and_best_direct_reselected_after_sampling(self):
        x = np.random.default_rng(668109).random((2, 2, 2, 7, 4, 2, 16, 4))
        # Both direct readers tie on the full set. Within each parity stratum
        # either can win on a resample. A frozen or pathwise winner is biased.
        left = np.arange(16) < 8
        x[:, :, 0, 2, :, :, :, 0] = left
        x[:, :, 0, 3, :, :, :, 0] = ~left
        x[:, :, 0, 4:6, :, :, :, 0] = 0
        x[:, :, 0, 1, :, :, :, 0] = 0.5
        # Other conditions retain heterogeneous winners across seeds and groups.
        x[:, :, 0, 1:6, 1:, :, :, 0] = np.random.default_rng(41).random(
            (2, 2, 5, 3, 2, 16)
        )
        base = x.mean(axis=-2)
        self.assertEqual(
            paths.METRICS,
            (
                "vsOff",
                "vsBestDirect",
                "vsNoHistory",
                "vsSharedTangent",
                "vsFitTangent",
                "textLoss",
                "lossReductionVsOrder",
                "textAccuracy",
                "recovery",
            ),
        )
        got = paths.bootstrap(x, draws=200)
        np.testing.assert_allclose(got["center"], contrast(base), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(got["center"][:, 1, 0], 0)
        rng = np.random.default_rng(668101)
        expected = []
        for _ in range(2):
            draws = [rng.multinomial(8, [1 / 8] * 8, (100, 2)) for _ in range(2)]
            for i in range(100):
                mean = np.empty_like(base)
                for g in range(2):
                    indices = np.concatenate(
                        [
                            np.repeat(np.arange(k, 16, 2), draws[k][i, g])
                            for k in range(2)
                        ]
                    )
                    mean[..., g, :] = np.take(x[..., g, :, :], indices, axis=-2).mean(
                        -2
                    )
                expected.append(contrast(mean))
        expected = np.stack(expected)
        self.assertTrue(np.all(expected[:, :, 1, 0] <= 0))
        self.assertTrue(np.any(expected[:, :, 1, 0] < -0.1))
        np.testing.assert_allclose(
            got["interval"],
            np.percentile(expected, [2.5, 97.5], axis=0),
            atol=1e-14,
            rtol=0,
        )
        np.testing.assert_allclose(
            got["se"], expected.std(0, ddof=1), atol=1e-14, rtol=0
        )
        swapped = np.stack([base, base[::-1, :, :, :, ::-1]])
        np.testing.assert_allclose(
            paths.differences(swapped),
            np.stack([contrast(y) for y in swapped]),
            atol=1e-14,
            rtol=0,
        )
        self.assertRaises(ValueError, paths.bootstrap, x, 99)
        x.flat[0] = np.nan
        self.assertRaises(ValueError, paths.bootstrap, x, 100)


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.fresh = np.zeros((2, 2, 4, 7, 4, 2, 4))
        self.fresh[:, :, 0, :, :, :, 0] = 0.59
        self.fresh[:, :, 0, 0, :, :, 0] = 0.57
        self.fresh[:, :, 0, 1, :, :, :2] = [0.60, 0.01]
        self.correct = np.zeros((2, 2, 2, 2), int)
        self.correct[:, 0] = 3
        self.ordinary = np.full((2, 4), 24)
        self.ordinary[:, 0] = 0

    def evaluate(self):
        return decision.decide(self.fresh, self.correct, self.ordinary)

    def test_equal_boundaries_and_one_failed_cell(self):
        base = self.evaluate()
        self.assertTrue(base["screen"])
        self.assertEqual(base["pass"].shape, (2, 2, 4, 2, 4))
        np.testing.assert_allclose(
            base["lead"],
            np.broadcast_to([0.03, 0.01, 0.01], (2, 2, 4, 2, 3)),
            atol=1e-14,
            rtol=0,
        )
        for head, metric, check in (
            (0, 0, 0),
            (2, 0, 1),
            (3, 0, 1),
            (4, 0, 1),
            (5, 0, 1),
            (6, 0, 2),
            (1, 1, 3),
        ):
            for model, seed, condition, group in np.ndindex(2, 2, 4, 2):
                idx = (model, seed, 0, head, condition, group, metric)
                original = self.fresh[idx]
                self.fresh[idx] += 1e-7
                marks = self.evaluate()
                self.assertEqual(marks["pass"].size - marks["pass"].sum(), 1)
                self.assertFalse(marks["pass"][model, seed, condition, group, check])
                self.assertEqual(bool(marks["screen"]), condition >= 2)
                self.assertTrue(marks["modelPass"][1 - model])
                self.fresh[idx] = original

    def test_gate_each_language_role_and_zero_general_activation(self):
        for m, lang, role in np.ndindex(2, 2, 2):
            self.correct[m, 0, lang, role] = 2
            result = self.evaluate()
            self.assertFalse(result["screen"])
            self.assertFalse(result["intentPass"][m])
            self.assertTrue(result["modelPass"][1 - m])
            self.correct[m, 0, lang, role] = 3
        self.ordinary[0, 0] = 1
        marks = self.evaluate()
        self.assertFalse(marks["screen"])
        np.testing.assert_array_equal(marks["generalPass"], [False, True])
        self.ordinary[0, 0] = 25
        self.assertRaises(ValueError, self.evaluate)
