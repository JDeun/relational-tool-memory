"""Independent source layouts, inspection choices and observable-only updates."""

import unittest

import numpy as np
import rtm_repair_source_actions as actions
import rtm_repair_source_plan as plan


class TestRepairSourcePlan(unittest.TestCase):
    def test_patterns_cover_each_source_and_corruption_once(self):
        separate, corrupt = plan.patterns()
        self.assertEqual(separate.shape, (28, 4))
        self.assertEqual(corrupt.shape, (28, 4))
        self.assertEqual(separate.dtype, np.bool_)
        self.assertEqual(corrupt.dtype, np.bool_)
        self.assertTrue(np.all(separate.sum(axis=1) == 1))
        cases = [
            (int(s.argmax()), tuple(np.flatnonzero(c)))
            for s, c in zip(separate, corrupt, strict=True)
        ]
        fields = range(4)
        expected = (
            [(s, ()) for s in fields]
            + [(s, tuple(fields)) for s in fields]
            + [(s, (s,)) for s in fields]
            + [(s, tuple(i for i in fields if i != s)) for s in fields]
            + [(s, (i,)) for s in fields for i in fields if i != s]
        )
        self.assertEqual(cases, expected)

    def test_select_first_shared_maximum_under_reversal(self):
        separate, corrupt = plan.patterns()
        p = np.full((2, 3, 28, 3, 4), 0.5)
        q = p.copy()
        q[..., 0, :] = [1, 0, 0.25, 0.75]
        q[..., 1, :] = [0.5, 0.375, 0.875, 0.25]
        expected = np.empty(p.shape[:-1], dtype=int)
        for m, r, pattern, pair in np.ndindex(expected.shape):
            key = m, r, pattern, pair
            eligible = [j for j in range(4) if not separate[pattern, j]]
            expected[key] = max(eligible, key=lambda j: abs(p[key][j] - q[key][j]))
        mask = corrupt[:, None, :]
        for a, b in (
            (p, q),
            (q, p),
            (np.where(mask, q, p), np.where(mask, p, q)),
        ):
            np.testing.assert_array_equal(plan.select(a, b, separate), expected)

    def test_observed_probe_controls_scope_and_fallback(self):
        # Only the public forecasts, source flags, chosen index and receipt enter.
        p = np.array([0.125, 0.625, 0.375, 0.125])
        q = np.array([0.875, 0.375, 0.625, 1.0])
        v = {
            "p": np.broadcast_to(p, (1, 1, 1, 2, 4)),
            "q": np.broadcast_to(q, (1, 1, 1, 2, 4)),
            "separate": np.array([[False, False, False, True]]),
            "off": np.array([[[0, 1, 0, 0.25], [1, 0, 1, 0.5]]]),
        }
        selected = plan.select(v["p"], v["q"], v["separate"])
        np.testing.assert_array_equal(selected, np.zeros_like(selected))
        observed = np.array([[[[True, False]]]])
        chosen, weight, reverse = actions.policies(v, selected, observed, True)
        self.assertEqual(chosen.shape, (1, 1, 4, 1, 2, 4))
        np.testing.assert_array_equal(weight, [[[[0.875, 0.125]]]])
        np.testing.assert_array_equal(reverse, observed)
        expected = [
            [[1, 1, 0, 0], [0, 1, 0, 0]],
            [[1, 0, 1, 1], [0, 1, 0, 0]],
            [[1, 0, 1, 0], [0, 1, 0, 0]],
            [[1, 0, 1, 0], [0, 1, 0, 1]],
        ]
        np.testing.assert_array_equal(chosen[0, 0, :, 0], expected)
        with self.assertRaises(ValueError):
            actions.policies(v, selected + 3, observed, True)
        # An unsuccessful inspection can also support the opposite orientation.
        reversed_v = {**v, "p": v["q"], "q": v["p"]}
        reverse_choice, w, flipped = actions.policies(
            reversed_v, selected, observed, True
        )
        np.testing.assert_array_equal(flipped, ~observed)
        np.testing.assert_array_equal(w, 1 - weight)
        np.testing.assert_array_equal(
            reverse_choice[:, :, [1, 3]], chosen[:, :, [1, 3]]
        )

    def test_unrestricted_comparison_can_inspect_separate_source(self):
        v = {
            "p": np.array([[[[[0.125, 0.25, 0.5, 0.25]]]]]),
            "q": np.array([[[[[0.875, 0.5, 0.25, 0.75]]]]]),
            "separate": np.array([[True, False, False, False]]),
        }
        selected = np.zeros((1, 1, 1, 1), dtype=int)
        observed = np.ones_like(selected, dtype=bool)
        chosen, weight, reverse = actions.policies(v, selected, observed, False)
        self.assertTrue(reverse.all())
        self.assertTrue((weight == 0.875).all())
        np.testing.assert_array_equal(
            chosen[0, 0, :, 0, 0], [[1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 0, 1]]
        )

    def test_impossible_receipt_and_tie_keep_original_orientation(self):
        v = {
            "p": np.array([[[[[0.0, 0.125, 0.25, 0.125]]]]]),
            "q": np.array([[[[[0.0, 0.125, 0.25, 0.875]]]]]),
            "separate": np.array([[False, False, False, True]]),
            "off": np.zeros((1, 1, 4)),
        }
        selected = plan.select(v["p"], v["q"], v["separate"])
        for reply in (True, False):
            yes = np.full(selected.shape, reply)
            chosen, weight, reverse = actions.policies(v, selected, yes, True)
            self.assertFalse(reverse.any())
            self.assertTrue((weight == 0.5).all())
            self.assertTrue((chosen[..., 0] == reply).all())
            self.assertFalse(chosen[..., 1:].any())

    def test_original_external_readers(self):
        for i, name in enumerate(plan.fresh.MODELS):
            with self.subTest(model=name):
                path = plan.fresh.file(6082 + i, "fit-" + name)
                if not path.is_file() or not path.with_suffix(".npz").is_file():
                    self.skipTest(f"R{6082 + i} training archive unavailable")
                trained = plan.io.load(path, plan.PINS[6082 + i])
                signals = trained["signals"][:32]
                off = trained["score"][3, :32]
                scores, scale = plan.external(trained, signals, off)
                self.assertAlmostEqual(
                    scale, max(np.sqrt(np.mean(off**2)), 1e-7), places=5
                )
                np.testing.assert_allclose(
                    scores[0], trained["score"][4:, :32], atol=1e-5, rtol=1e-5
                )
                # Reverse only the two memory signals and leave the base score intact.
                z = np.column_stack((-signals, off / scale))

                def linear(prefix, x, weights=trained):
                    return x @ weights[prefix + "weight"].T + weights[prefix + "bias"]

                hidden = np.tanh(linear("outside_0.", z))
                expected = np.column_stack(
                    (-signals, linear("logistic_", z), linear("outside_2.", hidden))
                )
                np.testing.assert_allclose(scores[1], expected.T, atol=1e-5, rtol=1e-5)
