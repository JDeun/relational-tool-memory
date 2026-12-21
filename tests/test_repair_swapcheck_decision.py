"""Synthetic path-pair checks for the conditional history swap diagnostic."""

import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import rtm_repair_swapcheck_decision as decision


def fixture():
    pair = np.array(
        [
            [[8, 4], [12, 0], [6, 10], [2, 14]],
            [[3, 9], [15, 11], [5, 13], [1, 7]],
        ]
    )
    metric = np.zeros((2, 2, 4, 7, 4, 2, 16, 4))
    metric[..., :2] = 0.5
    return pair, metric


def effect(panel, gain, change):
    panel[..., 0] = 0.5 + gain
    panel[..., 2] = gain
    panel[..., 3] = change


class SwapChecks(unittest.TestCase):
    def test_shared_multiplicities_and_path_numbering(self):
        pair, m = fixture()
        # Different gains across paths, populations and conditions. Only two
        # conditions contribute. A common shift tests coupling across models.
        gain = (
            0.008 * np.arange(4)[:, None, None]
            + 0.03 * np.arange(2)[:, None]
            + 0.0001 * np.arange(16) ** 2
        )
        for model in range(2):
            effect(m[model, :, 0, 1], gain + 0.01 * model, gain)
            effect(m[model, :, 2, 4], 2 * gain, gain)
        grouped = decision.units(pair, m)
        actual = decision.bootstrap(grouped, draws=37)
        self.assertEqual(actual.shape, (37, 2, 2, 4, 7, 2))
        rng = np.random.default_rng(674502)
        counts = rng.multinomial(4, np.full(4, 0.25), size=(37, 2, 2))
        expected = []
        for draw in counts:
            terms = []
            for pop, parity, j in np.ndindex(2, 2, 4):
                for path in pair[parity, j]:
                    terms.extend(list(gain[:2, pop, path]) * draw[pop, parity, j])
            self.assertEqual(len(terms), 64)
            expected.append(np.mean(terms))
        np.testing.assert_allclose(actual[:, 0, 0, 0, 1, 0], expected)
        np.testing.assert_allclose(actual[:, 1, 1, 0, 1, 0], np.array(expected) + 0.01)
        np.testing.assert_allclose(actual[:, 1, 1, 2, 4, 0], 2 * np.array(expected))
        np.testing.assert_allclose(actual[:, 0, 1, 2, 4, 1], expected)

    def test_boundary_and_paired_tangent_gap(self):
        pair, m = fixture()
        effect(m[:, :, 0, 1, :2], 0.001, 0.01)
        effect(m[:, :, 0, 4, :2], 0.002, 0.0)
        effect(m[:, :, 0, 1, 2:], -0.05, 0.5)
        result = decision.decide(pair, m)
        self.assertTrue(result["screen"])
        np.testing.assert_array_equal(result["check"], True)
        np.testing.assert_allclose(result["gapInterval"], -0.001)
        np.testing.assert_allclose(result["interval"][:, :, :, 0, 1, 0], 0.001)
        np.testing.assert_array_equal(result["predictions"], [True, False, True])

    def test_disqualify_single_seed_and_zero_lower_bound(self):
        pair, m = fixture()
        effect(m[:, :, 0, 1], 0.003, 0.0)
        effect(m[1, 0, 0, 1], 0.0009, 0.0101)
        effect(m[1, 1, 0, 1], 0.0, 0.0)
        # Every draw omitting the single positive pair yields zero gain.
        for member in pair[0, 0]:
            effect(m[1, 1, 0, 1, :2, 0, member], 0.032, 0.0)
        result = decision.decide(pair, m)
        self.assertFalse(result["screen"])
        np.testing.assert_array_equal(result["modelPass"], [True, False])
        np.testing.assert_array_equal(result["check"][1, 0], [False, True, False])
        np.testing.assert_array_equal(result["check"][1, 1], [True, False, True])

    def test_invalid_pairs_and_nonzero_nulls(self):
        pair, m = fixture()
        wrong = pair.copy()
        wrong[0, 0, 0], wrong[1, 0, 0] = 3, 8
        for bad in (wrong, np.zeros_like(pair), pair.astype(float)):
            with self.assertRaises(ValueError):
                decision.units(bad, m)
        for gate, head in ((3, 1), (0, 0), (1, 6)):
            broken = m.copy()
            effect(broken[0, 0, gate, head], 0.001, 0.0)
            with self.assertRaises(ValueError):
                decision.units(pair, broken)
            effect(broken[0, 0, gate, head], 0.0, 1e-15)
            with self.assertRaises(ValueError):
                decision.units(pair, broken)

    def test_check_pins_before_score(self):
        pair, m = fixture()
        src = decision.src
        fake = Mock(side_effect=[{}, {"pair": pair, "metric": m}])
        with (
            patch.object(src, "PINS", {6746: "verified", 6745: "score"}),
            patch.object(src.io, "load", fake),
            patch.object(decision, "decide", return_value={}),
        ):
            meta, _ = decision.report()
        self.assertEqual(
            fake.call_args_list,
            [call(src.file(6746, "verify"), "verified"), call(src.DEST, "score")],
        )
        self.assertEqual(meta["sources"], ["score", "verified"])


if __name__ == "__main__":
    unittest.main()
