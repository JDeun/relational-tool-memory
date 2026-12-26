"""Crossed bilingual panels with known policy and direct control winners."""

import unittest

import numpy as np
from rtm_repair_memopairroute_metrics import metrics


def _fixture():
    rng = np.random.default_rng(18)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    wins = np.zeros((2, 2, 128, 3, 26), dtype=bool)
    wins[:, 0, :, 0, 0] = kind < 6
    # Same pooled success as model zero but one language ties at 50%.
    wins[:, 1, :, 0, 0] = kind < np.where(group < 8, 5, 7)
    for memory in (0, 1):
        wins[memory, :, :, 1, 0] = kind < (7 if memory == 0 else 3)
        wins[memory, :, :, 2, 0] = kind < (3 if memory == 0 else 7)
    # Exclude the perfect disabled reader from the direct alternatives.
    wins[..., 1] = True
    # Each pair on model zero has one language won by each direct reader.
    a = (group < 8) ^ (group % 2 == 1)
    wins[:, 0, :, 0, 2] = a
    wins[:, 0, :, 2, 25] = ~a
    # On model one, the strongest readers vary with both pair and memory.
    wins[:, 1, :, 1, 2] = (group % 2 == 1) & (kind < 6)
    wins[:, 1, :, 2, 25] = (group % 2 == 0) & (kind < 6)
    wins[0, 1, :, 2, 5] = True
    wins[1, 1, :, 1, 7] = True
    actions = np.broadcast_to(
        target[None, None, :, :, None, None], (2, 2, 128, 8, 3, 26)
    ).astype(bool)
    for model, i in np.ndindex(2, 128):
        actions[:, model, i, keep[model, i].argmax()] ^= ~wins[:, model, i]
    return actions, target, keep, group, kind


class PairRouteMetricsTest(unittest.TestCase):
    def test_rates_and_gates(self):
        args = _fixture()
        z = metrics(*args)
        self.assertEqual(z["counts"].shape, (2, 2, 3, 26))
        self.assertEqual(z["rate"].shape, (3, 2, 3, 26))
        self.assertEqual(z["interval"].shape, (3, 2, 3, 2))
        np.testing.assert_array_equal(
            z["counts"][..., 0], [[[96, 112, 48]] * 2, [[96, 48, 112]] * 2]
        )
        for i, p in enumerate((0.1, 0.5, 0.9)):
            expected = ((1 - p) * z["counts"][0] + p * z["counts"][1]) / 128
            np.testing.assert_allclose(z["rate"][i], expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            z["delta"][:, 0], np.array([[-0.6, 2.6, 2], [1, 1, 2], [2.6, -0.6, 2]]) / 8
        )
        np.testing.assert_allclose(z["delta"][:, 1, 2], [-0.15, 0.25, -0.15])
        for key in ("internal", "useful"):
            np.testing.assert_array_equal(
                z[key], [[False, False], [True, True], [False, False]]
            )
        # Errors on the excluded diagnostic must not enter any output.
        args[0][...] ^= (~args[2])[None, ..., None, None]
        alternate = metrics(*args)
        for key in z:
            np.testing.assert_array_equal(z[key], alternate[key])

    def test_paired_draws_and_direct_reselection(self):
        z = metrics(*_fixture())
        np.testing.assert_array_equal(z["interval"][:, 0, 2], 0.25)
        draw = np.random.default_rng(827804).integers(8, size=(4096, 8))
        odd = (draw % 2).sum(axis=1)
        # Each winning family contributes twelve successes across languages.
        best = np.maximum(64, 12 * np.maximum(odd, 8 - odd))
        ci = np.percentile((96 - best) / 128, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][1, 1, 2], ci)
        self.assertLess(ci[0], ci[1])

    def test_language_and_rule_splits(self):
        z = metrics(*_fixture())
        self.assertEqual(z["byLanguage"].shape, (2, 2, 2, 3))
        self.assertEqual(z["byKind"].shape, (2, 2, 8, 3))
        for key in ("byLanguage", "byKind"):
            np.testing.assert_array_equal(z[key].sum(axis=2), z["counts"][..., 0])
        np.testing.assert_array_equal(
            z["byLanguage"][0, 1], [[40, 56, 24], [56, 56, 24]]
        )
        np.testing.assert_array_equal(
            z["byKind"][1, 1, :, 0], [16, 16, 16, 16, 16, 8, 8, 0]
        )
        np.testing.assert_array_equal(z["bothLanguages"], [True, False])

    def test_bad_panel_and_invalid_bits(self):
        args = _fixture()
        group, kind = args[-2:]
        duplicated = kind.copy()
        repeated = np.flatnonzero(group == group[0])[1]
        duplicated[0] = kind[repeated]
        for i, bad in (
            (0, args[0].astype(int)),
            (1, args[1] + 2),
            (2, np.ones_like(args[2])),
            (3, group % 15),
            (4, kind.astype(float)),
            (4, kind + 1),
            (4, duplicated),
        ):
            changed = list(args)
            changed[i] = bad
            with self.subTest(field=i), self.assertRaises(ValueError):
                metrics(*changed)
