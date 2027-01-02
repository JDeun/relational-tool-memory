"""Synthetic retrieval and linear readout checks for R5813–5816."""

import unittest

import numpy as np
import rtm_failure_log_memory as model


def _fixture():
    rng = np.random.default_rng(5813)
    x = rng.normal(size=(16, 2, 11))
    x *= rng.uniform(0.2, 3.0, size=(16, 2, 1))
    # The nearest alternative to a development query can be its excluded sibling.
    x[1] = x[0] * 4 + x[1] * 0.001
    # Order-specific matches at different magnitudes, plus a repeated held query.
    x[8, 0] = 7 * x[3, 0]
    x[8, 1] = 0.25 * x[6, 1]
    x[9] = x[8] * 2
    return x


def _reference_memory(x):
    def unit(a):
        return a / np.linalg.norm(a)

    e, r = np.empty_like(x), np.empty_like(x)
    nearest = np.empty(x.shape[:2], int)
    for i, order in np.ndindex(x.shape[:2]):
        query = x[i, order]
        records = x[:, order]
        groups = [g for g in range(4) if g != i // 2]
        ids = [2 * g + mode for g in groups for mode in (0, 1)]
        j = max(ids, key=lambda k: unit(records[k]) @ unit(query))
        nearest[i, order] = j
        scale = np.linalg.norm(query) / 10
        center = sum(records[k] for k in ids) / len(ids)
        differences = [records[2 * g + 1] - records[2 * g] for g in groups]
        e[i, order] = unit(records[j] - center) * scale
        r[i, order] = unit(sum(differences) / len(groups)) * scale
    return e, r, nearest


def _primal(x):
    """Solve augmented least squares in feature space, without a sample kernel."""
    d = x.shape[-1]
    scores = np.empty((16, 2))
    labels = np.tile([-1.0, 1.0], 4)
    for j in (0, 1):
        features = x[:, j] - x[:8, j].mean(axis=0)
        for row in features:
            length = np.linalg.norm(row)
            if length:
                row /= length
        design = np.vstack((features[:8], np.sqrt(0.1) * np.eye(d)))
        target = np.concatenate((labels, np.zeros(d)))
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        scores[:, j] = features @ beta
    return scores, 1 / (1 + np.exp(-scores.sum(axis=1)))


class TestFailureMemory(unittest.TestCase):
    def test_per_order_cosine_and_development_only_pairs(self):
        x = _fixture()
        x.flags.writeable = False
        e, r, nearest = model.memory(x)
        expected_e, expected_r, ids = _reference_memory(x)
        self.assertEqual(nearest.shape, (16, 2))
        self.assertIn(nearest.dtype.kind, "iu")
        np.testing.assert_array_equal(nearest, ids)
        np.testing.assert_array_equal(nearest[8:10], [[3, 6], [3, 6]])
        self.assertTrue((nearest[:8] // 2 != np.arange(8)[:, None] // 2).all())
        self.assertTrue((nearest < 8).all())
        for actual, expected in ((e, expected_e), (r, expected_r)):
            self.assertEqual(actual.shape, x.shape)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                np.linalg.norm(actual, axis=-1),
                np.linalg.norm(x, axis=-1) / 10,
                atol=1e-12,
                rtol=0,
            )

    def test_same_id_repair_and_sibling_exclusion(self):
        x = _fixture()
        intact = model.memory(x)
        ledger = x.copy()
        ledger[3] *= -1
        wrong = model.memory(ledger)
        self.assertNotEqual(wrong[2][8, 0], 3)
        for original, changed in zip(intact, wrong, strict=True):
            np.testing.assert_allclose(original[2], changed[2], atol=1e-12, rtol=0)
            self.assertFalse(np.allclose(original[8, 0], changed[8, 0]))
        ledger[3] = x[3]
        for original, restored in zip(intact, model.memory(ledger), strict=True):
            np.testing.assert_array_equal(original, restored)

    def test_reversing_settings_reverses_the_relation(self):
        x = _fixture()
        swap = np.r_[np.arange(8) ^ 1, np.arange(8, 16)]
        e, r, nearest = model.memory(x)
        new_e, new_r, new_nearest = model.memory(x[swap])
        np.testing.assert_array_equal(new_nearest, nearest[swap] ^ 1)
        np.testing.assert_allclose(new_e, e[swap], atol=1e-12, rtol=0)
        np.testing.assert_allclose(new_r, -r[swap], atol=1e-12, rtol=0)
        scores, p = model.ridge(x)
        new_scores, new_p = model.ridge(x[swap])
        np.testing.assert_allclose(new_scores, -scores[swap], atol=1e-12, rtol=0)
        np.testing.assert_allclose(new_p, 1 - p[swap], atol=1e-12, rtol=0)

    def test_ridge_matches_primal_including_zero_rows(self):
        x = _fixture()
        y = x.copy()
        y[:8:2] = -y[1:8:2]
        y[8] = 0
        for features in (x, y, np.zeros_like(x), np.concatenate([x, y], axis=-1)):
            features.flags.writeable = False
            scores, p = model.ridge(features)
            expected, prob = _primal(features)
            self.assertEqual(scores.shape, (16, 2))
            self.assertEqual(p.shape, (16,))
            np.testing.assert_allclose(scores, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(p, prob, atol=1e-12, rtol=0)
        scores, p = model.ridge(y)
        np.testing.assert_array_equal(scores[8], [0.0, 0.0])
        self.assertEqual(p[8], 0.5)

    def test_unseen_rows_do_not_affect_other_predictions(self):
        x = _fixture()
        altered = x.copy()
        altered[-1] = 1000 * x[0]
        for method in (model.memory, model.ridge):
            for before, after in zip(method(x), method(altered), strict=True):
                np.testing.assert_allclose(before[:-1], after[:-1], rtol=0, atol=1e-12)
        shuffled = np.r_[np.arange(8), [13, 11, 10, 15, 8, 9, 12, 14]]
        for method in (model.memory, model.ridge):
            for before, after in zip(method(x), method(x[shuffled]), strict=True):
                np.testing.assert_allclose(before[shuffled], after, rtol=0, atol=1e-12)
