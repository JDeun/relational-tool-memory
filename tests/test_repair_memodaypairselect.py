"""Synthetic tests for R9263–66 order-invariant conflict detection and decisions."""

import unittest

import numpy as np
import rtm_repair_memodaypairselect_fit as d
import rtm_repair_memodaypairselect_policy as p

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def _panel(rng):
    return {
        "h": rng.normal(size=(2, 64, 4, 7)),
        "a": rng.normal(size=(64, 4, 7)),
        "b": rng.normal(size=(64, 4, 7)),
    }


class PairSelectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9263)
        cls.train = _panel(rng)
        cls.test = _panel(rng)
        pairs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
        cls.labels = np.stack([rng.permutation(pairs) for _ in range(64)])
        cls.fit = d.fit(cls.train, cls.labels)

    def test_last_axis_normalization_and_zero_vectors(self):
        x = np.array([[3, -4], [0, 0], [0, -8]], dtype=float)
        close(d.normalize(x), [[0.6, -0.8], [0, 0], [0, -1]])
        zero = {k: np.zeros_like(v) for k, v in self.train.items()}
        eq(p.predict(self.fit, zero), np.zeros((2, 64, 4)))
        fit = d.fit(zero, self.labels)
        eq(fit["unit"], 0)
        eq(p.predict(fit, self.test), 0)

    def test_invalid_training_labels_and_nonfinite_features(self):
        labels = self.labels.copy()
        labels[0, 0, 1] = 2
        with self.assertRaises(ValueError):
            d.fit(self.train, labels)
        for value in (np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                d.normalize(np.array([[0.0, value]]))

    def test_language_specific_ridge_equation_and_fresh_predictions(self):
        fit = self.fit
        self.assertEqual(fit["unit"].shape, (2, 2, 128, 7))
        self.assertEqual(fit["alpha"].shape, (2, 2, 128))
        score = p.predict(fit, self.test)
        self.assertEqual(score.shape, (2, 64, 4))
        for reader, lang in np.ndindex(2, 2):
            features = []
            for panel in (self.train, self.test):
                left, right = panel["h"] if reader == 0 else (panel["a"], panel["b"])
                x = (left - right)[lang::2].reshape(128, 7)
                unit = x / np.linalg.norm(x, axis=1, keepdims=True)
                if panel is self.train:
                    close(fit["unit"][reader, lang], unit, atol=1e-13)
                # Explicit quadratic features give an independent kernel construction.
                features.append(np.einsum("ni,nj->nij", unit, unit).reshape(128, -1))
            train, fresh = features
            alpha = fit["alpha"][reader, lang]
            labels = self.labels[lang::2].reshape(128, 2)
            target = np.where(labels[:, 0] == labels[:, 1], -1, 1)
            weights = train.T @ alpha
            close(train @ weights + 0.1 * alpha, target, atol=1e-10)
            close(score[reader, lang::2].ravel(), fresh @ weights, atol=1e-10)

    def test_swapping_selected_report_pairs_preserves_conflict(self):
        mask = np.indices((64, 4)).sum(0) % 3 == 1

        def exchange(panel):
            a, b = panel["a"], panel["b"]
            h = panel["h"]
            return {
                "a": np.where(mask[..., None], b, a),
                "b": np.where(mask[..., None], a, b),
                "h": np.where(mask[..., None], h[::-1], h),
            }

        labels = np.where(mask[..., None], self.labels[..., ::-1], self.labels)
        swapped = d.fit(exchange(self.train), labels)
        baseline = p.predict(self.fit, self.test)
        for result in (
            p.predict(swapped, self.test),
            p.predict(self.fit, exchange(self.test)),
        ):
            close(result, baseline, atol=1e-10)
            eq(result > 0, baseline > 0)

    def test_evaluation_pairs_are_independent_of_neighbors_and_order(self):
        baseline = p.predict(self.fit, self.test)
        order = np.array([2, 0, 3, 1])
        shuffled = {k: v[..., order, :] for k, v in self.test.items()}
        close(p.predict(self.fit, shuffled), baseline[..., order], atol=1e-10)
        isolated = {k: np.zeros_like(v) for k, v in self.test.items()}
        for key, v in self.test.items():
            isolated[key][..., 17, 2, :] = v[..., 17, 2, :]
        expected = np.zeros_like(baseline)
        expected[:, 17, 2] = baseline[:, 17, 2]
        close(p.predict(self.fit, isolated), expected, atol=1e-10)

    def test_conflict_winner_ties_mean_and_institution_swap(self):
        values = np.tile(
            np.array(
                [[[3, -1, 2, 0], [2, -4, 1, -2]], [[2, -3, 2, 0], [-1, 1, -1, -2]]],
                dtype=float,
            ),
            (1, 32, 1),
        )
        conflict = np.tile([[True] * 4, [False, True, False, True]], (32, 1))
        expected = np.tile(
            [[[1, 1, 1, 0], [1, 0, 0, 0]], [[0, 0, 1, 0], [1, 1, 0, 0]]],
            (1, 32, 1),
        )
        eq(p.select(values, conflict), expected)
        eq(p.select(values[::-1], conflict), expected[::-1])
        both = np.broadcast_to(values.mean(0) > 0, values.shape)
        eq(p.select(values, False), both)
        eq(
            p.select(values, True),
            (values == values.max(0)) & ((values[0] != values[1]) | both),
        )
