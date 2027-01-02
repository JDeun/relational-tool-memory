"""R5885. Check header extraction and cross-fitted readouts without stored observations."""

import math
import unittest

import numpy as np
import rtm_prefix_center as center
import rtm_prefix_plan as plan


def _fixture(common, swap=False):
    """Build ragged synthetic paired displays, then shuffle the complete records."""
    order = plan.data.old.orders()[1]
    header = list(range(17, 17 + common))
    margins, tokens, counts, lengths = [], [], [], []
    expected = np.zeros((112, 3))
    for j in order:
        question, side = divmod(int(j), 2)
        side ^= int(swap)
        n = common + 1 + question % 4
        active = header + [1000 + question] * (n - common)
        inactive = [7001 + side] * (1 + side + question % 3)
        values = [((question + 3 * t + 7 * side) % 17 - 8) / 8 for t in range(n)]
        converted = [math.atanh(max(-0.999999, min(v, 0.999999))) for v in values]
        k = min(common, 4)
        features = np.array(
            [
                math.fsum(converted[k:]) / (n - k),
                math.fsum(converted[:k]) / k,
                converted[-1],
            ]
        )
        expected[question] += (0.5 if j % 2 == 0 else -0.5) * features
        margins.extend(values + [0.0] * len(inactive))
        tokens.extend(active + inactive)
        counts.append([n, 0])
        lengths.append(n + len(inactive))
    return (
        {
            "counts": np.array(counts),
            "lengths": np.array(lengths),
            "tokens": np.array(tokens),
            "margins": np.array(margins),
        },
        np.asarray(header[:4]),
        expected,
    )


class PrefixCenter(unittest.TestCase):
    def test_ragged_tokens_clipping_and_display_antisymmetry(self):
        for common in (3, 6):
            with self.subTest(common=common):
                v, expected_header, expected = _fixture(common)
                header, x = center.features(v)
                np.testing.assert_array_equal(header, expected_header)
                np.testing.assert_allclose(x, expected, atol=1e-12, rtol=0)
                swapped = _fixture(common, swap=True)[0]
                h, opposite = center.features(swapped)
                np.testing.assert_array_equal(h, header)
                np.testing.assert_allclose(opposite, -x, atol=1e-12, rtol=0)

    def test_header_uses_only_development_and_requires_nonempty_content(self):
        v, _, _ = _fixture(3)
        held = int(np.flatnonzero(plan.data.old.orders()[1] == 128)[0])
        offset = v["lengths"][:held].sum()
        # Fitting the common prefix on all rows would silently shorten it to two.
        v["tokens"][offset + 2] += 1
        with self.assertRaises(ValueError):
            center.features(v)
        v["tokens"][offset + 2] -= 1
        v["counts"][held, 0] = 3
        v["margins"][offset + 3 : offset + v["lengths"][held]] = 0
        with self.assertRaises(ValueError):
            center.features(v)

    def test_held_active_values_do_not_change_development_or_use_answer_tokens(self):
        v, _, _ = _fixture(3)
        header, clean = center.features(v)
        display = plan.data.old.orders()[1]
        for i, offset in enumerate(np.r_[0, v["lengths"].cumsum()[:-1]]):
            end = offset + v["counts"][i, 0]
            v["tokens"][end : offset + v["lengths"][i]] = 0
            if display[i] >= 128:
                v["margins"][offset:end] *= -1
        h, altered = center.features(v)
        np.testing.assert_array_equal(h, header)
        np.testing.assert_array_equal(altered[:64], clean[:64])
        np.testing.assert_array_equal(altered[64:], -clean[64:])
        v["margins"][-1] = 0.1
        with self.assertRaises(ValueError):
            center.features(v)


class CenterRidge(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(918)
        self.x = rng.normal(size=(112, 3)) * [0.01, 2.0, 30.0] + [0.02, -0.7, 3.5]
        self.y = rng.integers(2, size=64, dtype=np.uint8)

    def test_original_units_and_entire_tool_left_out(self):
        scores, coefficients = center.ridge(self.x, self.y)
        self.assertEqual(scores.shape, (112,))
        self.assertEqual(coefficients.shape, (17, 3))
        for fold in range(17):
            train = np.flatnonzero(np.arange(64) // 4 != fold)
            held = slice(4 * fold, 4 * fold + 4) if fold < 16 else slice(64, 112)
            design = self.x[train]
            # In original units the penalty is diagonal, equal to each
            # feature's training mean square. Use augmented least squares.
            penalty = np.diag([math.sqrt(math.fsum(c * c) / len(c)) for c in design.T])
            rhs = np.r_[np.where(self.y[train], 1.0, -1.0), np.zeros(3)]
            beta = np.linalg.lstsq(np.vstack((design, penalty)), rhs, rcond=None)[0]
            np.testing.assert_allclose(coefficients[fold], beta, atol=1e-10, rtol=1e-11)
            np.testing.assert_allclose(
                scores[held], self.x[held] @ beta, atol=1e-11, rtol=0
            )

    def test_no_transfer_leakage_or_within_tool_label_access(self):
        original, coef = center.ridge(self.x, self.y)
        x = self.x.copy()
        x[64:] *= -100
        scored, second = center.ridge(x, self.y)
        np.testing.assert_array_equal(coef, second)
        np.testing.assert_array_equal(original[:64], scored[:64])
        np.testing.assert_allclose(scored[64:], -100 * original[64:], atol=1e-11)
        y = self.y.copy()
        y[20:24] ^= 1
        changed, updated = center.ridge(self.x, y)
        np.testing.assert_array_equal(original[20:24], changed[20:24])
        np.testing.assert_array_equal(coef[5], updated[5])
        self.assertGreater(np.max(abs(updated[16] - coef[16])), 1e-6)
        with self.assertRaises(ValueError):
            center.ridge(self.x, np.zeros(112))

    def test_zero_rms_in_one_fold_and_reversing_only_transfer_evidence(self):
        x = self.x.copy()
        x[4:64, 1] = 0
        scores, coefficients = center.ridge(x, self.y)
        self.assertEqual(coefficients[0, 1], 0)
        self.assertTrue(np.isfinite(scores).all())
        x[64:] *= -1
        reversed_scores, again = center.ridge(x, self.y)
        np.testing.assert_array_equal(coefficients, again)
        np.testing.assert_array_equal(scores[64:], -reversed_scores[64:])
