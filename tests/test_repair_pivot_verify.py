"""Synthetic checks of paired placements, attention odds and signed actions."""

import unittest

import numpy as np
import rtm_repair_pivot_verify as audit


def fixture():
    rng = np.random.default_rng(679401)
    order = np.tile([0, 1], 48)
    history = rng.uniform(-0.45, 0.45, (48, 2, 2, 16, 2, 2))
    focus = np.linspace(-1.2, 1.6, 48)
    focus[0] = 0
    base, read = rng.uniform(0.001, 0.45, (2, 96, 2, 8))
    base[2, 0, 0] = read[1, 1, 4] = 0
    read[:2] = base[:2]
    odds = np.log((read + 1e-12) / (base + 1e-12))
    alpha = np.tanh((odds[:, 0] - odds[:, 1]) / 2)
    derivative = rng.normal(size=(96, 8)) * (1 - 2 * order[:, None])
    raw = rng.normal(size=(9, 96, 2, 2, 16, 2))
    raw[1:3] = raw[1:3, :, :1, :1, :1]
    raw[7] = raw[0, ..., ::-1]
    raw[8] = raw[0]
    diff = raw[..., 0] - raw[..., 1]
    margins = np.empty((13, 48, 2, 2, 16))
    margins[:9] = (diff[:, 0::2] - diff[:, 1::2]) / 2
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    for i, s in enumerate([np.tanh(focus / 2), np.tanh(2 * focus), np.sign(focus)], 9):
        margins[i] = (x - y + s[:, None, None, None] * (x + y)) / 2
    cond = diff[2].copy()
    for j in range(96):
        k = j // 2
        for head in range(8):
            blend = (x[k] - y[k] + alpha[j, head] * (x[k] + y[k])) / 2
            cond[j] += derivative[j, head] * blend
    margins[12] = (cond[0::2] - cond[1::2]) / 2
    packet = {
        "margin": margins,
        "logits": raw,
        "massBase": base,
        "massRead": read,
        "derivative": derivative,
        "alpha": alpha,
        "relationRatio": 0.05 * np.abs(np.tanh(np.repeat(focus, 2) * 2)),
        "valueRatio": np.full((96, 8), 0.05),
        "orthogonality": np.zeros(96),
        "live": np.zeros((4, 3, 2)),
    }
    return history, focus, order, packet, raw[1, :, 0, 0, 0].copy()


class TestPivotVerification(unittest.TestCase):
    def test_independent_rebuild(self):
        row = audit.verify(*fixture())
        self.assertTrue(row["passed"])
        self.assertTrue(row["restored"])
        self.assertEqual(row["changed"], 48 * 2 * 2 * 16)
        self.assertEqual(row["restoreError"], 0)
        self.assertLess(row["marginError"].max(), 1e-12)
        self.assertLess(row["alphaError"], 1e-12)

    def test_bad_values_and_invariants(self):
        for field, value in (
            ("orthogonality", 1.1e-4),
            ("live", 0.00101),
            ("live", -1.0),
            ("alpha", 0.1),
            ("massRead", 1.8),
            ("massBase", -0.05),
            ("derivative", np.nan),
            ("relationRatio", 0.01),
            ("valueRatio", 0),
        ):
            with self.subTest(field=field, value=value):
                batch = fixture()
                batch[3][field].flat[0] = value
                with self.assertRaises(ValueError):
                    audit.verify(*batch)

    def test_balanced_scores_and_conditional(self):
        for arm in range(13):
            with self.subTest(arm=arm):
                batch = fixture()
                batch[3]["margin"][arm, 2, 0, 0, 4] += 0.01
                with self.assertRaises(ValueError):
                    audit.verify(*batch)
        batch = fixture()
        batch[3]["derivative"][3] *= -1
        with self.assertRaises(ValueError):
            audit.verify(*batch)

    def test_reference_positions_and_restoration(self):
        batch = fixture()
        batch[4][2, 0] += 0.01
        with self.assertRaises(ValueError):
            audit.verify(*batch)
        batch = fixture()
        batch[2][0] = 1
        with self.assertRaises(AssertionError):
            audit.verify(*batch)
        for arm in (1, 2, 8):
            with self.subTest(arm=arm):
                batch = fixture()
                # Shift A and B together, which preserves their difference.
                batch[3]["logits"][arm, 4, 1, 1, 15] += 0.001
                with self.assertRaises(AssertionError):
                    audit.verify(*batch)
