"""Synthetic checks for R7299 cross-panel training and length contrasts."""

import unittest

import numpy as np
from rtm_repair_spancheck_audit import _panel, rebuild
from test_repair_livevalue_run import _fixture


def _synthetic(seed):
    rng = np.random.default_rng(seed)
    data = _fixture()[0]
    data["index"] = np.column_stack((data["route"], rng.integers(2, size=128)))
    data["historyIndex"] = np.array(list(np.ndindex(8, 2, 2, 2)))
    signs = rng.choice([-1, 1], size=(16, 2))
    data["receipt"] = np.column_stack((signs, -signs)).ravel()
    v = rng.normal(size=(16, 4, 4, 10))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    data["gram"] = v @ v.swapaxes(-1, -2)
    data["cross"] = rng.uniform(-0.7, 0.7, (128, 4, 4))
    data["historyExample"] = np.array(
        [("text", word) for word in ("가", "abcdef", "나", "비") * 16]
    )
    data["example"] = np.array([("input", "마" * (i % 9)) for i in range(128)])
    hidden = rng.normal(size=(128, 2, 5, 8)).astype(np.float32)
    return data, hidden


class SpanAudit(unittest.TestCase):
    def setUp(self):
        self.panels = [_synthetic(7299 + i) for i in range(5)]

    def test_length_contrast(self):
        data, h = self.panels[0]
        x, part, equal = _panel(data, h)
        self.assertTrue(equal[:, 0].all())
        self.assertFalse(equal[:, 1].any())
        self.assertFalse(x[..., 0, 7].any())
        for t, display in np.ndindex(128, 2):
            g, lang = data["route"][t]
            label = data["receipt"][8 * g + 4 * lang + 1]
            value = part[t, display, 1]
            signed = 0 if abs(value) <= 1e-12 else np.sign(value)
            ratio = np.clip((2 * (t % 9) - 7) / 5, -1, 1)
            self.assertAlmostEqual(
                x[t, display, 1, 7], ratio * label * (-1) ** display * signed
            )
        other = _panel({**data, "receipt": -data["receipt"]}, h)
        np.testing.assert_array_equal(other[0], x)
        np.testing.assert_array_equal(other[1], -part)

    def test_independent_ridge_and_filtering(self):
        f = rebuild(self.panels)
        self.assertEqual(f["u"].shape, (5, 128, 2, 2, 9))
        self.assertEqual(f["part"].shape, (5, 128, 2, 2))
        self.assertEqual(f["equal"].shape, (5, 128, 2))
        self.assertEqual(f["equal"].dtype, bool)
        self.assertEqual(f["beta"].shape, (5, 9, 8))
        rows = np.stack([_panel(*item)[0] for item in self.panels])
        labels = np.stack([1 - 2 * d["index"][:, 2] for d, _ in self.panels])
        vote = np.where(abs(f["part"]) > 1e-12, np.sign(f["part"]), 0)
        y = (1 + vote * labels[:, :, None, None] * np.array([[1], [-1]])) / 2
        for held in range(5):
            for m in range(9):
                keep = np.broadcast_to(
                    (np.arange(5) != held)[:, None, None, None], y.shape
                ).copy()
                if m in (7, 8):
                    keep &= f["equal"][:, :, None] == (m == 7)
                design = rows[keep]
                if m <= 1:
                    design[:, 3 : 8 - m] = 0
                else:
                    design[:, 7] = 0
                    if 3 <= m <= 6:
                        design[:, m] = 0
                normal = design.T @ design + np.diag([0] + [8] * 7)
                expected = np.linalg.solve(normal, design.T @ y[keep])
                np.testing.assert_allclose(f["beta"][held, m], expected, atol=1e-11)
                np.testing.assert_allclose(
                    f["u"][held, ..., m], (rows[held] @ expected).clip(0, 1), atol=1e-11
                )

    def test_excluded_outcome_and_ties(self):
        before = rebuild(self.panels)
        self.panels[0][0]["index"][:, 2] ^= 1
        after = rebuild(self.panels)
        for name in before:
            np.testing.assert_array_equal(before[name][0], after[name][0])
        constant = rebuild([(d, np.ones_like(h)) for d, h in self.panels])
        np.testing.assert_allclose(constant["u"], 0.5, atol=1e-12)

    def test_incomplete_inputs(self):
        with self.assertRaises(ValueError):
            rebuild(self.panels[:-1])
        for data, _ in self.panels:
            data["historyExample"][:, 1] = "x"
        with self.assertRaisesRegex(ValueError, "stratum"):
            rebuild(self.panels)
