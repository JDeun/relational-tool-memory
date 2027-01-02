"""R7305. Synthetic diagonal-reader replay with individually oriented pairs."""

import unittest

import numpy as np
from rtm_repair_grounded_check import fit, read
from rtm_repair_queryfit_check import read as query_read
from test_repair_livevalue_run import _fixture


def _sample(seed):
    rng = np.random.default_rng(seed)
    data = _fixture()[0]
    data["index"] = np.column_stack((data["route"], rng.integers(2, size=128)))
    data["historyIndex"] = np.array(list(np.ndindex(8, 2, 2, 2)))
    data["receipt"] *= np.tile(rng.choice([-1, 1], (16, 2)), (1, 2)).ravel()
    hidden = rng.normal(size=(128, 2, 5, 10)).astype(np.float32)
    return data, hidden


def _oriented(data, hidden, receipt):
    """Group the examples using only displayed signs and input IDs."""
    x = hidden.astype(float)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    groups = data["order"] % 2
    sign = receipt[data["order"]][:, None] * np.array([[1], [-1]])
    values = []
    for v in (0, 1):
        mask = groups[:, None] == v
        left = x[:, :, :4][mask & (sign > 0)].reshape(128, 2, -1)
        right = x[:, :, :4][mask & (sign < 0)].reshape(128, 2, -1)
        z = (2 * x[:, :, 4] - left - right) * (left - right) / 2
        norm = np.linalg.norm(z, axis=-1, keepdims=True)
        values.append(np.divide(z, norm, where=norm > 1e-12, out=np.zeros_like(z)))
    return np.stack(values, 2)


class GroundedCheck(unittest.TestCase):
    def setUp(self):
        self.panels = [_sample(7305 + i) for i in range(5)]
        self.data, self.h = self.panels[0]
        self.w = np.linspace(-3, 3, 10)

    def test_fit_has_no_free_intercept(self):
        x, y = [], []
        for data, hidden in self.panels:
            x.append(_oriented(data, hidden, data["receipt"]).reshape(-1, 10))
            target = (1 - 2 * data["index"][:, 2:3]) * np.array([1, -1])
            y.append(np.repeat(target.ravel(), 2))
        x.append(np.sqrt(8) * np.eye(10))
        y.append(np.zeros(10))
        expected = np.linalg.lstsq(np.vstack(x), np.concatenate(y), rcond=None)[0]
        actual = fit(self.panels)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        inverted = [({**d, "receipt": -d["receipt"]}, h) for d, h in self.panels]
        np.testing.assert_allclose(fit(inverted), -actual, atol=1e-12, rtol=0)

    def test_both_depths_and_all_orientations(self):
        result = read(self.data, self.h, self.w)
        rng = np.random.default_rng(7305)
        old = query_read(self.data, self.h, rng.normal(size=(64, 3, 10)), np.eye(10)[0])
        for key in ("drop", "labels", "receipt", "part", "case"):
            np.testing.assert_allclose(result[key], old[key], atol=1e-12, rtol=0)
        self.assertEqual(result["learned"].shape, (23, 128, 2, 2))
        middle = [0] * 9 + [1] * 4 + [-1] * 4 + [0] * 4 + [1] * 2
        for stage, sign in enumerate(middle):
            x = _oriented(self.data, self.h, old["receipt"][stage])
            pred = (x @ self.w).clip(-1, 1)
            base = old["signal"][stage]
            extra = pred.mean(-1, keepdims=True) * (1 - abs(base))
            signal = base + extra if 17 <= stage <= 20 else base
            for key, expected in (
                ("learned", pred),
                ("extra", extra),
                ("mid", sign * extra),
                ("signal", signal),
            ):
                np.testing.assert_allclose(result[key][stage], expected, atol=1e-12)
        self.assertTrue((abs(result["learned"]) == 1).any())
        self.assertGreater(abs(result["extra"][0]).max(), 0)
        self.assertTrue((abs(result["signal"]) <= 1 + 1e-12).all())

    def test_no_target_or_display_leak(self):
        result = read(self.data, self.h, self.w)
        self.data["index"] = self.data["index"][:, :2]
        hidden = self.h.copy()
        hidden[:, 1] = hidden[:, 1, 4:5]
        fresh = read(self.data, hidden, self.w)
        self.assertFalse(fresh["learned"][:, :, 1].any())
        for key in ("learned", "extra", "mid", "signal"):
            np.testing.assert_allclose(result[key][:, :, 0], fresh[key][:, :, 0])
            np.testing.assert_array_equal(result[key][22], result[key][9])

    def test_bad_shapes_and_empty_contrasts(self):
        with self.assertRaises(ValueError):
            fit(self.panels[:4])
        with self.assertRaises(ValueError):
            read(self.data, self.h, self.w[:-1])
        with self.assertRaises(ValueError):
            read(self.data, self.h, self.w * np.nan)
        constant = [(data, np.ones_like(h)) for data, h in self.panels]
        self.assertFalse(fit(constant).any())
        with self.assertRaises(ValueError):
            read(self.data, np.zeros_like(self.h), self.w)
