"""Synthetic calibration and one-question controls for R7758."""

import unittest

import numpy as np
import rtm_repair_memoresidual_verify as audit
from test_repair_memocontext_verify import _fixture as previous


def _fixture():
    d, weights, old, raw, z, y = previous()
    training = [old, [], []]
    sign = np.empty((4, 1024, 2))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (lf, rf, _) in enumerate(np.ndindex(2, 2, 2)):
            sign[w, k::8] = [1 - 2 * (a ^ lf), 1 - 2 * (b ^ rf)]
    magnitude = np.tile(np.arange(1, 17), 64)
    for m, r in enumerate(raw):
        # Three groups of 64 tasks with normalized embeddings (1,0),
        # (0,1), (0,-1). Their centered Gram matrix is diagonal.
        old[m]["h"] = np.column_stack([magnitude, np.zeros(1024)])
        first = np.array([0.25, 0, 0.25])
        second = (1 - 2 * m) * np.array([0.125, 0.25, -0.25])
        third = (1 - 2 * m) * np.array([0.375, -0.25, 0.125])
        for i, value in enumerate((second, third), 1):
            h = np.column_stack([np.zeros(1024), (3 - 2 * i) * magnitude])
            signals = np.zeros((4, 1024, 2, 6))
            signals[..., :3] = 2.0
            signals[..., 3:] = sign[..., None] * np.arctanh(value) / 16
            training[i].append({"h": h, "signals": signals})
        center = np.array([1 / 3, 0.0])
        coef = np.vstack(
            [
                64 * (2 * first - second - third) / (3 * (128 / 3 + 0.125)),
                64 * (second - third) / (128 + 0.125),
            ]
        )
        d[f"center{m}"] = center
        d[f"coef{m}"] = coef
        # The base metric uses only hidden coordinate zero. Changing the
        # other coordinate's sign isolates the new residual pathway.
        h = r["h"]
        h[64:192, 1] *= -1
        h[640:704, 1] *= -1
        active = 1 + 0.5 * np.tanh(4 * ((h / np.sqrt(2) - center) @ coef))
        shifts = (
            np.ones_like(active),
            np.roll(active, 512, axis=0),
            np.roll(active.reshape(2, 512, 3), 64, axis=1).reshape(1024, 3),
        )
        gain = np.stack([active, *shifts]).astype(np.float32)
        delta = abs(gain[0] - gain[1:])
        r["gain"] = gain
        r["weightDifference"] = np.stack([delta.mean(2), delta.max(2)], -1)
        relation = r["signals"][..., 3:].copy()
        scaled = relation[:, None] * gain[None, :, :, None, :]
        r["signals"][..., 3:] = scaled[:, 0]
        r["contextSignal"] = scaled[:, 1:]
        target = z["vote"][m, ..., 11]
        for k in range(4):
            e = abs(scaled[:, k].astype(float))
            pair = 0.25 * np.tanh(16 * e[:, :, 0, 2]) * np.tanh(16 * e[:, :, 1, 0])
            for j in range(2):
                col = 18 + j if not k else 26 + k + 3 * j
                z["margins"][m, ..., col] = target * pair * z["kernel"][m, j, 2, 0]
            if k:
                z["margins"][m, ..., 32 + k] = target * e.sum(-1).prod(-1)
    return d, weights, training, raw, z, y


class MemoResidualVerify(unittest.TestCase):
    def test_svd_and_all_readouts(self):
        d, weights, training, raw, z, y = _fixture()
        audit.verify(d, weights, training, raw, z, y)
        z["margins"][0, 2, 99, 30] += 0.02
        with self.assertRaises(AssertionError):
            audit.verify(d, weights, training, raw, z, y)

    def test_require_both_side_labels_and_prior_panels(self):
        d, weights, training, raw, z, y = _fixture()
        d["coef1"][0, 1] += 0.02
        with self.assertRaises(AssertionError):
            audit.verify(d, weights, training, raw, z, y)
        training[1][0]["signals"][:, :, 0, 3:] *= -1
        with self.assertRaises(AssertionError):
            audit._check_context(
                d, 0, weights[0], [pair[0] for pair in training], raw[0]
            )
        with self.assertRaises(ValueError):
            audit.verify(d, weights, training[:2], raw, z, y)

    def test_detect_incorrect_permutations_and_modified_signals(self):
        d, source, training, raw, _, _ = _fixture()
        r = raw[0]
        args = (d, 0, source[0], [pair[0] for pair in training], r)
        saved = r["gain"].copy()
        r["gain"][3] = np.roll(r["gain"][0], 64, axis=0)
        with self.assertRaises(AssertionError):
            audit._check_context(*args)
        r["gain"] = saved
        r["contextSignal"][0, 1, 3, 1, 2] += 0.01
        with self.assertRaises(AssertionError):
            audit._check_context(*args)

    def test_fit_uses_task_means_and_matches_dual_formula(self):
        rng = np.random.default_rng(7758)
        panels = []
        xs, ys = [], []
        for _ in range(3):
            h = rng.normal(size=(1024, 9))
            e = rng.normal(scale=0.1, size=(4, 1024, 2, 6))
            panels.append({"h": h, "signals": e})
            xs.append(
                (h / np.linalg.norm(h, axis=1, keepdims=True))
                .reshape(64, 16, 9)
                .mean(1)
            )
            targets = np.zeros((64, 3))
            for w, (a, b) in enumerate(np.ndindex(2, 2)):
                for k, (lf, rf, _) in enumerate(np.ndindex(2, 2, 2)):
                    term = np.tanh(16 * e[w, k::8, :, 3:])
                    signed = (1 - 2 * (lf ^ a)) * term[:, 0] + (
                        1 - 2 * (rf ^ b)
                    ) * term[:, 1]
                    targets += signed.reshape(64, 2, 3).sum(1) / 128
            ys.append(targets)
        center, coef = audit._fit(panels, 9)
        x, y = np.vstack(xs), np.vstack(ys)
        np.testing.assert_allclose(center, x.mean(0), atol=1e-13, rtol=0)
        x -= x.mean(0)
        expected = x.T @ np.linalg.solve(x @ x.T + 0.125 * np.eye(192), y - y.mean(0))
        np.testing.assert_allclose(coef, expected, atol=1e-12, rtol=0)
        panels[2]["h"][0] = 0
        with self.assertRaises(ValueError):
            audit._fit(panels, 9)


if __name__ == "__main__":
    unittest.main()
