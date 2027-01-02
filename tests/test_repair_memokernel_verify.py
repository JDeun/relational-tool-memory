"""Synthetic R7715 checks with collinear and full-rank evidence."""

import unittest

import numpy as np
import rtm_repair_memokernel_verify as audit


def _fixture():
    # Exactly two identical active columns: (0,3) survives the restriction,
    # (1,3) does not. Each row has signed magnitude 1/16 in those columns.
    u = np.arctanh(0.5) / 16
    signals = np.zeros((4, 2, 1024, 2, 6))
    signals[:, 1] = 3
    truth = np.empty((4, 1024))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = 1 - 2 * (lf ^ a)
            right = 1 - 2 * (rf ^ b)
            signals[w, 0, k::8, 0, :2] = u * left
            signals[w, 0, k::8, 1, 3] = u * right
            truth[w, k::8] = left * right * (1 - 2 * rev)
    old = []
    raw = []
    weights = np.zeros((2, 4, 6, 6))
    margin = np.empty((2, 4, 1024, 4))
    for m, s in enumerate((1, -1)):
        g = np.zeros((4, 19, 1024, 2), np.float32)
        g[:, 0, :, 0] = 4 + 2 * s * truth
        g[:, 1, :, 0] = 3
        g[:, 2, :, 0] = 6
        old.append(
            {"signals": signals, "logits": g, "off": np.tile([5.0, 0.0], (1024, 1))}
        )
        new = signals[:, 0].copy()
        new[:, :64, 0] *= -1
        raw.append({"signals": new})
        # Gram diagonal and off-diagonal both equal 4096/256 = 16.
        weights[m, 0, :2, 3] = s * 512 / 32.1
        weights[m, 1, :2, 3] = 256 / 32.1
        weights[m, 2, 0, 3] = s * 512 / 32.1
        weights[m, 3, 0, 3] = s * 512 / 16.1
        margin[m] = truth[..., None] * np.array(
            [s * 64 / 32.1, 32 / 32.1, s * 32 / 32.1, s * 32 / 16.1]
        )
        margin[m, :, :64] *= -1
    groups = np.repeat(np.array([[1.0, 1, 1, 1], [0, 1, 0, 0]])[:, None], 16, axis=1)
    groups[:, 0] = 1 - groups[:, 0]
    return (
        old,
        raw,
        {"kernel": weights, "margin": margin},
        {"groups": groups, "overall": groups.mean(1)},
    )


class MemoKernelVerify(unittest.TestCase):
    def test_correlated_columns_and_separate_holdout(self):
        old, raw, z, y = _fixture()
        audit.verify(old, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(old, raw, z, dict(y, groups=y["groups"][:, ::-1]))
        z["margin"][0, 1, 2, 0] += 0.0001
        with self.assertRaises(AssertionError):
            audit.verify(old, raw, z, y)

    def test_design_and_fit_against_full_normal_equations(self):
        rng = np.random.default_rng(7715)
        a = rng.normal(0, 0.05, (4, 1024, 2, 6)).astype(np.float32)
        v = 0.5 * np.tanh(a.astype(float) * 16)
        v[:, 1::2, 1] *= -1
        x = np.einsum("wri,wrj->wrij", v[:, :, 0], v[:, :, 1]).reshape(4096, 36)
        np.testing.assert_allclose(audit._design(a), x, rtol=0, atol=1e-15)
        y = rng.normal(size=(4096, 2))
        expected = np.linalg.solve(x.T @ x + 0.1 * np.eye(36), x.T @ y)
        np.testing.assert_allclose(audit._ridge(x, y), expected, rtol=0, atol=1e-12)

    def test_boundary_guard_and_sign_reversal(self):
        x = np.array([1e-12, -1e-12, 0.0])
        y = np.nextafter(x, np.array([1.0, -1.0, 0.0]))
        np.testing.assert_array_equal(audit._choices(x, y), [1, -1, 0])
        with self.assertRaises(AssertionError):
            audit._choices(y, -y)
        with self.assertRaises(AssertionError):
            audit._choices(np.zeros(1), np.array([2e-12]))
        with self.assertRaises(AssertionError):
            audit._choices(np.ones(1), np.array([1.0001]))

    def test_reject_changed_projection_or_replay(self):
        old, raw, z, y = _fixture()
        z["kernel"][0, 2, 1, 3] = 1e-10
        with self.assertRaises(AssertionError):
            audit.verify(old, raw, z, y)
        z["kernel"][0, 2, 1, 3] = 0
        z["margin"][1, 0, 0, 0] += 1e-10
        with self.assertRaises(AssertionError):
            audit.verify(old, raw, z, y)
        with self.assertRaises(ValueError):
            audit.verify(old, raw[:1], z, y)


if __name__ == "__main__":
    unittest.main()
