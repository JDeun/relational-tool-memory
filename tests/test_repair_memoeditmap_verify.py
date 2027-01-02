"""Synthetic R7776 checks with exact regression coefficients and clipped edits."""

import unittest

import numpy as np
import rtm_repair_memoeditmap_verify as audit
from test_repair_memocontext_verify import _fixture as previous


def _fixture():
    d, weights, old, raw, base, y = previous()
    # Separate old panels activate the last text and first numeric features.
    # The two diagonal ridge coefficients are 128/(32+1) and 256/(128+1).
    train = np.zeros((4, 64, 2, 2, 10))
    train[:2, :, :, :, 5] = [0.25, -0.25]
    train[2:, :, :, :, 6] = [0.50, -0.50]
    coef = np.zeros(10)
    coef[5:7] = [128 / 33, 256 / 129]
    parts = np.empty((64, 2, 2, 2))
    parts[:, 0] = [[1.2, -0.6], [-1.15, 0.5]]
    parts[:, 1] = [[0.75, 0.75], [-0.5, -0.1]]
    parts[:4, 0] = [[-0.125, -0.125], [0.125, 0.125]]
    parts[4:8, 0] = 0
    edit = np.zeros((64, 2, 2, 10))
    edit[..., 5:7] = parts / coef[5:7]
    d.update(training=train, coef=coef, edit=edit)
    logit = np.empty((4, 1024, 2, 2))
    direct = np.empty((4, 1024))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = np.repeat(parts[:, 0, a], 2, axis=0) * (1 - 2 * lf)
            right = np.repeat(parts[:, 1, b], 2, axis=0) * (1 - 2 * rf)
            logit[w, k::8, 0] = left
            logit[w, k::8, 1] = right
            l = np.clip(left[:, 0] + left[:, 1], -1, 1)
            r = np.clip(right[:, 0] + right[:, 1], -1, 1)
            direct[w, k::8] = l * r * (1 - 2 * rev)
    margins = np.concatenate(
        [base["margins"], np.stack([direct, direct])[..., None]], -1
    )
    vote = np.concatenate(
        [base["vote"], np.sign(margins[..., 36:]).astype(np.int8)], -1
    )
    for m, r in enumerate(raw):
        text, numeric = logit.astype(np.float32).transpose(3, 0, 1, 2)
        e = r["signals"][..., 3:].copy()
        primary = e + 0.08 * np.clip(text + numeric, -1, 1)[..., None]
        char = e + 0.08 * np.clip(text, -1, 1)[..., None]
        number = e + 0.08 * np.clip(numeric, -1, 1)[..., None]
        r["signals"][..., 3:] = primary
        r["contextSignal"] = np.stack([e, char, number], 1)
        r["editLogit"] = logit.astype(np.float32)
        r["editCoef"] = coef.astype(np.float32)
        # The synthetic previous panel's fitted matrices have just one
        # nonzero entry. No control reverses the total on either tool.
        target = vote[m, ..., 11]
        for c, signal in enumerate((primary, e, char, number)):
            values = signal.astype(float)
            left = np.tanh(16 * abs(values[:, :, 0, 2]))
            right = np.tanh(16 * abs(values[:, :, 1, 0]))
            for j in range(2):
                col = 18 + j if not c else 26 + c + 3 * j
                margins[m, ..., col] = (
                    target * 0.25 * left * right * base["kernel"][m, j, 2, 0]
                )
            if c:
                margins[m, ..., 32 + c] = target * abs(values.sum(-1)).prod(-1)
    z = {"kernel": base["kernel"], "vote": vote, "margins": margins}
    extra = {
        "groups": np.array([[0, 0.5] + [1] * 14] * 2),
        "domain": np.array([[6.5 / 8, 1]] * 2),
        "language": np.full((2, 2), 14.5 / 16),
        "overall": np.full(2, 14.5 / 16),
    }
    y = {k: np.concatenate([v, extra[k][..., None]], -1) for k, v in y.items()}
    return d, weights, old, raw, z, y


class MemoEditMapVerify(unittest.TestCase):
    def test_complete_synthetic_replay(self):
        d, weights, old, raw, z, y = _fixture()
        audit.verify(d, weights, old, raw, z, y)
        z["margins"][0, 0, 128, 36] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, weights, old, raw, z, y)

    def test_sum_before_clipping_and_independent_rule_selection(self):
        d, _, _, raw, _, _ = _fixture()
        scores, direct = audit._predictions(d)
        np.testing.assert_allclose(scores, raw[0]["editLogit"], atol=1e-7)
        # At this item the left parts sum to .6, the right parts to
        # 1.5 (clipped to 1). The second display only changes the answer.
        np.testing.assert_allclose(
            direct[:, 128], [0.6, -0.36, -0.65, 0.39], atol=1e-12
        )
        np.testing.assert_array_equal(scores[:, 128], scores[:, 129])
        np.testing.assert_array_equal(direct[:, 128], -direct[:, 129])
        np.testing.assert_array_equal(direct[:, 128], -direct[:, 130])
        np.testing.assert_array_equal(direct[:, 64:128], 0)

    def test_reject_swapped_controls_and_early_clipping(self):
        d, weights, _, raw, _, _ = _fixture()
        scores, _ = audit._predictions(d)
        r = raw[0]
        r["contextSignal"] = r["contextSignal"][:, [0, 2, 1]]
        with self.assertRaises(AssertionError):
            audit._check_context(d, weights[0], r, scores)
        r["contextSignal"] = r["contextSignal"][:, [0, 2, 1]]
        r["signals"][0, 128, 0, 3:] = r["contextSignal"][0, 0, 128, 0] + 0.08 * 0.4
        with self.assertRaises(AssertionError):
            audit._check_context(d, weights[0], r, scores)

    def test_reject_changed_checkpoint_or_parts(self):
        d, weights, _, raw, _, _ = _fixture()
        scores, _ = audit._predictions(d)
        raw[0]["editCoef"][6] += 0.015
        raw[1]["editLogit"][0, 17, 0, 0] += 0.25
        for m in (0, 1):
            with self.assertRaises(AssertionError):
                audit._check_context(d, weights[m], raw[m], scores)

    def test_full_rank_design_and_no_training_leakage(self):
        rng = np.random.default_rng(7776)
        data = rng.uniform(-1, 1, (4, 64, 2, 2, 10))
        x = data.reshape(-1, 10)
        expected = np.linalg.solve(x.T @ x + np.eye(10), x[::2].sum(0) - x[1::2].sum(0))
        np.testing.assert_allclose(audit._refit(data), expected, atol=1e-12, rtol=0)
        d, *_ = _fixture()
        d["coef"][5] += 1e-5
        with self.assertRaises(AssertionError):
            audit._predictions(d)
        with self.assertRaises(ValueError):
            audit._refit(data[:3])


if __name__ == "__main__":
    unittest.main()
