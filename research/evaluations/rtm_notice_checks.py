"""Counterfactual notice pairing and held-out evaluation invariants."""

import unittest

import numpy as np
import rtm_notice_trial as trial


class NoticeChecks(unittest.TestCase):
    def test_weights(self):
        scores = np.arange(32, dtype=float).reshape(2, 2, 4, 2)
        for accuracy in (0.0, 0.3, 0.9, 1.0):
            expected = (
                sum((accuracy if h == s else 1 - accuracy) * scores[:, s, :, h] for h in (0, 1) for s in (0, 1)) / 2
            )
            np.testing.assert_allclose(trial.cue.average(scores, accuracy), expected, rtol=0, atol=1e-12)

    def test_notice_applied_once(self):
        odds = np.array([2.0, 5.0, 0.2, 0.1])
        p = odds / (1 + odds)
        for rate in (0.1, 0.5, 0.9):
            x = trial.cue.update(p, rate)
            np.testing.assert_allclose(x / (1 - x), odds * rate / (1 - rate), rtol=1e-12)

    def test_labels_and_ablation(self):
        rng = np.random.default_rng(79101)
        shape = (3, *trial.SHAPE)
        a, b, r = rng.random((3, *shape))
        y = rng.integers(0, 2, (3, 32, 8))
        raw = rng.random((*shape, 3))
        on = rng.normal(size=(*shape, 4))
        v, _ = trial.predictions(a, b, r, y, raw, on, on, 0)
        np.testing.assert_array_equal(v["internal"], v["off"])
        y[0] = 1 - y[0]
        after, _ = trial.predictions(a, b, r, y, raw, on, on, 0)
        for k in v:
            np.testing.assert_array_equal(v[k], after[k])
            self.assertTrue((v[k] >= np.minimum(a[0], b[0]) - 1e-12).all())
            self.assertTrue((v[k] <= np.maximum(a[0], b[0]) + 1e-12).all())

    def test_disjoint_text_templates(self):
        names = [n for pairs in trial.infer.NOTES.values() for pair in pairs for n in pair]
        self.assertEqual(len(names), len(set(names)))
        rows = trial.infer.inputs()
        for pos in range(0, len(rows), 2):
            c, n, m = rows[pos]
            context, other, joint = rows[pos + 1]
            self.assertEqual((c, m), (context, joint))
            self.assertNotEqual(n, other)


if __name__ == "__main__":
    unittest.main()
