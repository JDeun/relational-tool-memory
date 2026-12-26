import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_audit as trial


class LayoutAuditTest(unittest.TestCase):
    def test_ablation_readouts(self):
        w = {"param_1_hidden_3": np.eye(4), "param_1_hidden_4": np.zeros(4)}
        x = np.array([[0.0, -2.0, -2.0, -2.0], [np.log(3), 3.0, 3.0, 3.0]])
        for k in ("hidden", "reset", "cut"):
            p = trial.logits(x, w, 1, k)
            np.testing.assert_allclose(p[:, 0], [0.5, 0.75])
            np.testing.assert_allclose(p[:, 1:], 1 / 3)

    def test_seed_order(self):
        x = {f"predictions_{i}": np.full((6, 3, 4), i) for i in (2, 0, 1)}
        np.testing.assert_array_equal(trial.forecasts(x)[:, 0, 0, 0], np.arange(3))

    def test_guards(self):
        record = {
            "source": "a",
            "live": {"revision": "x", "ordinary": [6, 0]},
            "correction": [{}] * 3,
        }
        meta = {"raw": "a", "live": {"revision": "x"}}
        for shape in ((2, 6, 2), (3, 6, 2)):
            with self.assertRaises(ValueError):
                trial.audit(
                    {**record, "originalErrors": np.full(shape, 1.0e-4)}, {}, meta, {}
                )
        with self.assertRaises(ValueError):
            trial.audit({**record, "source": "b"}, {}, meta, {})
