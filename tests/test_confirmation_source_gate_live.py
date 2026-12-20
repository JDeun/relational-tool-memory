import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_live as m
import torch
from test_confirmation_source_gate_layer import Reader


class TestWriteGate(unittest.TestCase):
    def test_gate_target_is_observed_probability_to_fourth_power(self):
        p = torch.tensor(
            [[[0.1, 0.6, 0.3], [0.2, 0.2, 0.6], [0.7, 0.1, 0.2]]], dtype=m.FP
        )
        expected = (0.5 * (0.2**4) + 0.7**4) / (0.1**4 + 0.2**4 + 0.7**4)
        self.assertAlmostEqual(
            m.soft_target(p.log(), torch.tensor([0])).item(), expected
        )

    def test_lag_resets_per_flow_and_request_type(self):
        x = torch.zeros(7, 2, 8, dtype=m.FP)
        x[:, 1, 4] = torch.tensor([1, -1, 1, -1, 1, 1, -1])
        self.assertEqual(m.previous(x, 4).tolist(), [-1, -1, 0, 1, -1, 4, -1])

    def test_full_fit_predict_and_controls(self):
        x = torch.linspace(-1, 1, 39 * 16, dtype=m.FP).reshape(39, 2, 8)
        x[:, 1, 4] = 1
        params = [[p.detach() for p in m.live.initialize(i)] for i in range(5)]
        reader = Reader()
        steps, data = m.fit(
            reader, x, torch.arange(len(x)) % 3, params, m.live.SEEDS[0]
        )
        self.assertEqual(data["history"].shape, (7, 96, 2))
        out = m.predict(reader, (x, m.live._swap(x), x.clone()), params, steps, 18)
        self.assertEqual(out["logits"].shape, (39, 14, 3))
        np.testing.assert_array_equal(out["g"][[0, 18], 11], 0.5)
        np.testing.assert_array_equal(out["g"][1:18, 11], out["g"][:17, 0])
        np.testing.assert_array_equal(out["second"][:, 7], 0)
        np.testing.assert_allclose(
            out["logits"][:, 8:11], data["trainLogits"][:, 0], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(out["writes"][:, 0], out["writes"][:, -1])
