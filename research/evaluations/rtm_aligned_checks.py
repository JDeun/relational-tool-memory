"""Evidence alignment, leakage and original training path regression tests."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_aligned_evidence as aligned
import torch


class WithinQuery(unittest.TestCase):
    def test_state_not_modified(self):
        prior = torch.tensor([0.3, 0.7], dtype=torch.float64)
        model = aligned.states.budget.history.ret.rel.learn.FIXED(prior, prior)
        base = torch.softmax(
            torch.arange(32, dtype=torch.float64).reshape(2, 16) / 10, dim=-1
        )
        for _ in range(9):
            aligned.credit.factor(model, base, base, 1, None, None)
        snapshot = deepcopy(model)
        before = aligned.before(model, base)
        for name in ("fixed", "waiting", "active"):
            self.assertTrue(torch.equal(getattr(model, name), getattr(snapshot, name)))
        masked = aligned.credit.factor(snapshot, base, base, 1, None, None)
        torch.testing.assert_close(before, masked, atol=1e-12, rtol=0)

    def test_time_indices(self):
        rng = np.random.default_rng(981)
        a, c = (
            rng.dirichlet(np.ones(6), size=128).reshape(2, 64, 3, 2) for _ in range(2)
        )
        old, now = aligned.direct.fit.inputs([{"x": a.tolist()}], "cpu")
        aligned_input, _ = aligned.direct.fit.inputs(
            [{"x": a.tolist(), "before": c.tolist()}], "cpu"
        )
        for i in range(128):
            self.assertTrue(torch.equal(old[i], now[i - 1 if i % 64 else i]))
            expected = (
                torch.tensor(c.reshape(128, 3, 2)[i], dtype=torch.float32)
                if i % 64
                else now[i]
            )
            self.assertTrue(torch.equal(expected, aligned_input[i]))

    def test_cross_term(self):
        x = np.array([[[[0.0, 1.0]], [[0.5, 0.5]]]])
        p = np.array([[[[0.0, 1.0]], [[1.0, 0.0]]]])
        ctx = np.zeros((1, 2, 3))
        stat = aligned.energy(x, p, ctx)["same"]
        self.assertEqual(stat["cross"], -2.0)
        self.assertEqual(stat["total"], 0.5)

    def test_signed_input_versions(self):
        from unittest.mock import patch

        import rtm_aligned_internal as internal

        train = internal.engine.train
        self.assertEqual(train.ALIGNED, internal.aligned.INPUT)
        for run, key in [(911, train.DIGEST), (982, train.ALIGNED)]:
            held = {"version": 827, "x": []}
            if run == 982:
                held["before"] = []
            data = {"run": run, "sets": [{}] * 4 + [held]}
            with patch.object(train.write.projection, "digest", return_value=key):
                self.assertEqual(train.validate_inputs(data), (run + 1, key))
                held["y"] = []
                with self.assertRaises(AssertionError):
                    train.validate_inputs(data)
            with self.assertRaises(AssertionError):
                train.validate_inputs(data)

    def test_run_mismatch(self):
        import rtm_aligned_internal as internal

        for run, other in [(912, 983), (983, 912)]:
            with self.assertRaises(AssertionError):
                internal.engine.validate({"run": other}, "test", "test", run=run)
