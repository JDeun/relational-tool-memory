import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding as b
import torch


class BindingTest(unittest.TestCase):
    def test_individual_match(self):
        model = b.make(42, "grouped")
        inp, q, y = b.batch(model, "grouped")
        idx = b.counterfactual("swap")
        self.assertTrue(torch.equal(y[idx], 1 - y))
        for v in (*inp[:3], q):
            self.assertTrue(torch.equal(v, v[idx]))
        self.assertTrue((inp[-1] != inp[-1][idx]).sum(1).eq(2).all())
        self.assertTrue(torch.equal(inp[2][0], torch.tensor([0.5, 0.5, 0.5, 0.5, 1.0])))
        self.assertTrue(torch.equal(inp[-1][:, 4], inp[-1][idx, 4]))

    def test_relation_only(self):
        model = b.make(5, "grouped")
        inp, q, _ = b.batch(model, "grouped")
        state = model.write_state(*inp)
        p = model.read_state(state, q).sigmoid()[:, 0].detach()
        values, errors = b.intervene(model, state, q, p)
        self.assertLess(max(errors), 1e-12)
        self.assertTrue(torch.equal(values[2], p))
        trace = b.replay(model, p)
        np.testing.assert_allclose(
            trace[:, :3], trace[:, [3, 4, 3]], atol=1e-12, rtol=0
        )
        with self.assertRaises(ArithmeticError):
            b.intervene(model, state._replace(weights=inp[-1].double()), q, p)
