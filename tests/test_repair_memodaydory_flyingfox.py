import json
import unittest
from itertools import product

import rtm_repair_memodaydory_flyingfox as x
import torch


class FlyingfoxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x.o.t.setup()
        cls.env = x.m.schedule(9311001, 1)[0]
        cls.stack = x.o.t.make(cls.env["net"])
        cls.history = x.m.History(
            torch.tensor([0, 0, 0, 1, 1]).expand(4, -1),
            torch.tensor(
                [
                    [1, -1, 1, -1, 1],
                    [1, 1, 1, -1, -1],
                    [-1, -1, -1, 1, 1],
                    [1, -1, -1, -1, -1],
                ],
                dtype=x.D,
            ),
        )
        h = torch.arange(32, dtype=x.D).reshape(4, 8).sin()
        cls.data = x.d.Inputs(h, torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=x.D))

    def test_exact_counters_and_epsilon_difference(self):
        expected = torch.tensor(
            [[1.0, 0.0], [3.0, -2.0], [-3.0, 2.0], [-1.0, -2.0]], dtype=x.D
        )
        state = x.scan(self.history)
        self.assertTrue(x.f.equal(x.counters(state), expected))
        self.assertTrue(x.f.equal(state, x.scan(self.history.reverse())))
        self.assertTrue(x.f.equal(x.direct(self.history), expected))
        self.assertEqual(state.shape, (4, 1, 3, 2))
        self.assertEqual(state[:, :, :, 1].count_nonzero(), 0)
        self.assertEqual(state[:, :, 2].count_nonzero(), 0)
        self.assertFalse(x.f.equal(state, x.scan(self.history, epsilon=True)))

    def test_single_edit_without_full_history(self):
        state = x.scan(self.history)
        for i in (0, 2, 4):
            device = self.history.device[:, i]
            old = self.history.value[:, i]
            updated = x.replace(state, device, old, -old)
            self.assertTrue(x.f.equal(updated, x.scan(self.history.edit(i))))
            self.assertTrue(x.f.equal(state, x.replace(updated, device, -old, old)))

    def test_integrate_constant_device_flips(self):
        expected = []
        for reports in self.history.value.tolist():
            signed = total = 0
            for latent, d0, d1 in product((-1, 1), repeat=3):
                mass = (11 if d0 > 0 else 5) * (15 if d1 > 0 else 1)
                for i, r in enumerate(reports):
                    mass *= 7 if r == latent * (d0 if i < 3 else d1) else 1
                signed += latent * mass
                total += mass
            expected.append(signed / total)
        self.assertTrue(
            torch.equal(x.posterior(self.history), torch.tensor(expected, dtype=x.D))
        )
        self.assertTrue(
            torch.equal(x.posterior(self.history), x.posterior(self.history.reverse()))
        )

    def test_separate_gradients_and_initialization(self):
        params = x.initialize(self.env)
        self.assertEqual(params["sequence_encoder"].numel(), 37)
        self.assertTrue(torch.equal(params["sequence_uv"], params["native_uv"]))
        self.assertEqual(len(params), len({v.data_ptr() for v in params.values()}))
        for k in x.m.LEARNED:
            self.assertTrue((params[k + "_encoder"] == 0.5).all())
        clean = x.d.route(self.stack, self.data)
        feat = x.prepare(self.data, self.history, clean)
        logits = x.scores(self.stack, feat, params)
        y = torch.tensor([1.0, 1.0, -1.0, 1.0], dtype=x.D)
        expected = torch.autograd.grad(
            x.d.loss(logits["native"], y), params["native_encoder"], retain_graph=True
        )[0]
        sum(x.d.loss(v, y) for v in logits.values()).backward()
        torch.testing.assert_close(
            params["native_encoder"].grad, expected, atol=0.0, rtol=0.0
        )
        for k, v in params.items():
            self.assertGreater(float(v.grad.abs().max()), 0.0, k)

    def test_literal_projection_and_reversal(self):
        normal, reverse, audit = x.commit(
            self.stack, self.data, self.history, x.initialize(self.env)
        )
        for name in normal:
            if name != "sequence":
                self.assertTrue(x.f.equal(normal[name], reverse[name]))
        self.assertTrue(x.f.equal(normal["native"], normal["direct"]))
        self.assertEqual(audit["incremental_restored"], 4)
        self.assertEqual(audit["ordinary_preserved"], 4)
        self.assertEqual(audit["reverse_state_changes"], 0)
        self.assertGreater(audit["epsilon_order_state"]["maximum"], 0)
        self.assertEqual(audit["direct_error"]["coefficient"]["maximum"], 0.0)
        json.dumps(audit, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
