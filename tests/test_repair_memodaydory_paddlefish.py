import json
import math
import unittest
from itertools import product

import rtm_repair_memodaydory_paddlefish as p
import torch


def conditional_mean(tags, observations):
    """Integrate the devices separately for each pair of tool polarities."""
    numerator = denominator = 0
    for old, now in product((-1, 1), repeat=2):
        mass = 3 if old == now else 1
        for device, prior in enumerate(((5, 11), (1, 15))):
            likelihood = 0
            for switch, w in zip((-1, 1), prior, strict=True):
                for tag, v in zip(tags, observations, strict=True):
                    if tag % 2 == device and (old, now, 1)[tag // 2] * switch == v:
                        w *= 7
                likelihood += w
            mass *= likelihood
        numerator += mass * now
        denominator += mass
    return numerator / denominator


class PaddlefishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.o.t.setup()
        cls.env = p.schedule(9312001, 1)[0]
        cls.stack = p.o.t.make(cls.env["net"])
        tags = torch.tensor([0, 0, 1, 2, 3, 5]).expand(4, -1)
        values = torch.tensor(
            [
                [1, 1, -1, 1, -1, 1],
                [1, -1, 1, -1, 1, -1],
                [-1, -1, 1, 1, -1, 1],
                [-1, 1, -1, -1, 1, 1],
            ],
            dtype=p.D,
        )
        cls.history = p.m.History(tags, values)
        x = torch.arange(32, dtype=p.D).reshape(4, 8).sin()
        cls.data = p.d.Inputs(x, torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=p.D))

    def test_selected_cell_only_and_permutation(self):
        state = p.scan(self.history)
        self.assertEqual(state[0, 0].tolist(), [[2.0, -1.0], [1.0, -1.0], [0.0, 1.0]])
        self.assertTrue(p.f.equal(state.flatten(1), p.direct(self.history)))
        perm = [5, 1, 3, 2, 4, 0]
        shuffled = p.m.History(
            self.history.device[:, perm], self.history.value[:, perm]
        )
        self.assertTrue(p.f.equal(p.scan(shuffled), state))
        extra = p.add(state, torch.zeros(4, dtype=torch.long), self.history.value[:, 0])
        self.assertTrue(p.f.equal(state[:, :, :, 1], extra[:, :, :, 1]))
        self.assertTrue(p.f.equal(state[:, :, 1:], extra[:, :, 1:]))

    def test_posterior_fixed_switches_and_transition(self):
        values = [
            conditional_mean(t, y)
            for t, y in zip(
                self.history.device.tolist(), self.history.value.tolist(), strict=True
            )
        ]
        expected = torch.tensor(values, dtype=p.D)
        self.assertTrue(p.f.equal(p.posterior(self.history), expected))
        self.assertTrue(p.f.equal(p.posterior(self.history.reverse()), expected))

    def test_inputs_and_biases(self):
        a = p.direct(self.history)
        self.assertEqual(
            p.compress(a, "merged")[0].tolist(), [3.0, -2.0, 0.0, 0.0, 0.0, 1.0]
        )
        self.assertEqual(
            p.compress(a, "recent")[0].tolist(), [0.0, 0.0, 1.0, -1.0, 0.0, 1.0]
        )
        weights = torch.zeros(p.ENCODER_SIZE, dtype=p.D)
        weights[0] = 0.25
        weights[48] = 0.125
        weights[56] = 0.5
        weights[64] = -0.25
        self.assertAlmostEqual(
            float(p.encode(a, weights)[0]), math.tanh(0.5 * math.tanh(0.625) - 0.25)
        )

    def test_independent_gradients(self):
        params = p.initialize(self.env)
        self.assertTrue(torch.equal(params["native_encoder"], params["recent_encoder"]))
        self.assertEqual(len(params), len({v.data_ptr() for v in params.values()}))
        clean = p.d.route(self.stack, self.data)
        feats = p.prepare(self.data, self.history, clean)
        out = p.scores(self.stack, feats, params)
        target = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=p.D)
        expected = torch.autograd.grad(
            p.d.loss(out["native"], target), params["native_encoder"], retain_graph=True
        )[0]
        sum(p.d.loss(v, target) for v in out.values()).backward()
        torch.testing.assert_close(
            params["native_encoder"].grad, expected, atol=0, rtol=0
        )
        for k, v in params.items():
            self.assertGreater(float(v.grad.abs().max()), 0.0, k)

    def test_bit_reversal_and_replay(self):
        bits, reverse, audit = p.commit(
            self.stack, self.data, self.history, p.initialize(self.env)
        )
        for k, values in bits.items():
            self.assertTrue(p.f.equal(values, reverse[k]))
        self.assertTrue(p.f.equal(bits["native"], bits["direct"]))
        self.assertEqual(audit["incremental_restored"], 4)
        self.assertEqual(audit["ordinary_preserved"], 4)
        self.assertEqual(audit["reverse_state_changes"], 0)
        json.dumps(audit, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
