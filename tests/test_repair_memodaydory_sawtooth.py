import json
import math
import unittest
from itertools import product

import rtm_repair_memodaydory_sawtooth as m
import torch


def exact_posterior(devices, values):
    total = signed = 0
    for tool, first, second in product((-1, 1), repeat=3):
        switches = first, second
        mass = (3 if first > 0 else 1) * (15 if second > 0 else 1)
        for i, y in zip(devices, values, strict=True):
            mass *= 7 if y == tool * switches[i] else 1
        total += mass
        signed += mass * tool
    return signed / total


class SawtoothTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.o.t.setup()
        cls.env = m.schedule(9310001, 1)[0]
        cls.stack = m.o.t.make(cls.env["net"])
        cls.history = m.History(
            torch.tensor([0, 0, 0, 1, 1]).expand(4, -1),
            torch.tensor(
                [
                    [1, 1, 1, 1, 1],
                    [1, -1, 1, -1, -1],
                    [-1, -1, -1, 1, -1],
                    [-1, 1, -1, -1, -1],
                ],
                dtype=m.D,
            ),
        )
        x = torch.arange(32, dtype=m.D).reshape(4, 8).cos()
        cls.data = m.d.Inputs(x, torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=m.D))
        cls.clean = m.d.route(cls.stack, cls.data)

    def test_known_posterior_counts_a_shared_device_once(self):
        expected = torch.tensor(
            [
                exact_posterior(dev, y)
                for dev, y in zip(
                    self.history.device.tolist(),
                    self.history.value.tolist(),
                    strict=True,
                )
            ],
            dtype=m.D,
        )
        self.assertTrue(torch.equal(m.posterior(self.history), expected))
        reverse = self.history.reverse()
        self.assertTrue(torch.equal(m.posterior(reverse), expected))
        self.assertEqual(reverse.device[0].tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(reverse.value[1].tolist(), [-1, -1, 1, -1, 1])
        for h in (self.history, reverse):
            groups = m.consensus(h)
            self.assertEqual(groups["agree"].tolist(), [True, False, False, True])
            self.assertEqual(groups["conflict"].tolist(), [False, True, False, False])
            self.assertEqual(groups["tie"].tolist(), [False, False, True, False])

    def test_scalar_encoder_from_zero_and_device_tags(self):
        tokens = m.prepare(self.data, self.history, self.clean).tokens
        self.assertEqual(tokens[1, 3].tolist(), [0.0, 1.0, -1.0, 1.0])
        weights = torch.zeros(37, dtype=m.D)
        weights[0] = 0.5
        weights[5 * 4] = 0.25
        weights[6 * 4] = 0.75
        weights[7 * 4] = 0.125
        weights[32] = 1.0
        weights[36] = -0.125
        hidden, z = m.encode(tokens, weights)
        h = 0.0
        for device, y in zip(
            self.history.device[1].tolist(), self.history.value[1].tolist(), strict=True
        ):
            h = math.tanh(0.5 * h + 0.25 * device + 0.75 * y + 0.125)
        self.assertAlmostEqual(float(hidden[1, 0]), h)
        self.assertAlmostEqual(float(z[1]), math.tanh(h - 0.125))

    def test_continuous_dense_transform_and_mixture(self):
        uv = torch.eye(8, dtype=m.D)[:2]
        s = torch.tensor([0.0, 0.25, -0.625, 1.0], dtype=m.D)
        expected = self.clean.h1.clone()
        expected[:, 1] += s * expected[:, 0]
        torch.testing.assert_close(m.transform(self.clean.h1, s, uv), expected)
        torch.testing.assert_close(m.b.residual(self.clean.h1, s, uv), expected)
        heads = torch.zeros(2, 9, dtype=m.D)
        heads[:, 8] = torch.tensor([3.0, -1.0])
        torch.testing.assert_close(m.mixture(self.data.x, heads, s), 1 + 2 * s)

    def test_matched_initialization_and_gradients(self):
        params = m.initialize(self.env)
        self.assertEqual(self.env["encoder"], self.env["net"] + 44)
        self.assertTrue(torch.equal(params["native_encoder"], params["hidden_encoder"]))
        self.assertTrue(torch.equal(params["native_uv"], params["majority_uv"]))
        self.assertEqual(len({v.data_ptr() for v in params.values()}), len(params))
        features = m.prepare(self.data, self.history, self.clean)
        logits = m.scores(self.stack, features, params)
        y = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=m.D)
        grad = torch.autograd.grad(
            m.d.loss(logits["native"], y), params["native_encoder"], retain_graph=True
        )[0]
        sum(m.d.loss(v, y) for v in logits.values()).backward()
        torch.testing.assert_close(grad, params["native_encoder"].grad, rtol=0, atol=0)
        for name, v in params.items():
            self.assertTrue(torch.isfinite(v.grad).all(), name)
            self.assertGreater(float(v.grad.abs().max()), 0, name)

    def test_replay_reverse_and_direct_agreement(self):
        normal, reverse, audit = m.commit(
            self.stack, self.data, self.history, m.initialize(self.env)
        )
        self.assertEqual(audit["ordinary_preserved"], 4)
        self.assertEqual(audit["restored"], 4)
        self.assertEqual(audit["reapplied"], 4)
        self.assertGreater(audit["edited_matrix2"]["maximum"], 0)
        for predictions in (normal, reverse):
            self.assertTrue(torch.equal(predictions["native"], predictions["direct"]))
        for name in ("posterior", "majority", "remove"):
            self.assertTrue(torch.equal(normal[name], reverse[name]))
        world = m.d.World(
            self.data,
            torch.tensor(
                [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], dtype=m.D
            ),
            torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]),
            9310002,
        )
        groups = m.grade(world, self.history, normal, reverse)
        self.assertEqual(groups["tie"]["rows"], 1)
        self.assertEqual(groups["all"]["arms"]["order_posterior"]["different"], 0)
        json.dumps({"audit": audit, "groups": groups}, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
