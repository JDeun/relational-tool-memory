import json
import math
import unittest

import rtm_repair_memodaydory_gurnard as g
import torch


class GurnardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.o.t.setup()
        cls.seeds = g.schedule(9472001, 1)[0]
        cls.stack = g.o.t.make(cls.seeds["net"])
        cls.basis = torch.eye(8, dtype=g.D)[:2]
        x = torch.arange(32, dtype=g.D).reshape(4, 8).sin()
        x[:, :2] = torch.tensor(
            [[1.0, 0.25], [-0.75, -1.25], [0.01, -2], [-1.0, 0.3]], dtype=g.D
        )
        cue = torch.tensor([1, 0, 0, 1])
        cls.data = g.h.Signals(x, cue, x[:, :2].abs())
        y = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=g.D)
        polarity = torch.tensor([[-1, 1], [1, -1], [-1, 1], [1, 1]], dtype=g.D)
        cls.env = g.c.Environment(y, polarity, cue, 9472080, 9472081)

    def test_known_instrument(self):
        p, strength = g.known_law(self.data, self.basis, 0)
        for i, row in enumerate(p.tolist()):
            for j, value in enumerate(row):
                factor = 7 / 8 if j == int(self.data.cue[i]) else 1 / 2
                self.assertAlmostEqual(
                    float(strength[i, j]), factor * abs(math.tanh((9 / 8) * value))
                )

    def test_erased_direction_and_restoration(self):
        rows = torch.zeros(2, 8, dtype=g.D)
        rows[:, 0] = torch.tensor([4.0, -2.0])
        rows[:, 1] = 1
        weights = torch.zeros(2, 2, 8, dtype=g.D)
        weights[:, 0, 0] = 2
        weights[:, 0, 1] = 0.5
        weights[:, 1, 0] = 3
        axis = g.axes(weights)
        action = torch.tensor([0, 1])
        z = torch.ones(2, dtype=g.D)
        written = g.overwrite(rows, action, z, axis)
        self.assertTrue(torch.equal(written[0], written[1]))
        self.assertAlmostEqual(float(written[0, 0]), 3 * math.tanh(0.5))
        self.assertTrue(torch.equal(written[:, 1:], rows[:, 1:]))
        torch.testing.assert_close(written, g.direct(rows, action, z, weights))
        restored = g.restore_scalar(written, axis.unit[action], rows[:, 0])
        torch.testing.assert_close(restored, rows)
        self.assertGreater(
            g.different_words(torch.zeros_like(rows), -torch.zeros_like(rows)), 0
        )
        with self.assertRaises(ArithmeticError):
            g.axes(torch.zeros_like(weights))

    def test_general_axis_and_signed_edit(self):
        uv = g.initialize(self.seeds)["native_uv"].detach()
        basis = g.axes(uv)
        a = self.data.cue
        z = torch.tensor([1, 1, -1, 1], dtype=g.D)
        x = self.data.x
        unit = basis.unit[a]
        y = g.overwrite(x, a, z, basis)
        rev = g.overwrite(x, a, -z, basis)
        torch.testing.assert_close(
            g.f.dot(unit, y), -g.f.dot(unit, rev), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(y, g.direct(x, a, z, uv), rtol=0, atol=1e-12)
        torch.testing.assert_close(
            y, g.overwrite(x + 4 * unit, a, z, basis), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            x, g.restore_scalar(y, unit, g.f.dot(x, unit)), rtol=0, atol=1e-12
        )

    def test_independent_gradients(self):
        params = g.initialize(self.seeds)
        self.assertTrue(torch.equal(params["native_uv"], params["add_uv"]))
        self.assertEqual(len(params), len({v.data_ptr() for v in params.values()}))
        batch = g.h.training_examples(self.stack, self.data, self.env)
        losses = g.objectives(self.stack, batch, params)
        losses["native"].backward(retain_graph=True)
        for k, v in params.items():
            if k.startswith("native"):
                self.assertGreater(float(v.grad.abs().max()), 0, k)
            elif v.grad is not None:
                self.assertEqual(float(v.grad.abs().max()), 0, k)
        sum(v for k, v in losses.items() if k != "native").backward()
        for k, v in params.items():
            self.assertGreater(float(v.grad.abs().max()), 0, k)
            self.assertTrue(torch.isfinite(v.grad).all(), k)

    def test_probe_commit_and_costs(self):
        probe = g.h.Probe(self.env)
        probe.ask(self.data.cue)
        with self.assertRaises(RuntimeError):
            probe.ask(1 - self.data.cue)
        params = g.initialize(self.seeds)
        bits, actions, strength, checks = g.commit(
            self.stack, self.data, self.env, params, self.basis, 0
        )
        self.assertTrue(torch.equal(actions["native"], 1 - actions["inverse"]))
        self.assertTrue(torch.equal(bits["native"], bits["direct"]))
        self.assertEqual(checks["direct_error"]["matrix2"]["changed"], 0)
        self.assertEqual(checks["write_effect"]["matrix0"]["changed"], 0)
        self.assertGreater(checks["write_effect"]["matrix2"]["changed"], 0)
        self.assertGreater(checks["edit_matrix2"]["changed"], 0)
        self.assertEqual(checks["restored"], 4)
        self.assertEqual(checks["reapplied"], 4)
        self.assertEqual(checks["ordinary_preserved"], 4)
        self.assertEqual(checks["bytes_per_row"]["exact_replay_h1"], 64)
        self.assertEqual(
            checks["bytes_per_row"]["replay_h1_plus_unpacked_action_response"], 80
        )
        self.assertEqual(
            checks["bytes_per_row"]["alternative_lossy_h1_and_one_coordinate"], 72
        )
        self.assertEqual(g.aggregate([checks]), checks)
        groups = g.h.grade(self.data, self.env, bits, actions, strength)
        json.dumps([groups, checks], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
