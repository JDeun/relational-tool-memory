import json
import math
import unittest

import rtm_repair_memodaydory_coralcat as m
import torch


class CoralcatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.o.t.setup()
        cls.seeds = m.schedule(9463001, 1)[0]
        cls.stack = m.o.t.make(cls.seeds["net"])
        cls.basis = torch.eye(8, dtype=m.D)[:2]
        x = torch.arange(24, dtype=m.D).reshape(3, 8).cos()
        x[:, :2] = torch.tensor([[0.03, -1.1], [-0.25, 0.7], [0.2, 1.0]], dtype=m.D)
        cue = torch.tensor([0, 1, 1])
        cls.data = m.h.Signals(x, cue, x[:, :2].abs())
        y = torch.tensor([[1, 1], [-1, 1], [1, -1]], dtype=m.D)
        p = torch.tensor([[-1, 1], [1, -1], [-1, 1]], dtype=m.D)
        cls.env = m.c.Environment(y, p, cue, 9463080, 9463081)

    def test_amplitude_one(self):
        projections, strength = m.known_law(self.data, self.basis, 0)
        for i, row in enumerate(projections.tolist()):
            for j, value in enumerate(row):
                factor = 7 / 8 if self.data.cue[i] == j else 1 / 2
                self.assertAlmostEqual(
                    float(strength[i, j]), factor * abs(math.tanh(value))
                )
        self.assertEqual(strength.argmax(1).tolist(), [1, 1, 1])

    def test_difference_readout_and_bias(self):
        weight = torch.arange(9, dtype=m.D)
        ordinary = 3 * torch.ones(2, 8, dtype=m.D)
        changed = ordinary.clone()
        changed[0, 4] += 1
        for name in m.DIFFERENCES:
            self.assertEqual(
                m.readout(changed, ordinary, weight, name).tolist(), [12, 8]
            )
        for name in ("original", "cue"):
            self.assertEqual(
                m.readout(changed, ordinary, weight, name).tolist(), [96, 92]
            )

    def test_independent_initialization_and_gradients(self):
        params = m.initialize(self.seeds)
        self.assertEqual(len(params), len({v.data_ptr() for v in params.values()}))
        for k in m.WRITERS:
            self.assertTrue(torch.equal(params[k], params["native"]))
            self.assertTrue(torch.equal(params[k + "_uv"], params["native_uv"]))
        self.assertEqual(len(params["cue_gate"]), 2)
        self.assertEqual(len(params["cuechange_gate"]), 2)
        self.assertEqual(len(params["native_gate"]), 3)
        examples = m.h.training_examples(self.stack, self.data, self.env)
        costs = m.objectives(self.stack, examples, params)
        costs["native"].backward(retain_graph=True)
        for key, v in params.items():
            if key.startswith("native"):
                self.assertGreater(float(v.grad.abs().max()), 0, key)
            elif v.grad is not None:
                self.assertEqual(float(v.grad.abs().max()), 0, key)
        sum(v for k, v in costs.items() if k != "native").backward()
        for key, v in params.items():
            self.assertTrue(torch.isfinite(v.grad).all(), key)
            self.assertGreater(float(v.grad.abs().max()), 0, key)

    @torch.no_grad()
    def test_direct_difference_and_single_response(self):
        params = m.initialize(self.seeds)
        probe = m.h.Probe(self.env)
        a = torch.tensor([1, 0, 1])
        z = probe.ask(a)
        with self.assertRaises(RuntimeError):
            probe.ask(1 - a)
        _, clean = m.h.ordinary(self.stack, self.data)
        trace, score = m.path(self.stack, clean, a, z, params)
        other, projected = m.direct(self.stack, clean, a, z, params)
        torch.testing.assert_close(score, projected, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            trace.middle.state, other.middle.state, rtol=0, atol=1e-12
        )
        self.assertGreater(
            m.o.error(trace.middle.state, clean.middle.state)["changed"], 0
        )

    def test_commit_and_comparisons(self):
        params = m.initialize(self.seeds)
        bits, actions, strength, audit = m.commit(
            self.stack, self.data, self.env, params, self.basis, 0
        )
        self.assertEqual(audit["ordinary_preserved"], 3)
        self.assertEqual(audit["write_effect"]["matrix0"]["changed"], 0)
        self.assertEqual(audit["direct_error"]["matrix2"]["changed"], 0)
        self.assertTrue(torch.equal(bits["native"], bits["direct"]))
        self.assertTrue(torch.equal(actions["inverse"], 1 - actions["native"]))
        self.assertEqual(int(bits["remove"].unique().numel()), 1)
        groups = m.h.grade(self.data, self.env, bits, actions, strength)
        contrasts = m.comparison(bits, groups["all"]["arms"])
        self.assertEqual(contrasts["rows"], 3)
        json.dumps([audit, groups, contrasts], allow_nan=False)

    def test_binary_paired_counts(self):
        bits = {
            "native": torch.tensor([1, -1, 1, -1]),
            "original": torch.tensor([1, 1, 1, -1]),
            "cue": torch.tensor([-1, -1, 1, 1]),
            "cuechange": torch.tensor([1, 1, -1, -1]),
        }
        y = torch.ones(4)
        hits = {k: {"hit": int((v == y).sum())} for k, v in bits.items()}
        pairs = m.comparison(bits, hits)["arms"]
        self.assertEqual(pairs["original_vs_cue"], {"fixed": 2, "lost": 1})
        self.assertEqual(pairs["native_vs_original"], {"fixed": 0, "lost": 1})
        self.assertEqual(pairs["native_vs_cuechange"], {"fixed": 1, "lost": 1})


if __name__ == "__main__":
    unittest.main()
