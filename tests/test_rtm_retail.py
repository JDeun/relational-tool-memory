"""Checks use calibration fixtures only, separate from all four splits."""

import unittest
from types import SimpleNamespace

import rtm_retail as task
import torch
from rtm_qwen3_stream import finish, output
from rtm_retail_run import Memory, intervene
from torch import nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(8, 16, bias=False)
        self.gate_proj = nn.Linear(8, 16, bias=False)
        self.down_proj = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class RetailTest(unittest.TestCase):
    def test_pairs(self):
        scenes = task.scenes(task.TEST_SEED, 4)
        self.assertEqual(len(scenes), 48)
        for i in range(0, 48, 4):
            for j in (i, i + 1):
                a, b = scenes[j], scenes[j + 2]
                self.assertEqual(a[0], b[0])
                self.assertEqual(a[-1][0], b[-1][0])
                self.assertEqual(a[-1][0], a[-1][1])
                self.assertNotEqual(a[-1][1], b[-1][1])
        for r, c, t, _, s, p in scenes:
            self.assertEqual(s.reads, 1)
            with self.assertRaises(AssertionError):
                s.get_order_details(r.order)
            expected, correct = task.targets(r, c, t < 2)
            self.assertEqual(task.parse_public(p[1]), expected)
            self.assertEqual(s.execute(expected), (correct, True))
            self.assertEqual(s.state, task.create(r, c))
            self.assertEqual(correct["orders"][r.past], s.state["orders"][r.past])

    def test_policy_exception(self):
        r = task.Request("x", "y", "new", "ship")
        s = task.Session(r, True)
        self.assertEqual(task.targets(r, True, True)[0], 4)
        self.assertEqual(s.execute(0)[0]["orders"][r.order]["address"], "new")
        self.assertEqual(s.execute(2), (s.state, False))
        self.assertEqual(s.execute(1)[0]["orders"], s.state["orders"])
        self.assertEqual(s.execute(1)[0]["user"]["address"], "new")
        self.assertEqual(task.targets(r, False, False)[0], 3)

    def test_disjoint_responses(self):
        all_replies = [s for pair in task.RESPONSES for group in pair for s in group]
        self.assertEqual(len(set(all_replies)), len(all_replies))

    @torch.no_grad()
    def test_intervention(self):
        torch.manual_seed(task.TEST_SEED)
        layer = SimpleNamespace(
            post_attention_layernorm=nn.RMSNorm(8, eps=1e-6), mlp=Toy()
        )
        proj = torch.randn(5, 8)
        norm = torch.rand(8) + 0.5
        old, new = torch.randn(2, 15, 8)
        memory = Memory(old[:10], new[:10], list(range(5)) * 2)
        self.assertTrue(
            torch.allclose(
                memory.baseline, (new[:10].double() - old[:10].double()).mean(0)
            )
        )

        def run(p):
            return intervene(memory, p, new[10:], layer, proj, norm)

        left, info, z = run(old[10:])
        right, _, _ = run(old[10:].flip(0))
        self.assertTrue(
            torch.equal(left["base"], output(finish(new[10:], layer), proj, norm))
        )
        self.assertTrue(torch.equal(left["point"], right["point"]))
        self.assertFalse(torch.allclose(left["inside"], right["inside"]))
        self.assertTrue(
            torch.equal(left["inside"], output(finish(z, layer), proj, norm))
        )
        self.assertGreater(min(info["mlp_delta"]), 0)
        self.assertTrue(torch.equal(run(old[10:])[2], z))
        self.assertTrue(
            torch.allclose(left["inside"].double(), left["external"], atol=1e-5)
        )


if __name__ == "__main__":
    unittest.main()
