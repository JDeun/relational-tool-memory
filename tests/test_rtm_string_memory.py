import unittest
from types import SimpleNamespace

import torch
from rtm_string_memory import BlockMemory, write
from rtm_string_protocol import Query
from rtm_string_trial import evaluate


class FakeTokens:
    def vectors(self, texts):
        return torch.tensor([[float(len(x)), 1.0, float("a" in x)] for x in texts])


def fake():
    values = torch.tensor(
        [
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [3.0, 0.0, 2.0],
        ]
    )
    layer = SimpleNamespace(
        mlp=lambda x: x.square(), post_attention_layernorm=lambda x: x
    )
    return BlockMemory(values, layer, torch.ones(3), FakeTokens())


class Memory(unittest.TestCase):
    def test_normal_equation(self):
        k = torch.tensor([[1.0, 2.0, 1.0], [1.0, 2.0, 1.0], [3.0, 1.0, 1.0]])
        v = torch.tensor([[0.4, 0.8], [0.4, 0.8], [0.1, 0.2]])
        q = torch.tensor([[0.0, 0.5, 0.5]])
        read, z = write(k, v, q)
        analytical = torch.linalg.solve(k.T @ k + 0.25 * torch.eye(3), k.T @ v)
        torch.testing.assert_close(read, q @ analytical)
        torch.testing.assert_close(
            k.double().T @ z, analytical.double(), rtol=1e-5, atol=1e-6
        )

    def test_ablation(self):
        m = fake()
        ranks = [("ab", "cc"), ("a", "a")]
        h = [(0, "aa"), (1, "bbb")]
        before, state = m.scores("memory", h, ranks)
        after, _ = m.scores("post", h, ranks)
        self.assertFalse((before == after).all())
        self.assertEqual(m.scores("memory", h, ranks)[1], state)
        self.assertNotEqual(m.scores("reverse", h, ranks)[1], state)

    def test_replay(self):
        rows = [(x,) for x in ("ea", "eb", "ec", "ed", "ef", "eg")]

        def play(i=None, reply="x"):
            bank = [(rows[2], "c"), (rows[3], "d")]
            if i is not None:
                bank[i] = (rows[2 + i], reply)
            return evaluate(fake(), rows, 2, ("a", "b"), lambda: Query(bank))[
                "decisions"
            ]

        a = play()
        b = play(1 - a["memory"]["action"], "hidden")
        self.assertEqual(a["memory"], b["memory"])
        self.assertEqual(a["memory"]["action"], a["matched"]["action"])
        self.assertEqual(a["memory"]["reply"], a["no_write"]["reply"])
        self.assertEqual(a["fixed_query"]["action"], a["off"]["action"])
        self.assertIsNone(a["no_probe"]["reply"])
