"""Tiny independent fixtures. These tests never call the study generator."""

import unittest
from itertools import product
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import numpy as np
    import rtm_repair_memodaydory_scope_grade as grade
    import rtm_repair_memodaydory_scope_law as law
    import rtm_repair_memodaydory_scope_native as native
    import rtm_repair_memodaydory_scope_policy as policy
    from rtm_repair_memodaydory_scope_calls import visits
    from rtm_repair_memodaydory_scope_capture import _segments


def pair(u, z):
    return [[u, 0, 1], [u, 1, 1 - z]]


def episode(a, b, s):
    return {
        "old": [
            [pair(i + 5 * j, int(i < n)) for i in range(5)]
            for j, n in enumerate((a, b))
        ],
        "anchor": [99, 0, s],
    }


@unittest.skipIf(torch is None, "requires torch")
class TestPolicy(unittest.TestCase):
    def test_segments(self):
        class Tokenizer:
            def encode(self, txt, add_special_tokens):
                return type("Encoding", (), {"ids": list(map(int, txt))})

        (tokens, lengths), slots, queries = _segments(
            Tokenizer(), [["56", "7", "890"], ["1", "2", "345"]]
        )
        self.assertEqual(
            tokens.tolist(), [[1, 5, 6, 7, 8, 9, 0], [1, 1, 2, 3, 4, 5, 0]]
        )
        self.assertEqual(lengths.tolist(), [7, 6])
        self.assertEqual(slots.tolist(), [[2, 3], [1, 2]])
        self.assertEqual(queries.tolist(), [[4, 5, 6], [3, 4, 5]])
        with self.assertRaises(ValueError):
            _segments(Tokenizer(), [["1", "2", "34"]])

    def test_branches(self):
        rows = [episode(0, 5, 0)]
        p, anchor = policy.branches(rows, [[pair(10, 1), pair(11, 0)]])
        exp = torch.tensor(
            [[1 / 7, 6 / 7], [0.4, 6 / 7], [1 / 7, 0.6]], dtype=torch.float64
        )
        torch.testing.assert_close(p, exp.expand(12, 3, 2))
        self.assertFalse(anchor.any())
        self.assertEqual(
            policy.digits(policy.labels([[1, 0], [0, 1]])), "1100" * 3 + "0011" * 3
        )

    def test_fitted_controls(self):
        from types import SimpleNamespace

        torch.manual_seed(89142)
        c = {
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 2,
            "n_input_layers": 6,
            "hidden_size": 6,
            "layer_types": ["full_attention"] * 6,
        }
        w = {"model.layers.5.norm.weight": torch.ones(6)}
        for tag in "qkv":
            w["model.layers.5.mixer." + tag + "_proj.weight"] = (
                torch.randn(16 if tag == "q" else 8, 6) / 3
            )
        net = SimpleNamespace(c=c, w=w, norm=lambda x: x)
        data = native.prepare(
            net,
            torch.randn(12, 6, 6),
            torch.tensor([[0, 1]] * 12),
            torch.tensor([[3, 4, 5]] * 12),
        )
        rows = [episode(i % 6, i // 3, i % 2) for i in range(18)]
        panel = policy.Panel(data, rows)
        responses = [[pair(10, i % 2), pair(11, 1)] for i in range(18)]
        targets = [[i % 2, (i // 2) % 2] for i in range(18)]
        models = {
            k: policy.train(panel, rows, responses, targets, 654, k)
            for k in ("internal", "direct", "linear")
        }
        choices, raw = policy.choose(panel, models)
        self.assertEqual(choices["upper"], "0011" * 54)
        self.assertEqual(choices["internal"], choices["folded"])
        np.testing.assert_allclose(
            raw["mix_internal"], raw["mix_folded"], atol=1e-12, rtol=0
        )
        self.assertEqual(np.ptp(raw["mix_zero"]), 0)
        self.assertGreater(np.ptp(raw["mix_internal"]), 0)
        self.assertEqual(panel.index.tolist(), list(range(12)) * 18)
        self.assertEqual(
            visits(dict.fromkeys(policy.SEEDS, choices), 18), [set("01")] * 18
        )
        self.assertEqual(len(set(raw["mix_neutralHistory"][::12])), 1)

    def test_unselected_branch_and_exact_control(self):
        # Every prior pair, both anchors and every noise reading, on a fake fixture.
        table = list(product(range(6), range(6), range(2), range(2), range(2)))
        n = len(table)
        rows = [episode(a, b, s) for a, b, s, _, _ in table]
        observations = [{"0": pair(10, x), "1": pair(11, y)} for *_, x, y in table]
        labels = [[s, 1 - s] for _, _, s, _, _ in table]
        m = policy.history(rows)[1].repeat_interleave(12, 0)
        pred, act, saved, raw = (
            {},
            {},
            {
                "priors": m.numpy(),
                "generalIdentity": np.ones(8, bool),
                "lengths": np.ones(192, int),
            },
            {},
        )
        for seed in policy.SEEDS:
            mixes = {
                k: torch.full((12 * n,), 0.5, dtype=torch.float64)
                for k in policy.CHOICE_ARMS
            }
            mixes["upper"] = torch.tensor(
                [0.0, 0.0, 1.0, 1.0], dtype=torch.float64
            ).repeat(n * 3)
            act[seed] = {
                k: policy.digits(policy.information(p, m)) for k, p in mixes.items()
            }
            act[seed]["fixed"] = "0" * (12 * n)
            states = {"mix_" + k: v.numpy() for k, v in mixes.items()}
            lookups = []

            def lookup(i, k, lookups=lookups):
                lookups.append((i, k))
                return observations[i][k]

            pred[seed], detail = policy.forecast(rows, states, act[seed], lookup)
            expected = [
                (i // 12, s)
                for k in policy.CHOICE_ARMS
                for i, s in enumerate(act[seed][k])
            ]
            self.assertEqual(lookups, expected)
            raw.update({seed + "_" + k: v for k, v in detail.items()})
            saved.update({seed + "_" + k: v for k, v in states.items()})
            for arm in ("internal", "folded"):
                saved[seed + "_shift_" + arm] = np.zeros(12 * n)
        stats = policy.summarize(raw, labels, pred, act, saved)
        with patch.object(law, "_WORLDS", n):
            audit = law.audit(rows, observations, act, pred, labels)
        for seed in policy.SEEDS:
            self.assertTrue(stats[seed]["restored"] and stats[seed]["withdrawn"])
            for k, error in audit[seed]["brier"].items():
                self.assertAlmostEqual(error, stats[seed]["brier"][k])
            self.assertEqual(set(pred[seed]), set(grade.ARMS))
            self.assertTrue(np.any(raw[seed + "_internal"] != raw[seed + "_edited"]))
