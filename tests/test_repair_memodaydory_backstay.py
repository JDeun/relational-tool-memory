"""Hand-built tensors only. No trial or scene is generated."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_backstay as b


@unittest.skipIf(torch is None, "torch")
class Backstay(unittest.TestCase):
    def test_paths(self):
        for actual, expected in zip(b.paths(0.7), b.g._paths(), strict=True):
            self.assertTrue(torch.equal(actual, expected))
        for p in b.PENALTIES:
            i, j, bias, w = b.paths(p)
            self.assertEqual(len(i), 80)
            self.assertTrue(torch.equal(bias.exp(), w[i, j]))
            self.assertEqual(w[0, 6].item(), 0)
            self.assertAlmostEqual(w[0, 5].item(), math.exp(-4 * p))

    def test_bce_ignores_excluded_tool(self):
        x = torch.zeros((3, 19, 8), dtype=torch.float64)
        y = x.new_tensor([[1, 1], [-1, -1], [1, -1]])
        keep = torch.tensor(
            [[False, True, True], [True, False, False], [True, True, True]]
        )
        theta = torch.zeros((3, 113), dtype=x.dtype)
        theta[:, 32] = math.log(3)
        good, bad = math.log(4 / 3), math.log(4)
        expected = x.new_tensor([(good + 3 * bad) / 4, good, (good + bad) / 2])
        torch.testing.assert_close(
            b.retained_bce(x, y, keep, theta, b.paths(0.7)), expected
        )
        y[0] *= -1
        self.assertAlmostEqual(
            float(b.retained_bce(x, y, keep, theta, b.paths(0.7))[0]),
            expected[0].item(),
        )

    def test_fold_and_full_choices_with_ties(self):
        x = torch.zeros((5, 20, 8), dtype=torch.float64)
        losses = x.new_tensor([[1, 1, 2], [2, 1, 1], [2, 2, 1]])
        theta = torch.zeros((3, 3, 113), dtype=x.dtype)
        theta[:, :, 32] = x.new_tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        bank = b.Bank(torch.tensor([1, 0, 1]), tuple(theta), losses)
        selected, fixed = b.predict(bank, x)
        self.assertEqual(selected.logits[:, 0].tolist(), [5, 1, 5, 9, 9])
        self.assertEqual(fixed.logits[:, 0].tolist(), [2, 1, 2, 3, 3])
        self.assertTrue(torch.equal(selected.logits, selected.hard_logits))
        info = b.describe(losses)
        self.assertEqual(info["excludedCounts"], [1, 1, 0])
        self.assertEqual(info["fullIndex"], 2)
        self.assertEqual(info["excludedSelectedMeanBCE"], 1)

    def test_pair_uses_two_pretrained_banks_and_cached_baselines(self):
        x = torch.zeros((2, 20, 8), dtype=torch.float64)
        y = x.new_tensor([[1, -1], [-1, 1]])
        tools = torch.tensor([4, 3])
        t = SimpleNamespace(x=x, forced=y, tools=tools)
        seen = []

        def fake_train(tokens, labels, keep, weights):
            self.assertEqual(len(tokens), 2)
            self.assertEqual(
                keep.tolist(), [[True, False], [False, True], [True, True]]
            )
            seen.append(weights[0, 5].item())
            return tokens.new_zeros((3, 113))

        def fake_trial(seed, selector):
            self.assertEqual(len(seen), 6)
            return tuple(selector(torch.cat([h, h[:1]]), y, tools) for h in (x, x + 1))

        net = SimpleNamespace(layer=lambda z, k: z + 1)
        with (
            patch.object(b.s, "fixture", return_value=(None, None, None)),
            patch.object(b.s, "Dory", return_value=net),
            patch.object(b.s, "scene", return_value=t) as scene,
            patch.object(b.g, "_train", side_effect=fake_train),
            patch.object(b.s, "trial", side_effect=fake_trial) as calls,
            patch.object(b, "predict", wraps=b.predict) as predict,
        ):
            info, a, c = b.paired(1)
        scene.assert_called_once_with(1, 0)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(info["embedding"]["fullIndex"], 0)
        for first, other in zip(a, c, strict=True):
            self.assertTrue(torch.equal(first.logits, other.logits))

    def test_train_held_labels_cannot_change_held_fit(self):
        x = torch.zeros((3, 20, 8), dtype=torch.float64)
        x[:, 3, 0] = 1
        x[0, 4, 1] = 1
        x[1, 5, 2] = -1
        labels = x.new_tensor([[1, 1], [1, -1]])
        tools = torch.tensor([7, 2])
        with torch.no_grad():
            bank = b.train(x[:2], labels, tools)
            labels[0] *= -1
            other = b.train(x[:2], labels, tools)
        self.assertTrue(torch.equal(bank.losses[1], other.losses[1]))
        self.assertTrue(
            torch.equal(
                b.predict(bank, x)[0].logits[0], b.predict(other, x)[0].logits[0]
            )
        )
        self.assertFalse(torch.equal(bank.theta[0][-1], other.theta[0][-1]))

    def test_lower_loss_need_not_improve_both(self):
        training = {"embedding": {"fullBCE": [0.4, 0.3, 0.5], "fullSelectedBCE": 0.3}}

        def metric(hits, joint):
            return {
                "measures": {"internal": {"hits": hits}},
                "location": {"embedding": {"long": {"joint": joint}}},
            }

        delta = b.differences(training, metric(4, 1), metric(3, 2))
        self.assertEqual(delta["hits"], 1)
        self.assertTrue(delta["embedding"]["lowerWithoutBoth"])
        self.assertFalse(delta["embedding"]["lowerAndBoth"])
