"""Hand checks use no study weights, seeds, generated examples or held-out outputs."""

import unittest

import rtm_repair_memodaydory_brant as b
import torch


class Pointwise:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.arange(1, 257, dtype=b.F).reshape(32, 8)
        }

    def layer(self, x, j):
        return x + (j + 1)


class Brant(unittest.TestCase):
    def test_identification_from_interventions(self):
        observations = [(0, 0, 1), (1, 0, 1), (1, 1, 0), (0, 1, 0)]
        self.assertEqual(b.identify(observations), (1, 1))
        with self.assertRaises(ValueError):
            b.identify(observations[:-1])
        with self.assertRaises(ValueError):
            b.identify([*observations[:3], (0, 1, 1)])

    def test_pair_order_and_direction(self):
        tokens = torch.tensor(
            [[1, 3, 2, 4], [2, 4, 1, 3], [3, 1, 4, 2], [1, 4, 2, 3], [4, 1, 3, 2]]
        )
        self.assertEqual(b.command(0, 1, False), tokens[1].tolist())
        self.assertEqual(b.command(0, 0, True), tokens[2].tolist())
        z = b.pairs(tokens)
        self.assertTrue(torch.equal(z[:3], z[:1].expand(3, -1)))
        self.assertTrue(torch.equal(z[3], z[4]))
        self.assertEqual(z[0].tolist(), [1, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(z[3].tolist(), [0, 1, 1, 0, 0, 0, 0, 0])
        predict = b.fit(z[[0, 3]], torch.tensor([0, 1]))
        self.assertEqual(predict(z).tolist(), [0, 0, 0, 1, 1])
        with self.assertRaises(ValueError):
            b.pairs(torch.tensor([[1, 2, 3, 4]]))

    def test_shared_classifier_and_tie(self):
        z = torch.ones((2, 8), dtype=b.F)
        self.assertEqual(b.fit(z, torch.tensor([1, 0]))(z).tolist(), [0, 0])
        ids = torch.tensor(
            [[15, 1, 3, 2, 4, 2, 3, 1, 4, 14], [15, 1, 4, 2, 3, 2, 3, 1, 4, 14]]
        )
        example = b.Batch(
            ids,
            torch.tensor([0, 0]),
            torch.tensor([1, 1]),
            torch.tensor([1, 0]),
            None,
            None,
        )
        net = Pointwise()
        heads = b.train(net, example)
        self.assertIs(heads["removed"], heads["internal"])
        self.assertIs(heads["opposite"], heads["internal"])
        features = b.features(net, ids, example.source)
        self.assertTrue(torch.equal(features["bag"][0], features["bag"][1]))
        self.assertTrue(torch.equal(features["opposite"], features["l2"]))
        self.assertTrue(torch.equal(features["removed"], features["l2"]))
        self.assertEqual(heads["pairs"](features["pairs"]).tolist(), [0, 1])

    def test_selected_last_only(self):
        h = torch.arange(160, dtype=b.F).reshape(2, 10, 8) + 1
        changed = b.intervene(h, torch.tensor([0, 1]))
        self.assertEqual((changed != h).any(2).nonzero().tolist(), [[0, 4], [1, 8]])
        scale = 1 + 0.5 * torch.tanh(
            torch.tensor(-24 / (24**2 + 1e-5) ** 0.5, dtype=b.F)
        )
        torch.testing.assert_close(changed[0, 4], h[0, 4] * scale)
        torch.testing.assert_close(changed[1, 8], h[1, 8] * scale)

    def test_paired_report_on_four_hand_examples(self):
        model = Pointwise()
        # Tool 20 follows inverted B. Hold the A command constant.
        x = torch.tensor(
            [
                [20, 1, 3, 2, 4, *tokens, 14]
                for tokens in [[1, 3, 2, 4], [2, 4, 1, 3], [1, 4, 2, 3], [2, 3, 1, 4]]
            ]
        )
        y = torch.tensor([1, 1, 0, 0])
        keep = torch.tensor([1, 0, 3, 2])
        swap = torch.tensor([2, 3, 0, 1])
        role = torch.ones(4, dtype=torch.long)
        train = b.Batch(x, role, role, y, keep, swap)
        test = x.clone()
        test[:, 0] = 21
        test[:, 1:9] = x[:, 1:9].reshape(4, 4, 2).flip(2).reshape(4, 8)
        arms = b.grade(
            model, b.train(model, train), b.Batch(test, role, role, y, keep, swap)
        )
        totals = b.aggregate([{"rows": 4, "arms": arms}])
        self.assertTrue(totals["directCeiling"])
        self.assertFalse(totals["strictAll"])
        self.assertEqual(arms["pairs"]["preserve"], 2)
        self.assertEqual(arms["pairs"]["reverse"], 2)
        self.assertEqual(arms["bag"]["preserve"], 1)
        self.assertEqual(arms["bag"]["reverse"], 0)
        for row in arms.values():
            self.assertEqual(
                arms["internal"]["hits"] - row["hits"], row["fixed"] - row["lost"]
            )

    def test_count_once(self):
        x = torch.tensor([True, True, True, False])
        self.assertEqual(b.jointly(x, torch.tensor([1, 0, 3, 2])), 1)
        with self.assertRaises(ValueError):
            b.jointly(x, torch.tensor([2, 0, 3, 1]))


if __name__ == "__main__":
    unittest.main()
