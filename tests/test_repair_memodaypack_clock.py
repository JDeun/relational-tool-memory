"""Check true forward counts and outputs under dual-view length grouping."""

import unittest
from types import SimpleNamespace

import numpy as np
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodaypack_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


@unittest.skipIf(torch is None, "Requires PyTorch")
class DualBatchTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(8595)
        self.tail = Tail(g)
        self.left, self.right = (self.tail.features(g, x) for x in (0.5, 1.6))
        self.collected = []

        def collect(tokens):
            ids = tokens[:, 0]
            self.collected.append(ids.tolist())
            return {
                k: torch.cat((self.left[k], self.right[k]))[
                    ids % 128 + (ids // 256) * 128
                ]
                for k in self.left
            }

        self.tail.collect = collect
        self.public = {
            "prompts": [
                f"{i} Alto keeps terms. Bello resets. Days to Alto?" for i in range(256)
            ],
            "places": [("Alto", "Bello")] * 256,
        }
        ledger = generate(8595, 32)
        self.episodes = {"test_" + k: v for k, v in ledger.items()}
        self.pairs = candidates(ledger, ledger["observed"])
        with clock.RuleFront(self.public, self.episodes) as front:
            self.public["marked"], self.public["other"], _ = front.fetch(
                np.arange(256), np.arange(256) % 32
            )

        def w(*shape):
            return torch.randn(*shape, self.tail.width, generator=g)

        self.both = {"rank": w(2), "linearF": w(), "internal": w(8)}
        self.means = {"final": w()}

    def run_clock(self, lengths):
        def tok(text, add_special_tokens):
            i, prompt = text.split(" ", 1)
            j = int(prompt.startswith("Other Region"))
            index = int(i) + j * 256
            return SimpleNamespace(input_ids=[index] * int(lengths[int(i), j]))

        result = clock.benchmark(
            self.tail, tok, self.public, self.episodes, self.both, self.means, "cpu"
        )
        np.testing.assert_array_equal(result["lengths"], lengths)
        self.assertEqual(int(result["calls"]), 2304)
        self.assertEqual(result["time"].shape, (32, 4, 4))
        self.assertEqual(
            len(self.collected),
            int(result["forwards"].sum() + result["forwards"][:4].sum()),
        )
        visits = np.full(256, 4)
        visits[:32] += 4
        np.testing.assert_array_equal(
            np.bincount(np.concatenate(self.collected)), np.tile(visits, 2)
        )
        self.assertLessEqual(max(map(len, self.collected)), 8)
        return result

    def test_combining_mixed_lengths_saves_passes_without_changing_days(self):
        lengths = np.column_stack((np.arange(256) % 3 + 1, np.arange(256) % 3 + 2))
        out = self.run_clock(lengths)
        np.testing.assert_array_equal(out["forwards"], np.tile([4, 6, 4, 6], (32, 1)))
        self.assertEqual(out["lengths"].dtype, np.int64)
        direct = (
            self.left["final"] - self.right["final"] - self.means["final"]
        ) @ self.both["linearF"]
        internal = clock.rank.steer(
            self.tail, self.left, self.right, self.both["rank"]
        )[0]
        order, plan = clock.design()
        np.testing.assert_array_equal(out["plan"], plan)
        np.testing.assert_array_equal(out["timedOrder"], order)
        pairs = torch.tensor(self.pairs[order.ravel()])
        for first, score in ((0, direct), (2, internal)):
            day = torch.where(score.repeat(2) >= 0, pairs[:, 0], pairs[:, 1])
            if first:
                rec = {k: x.repeat(2, 1) for k, x in self.left.items()}
                day = clock.scope.write(
                    self.tail, rec, self.both["internal"], day, "internal"
                )[0].argmax(1)
            for a in (first, first + 1):
                np.testing.assert_array_equal(
                    out["timedPred"][:, a].ravel(), day.numpy()
                )

    def test_more_than_eight_equal_lengths_still_require_two_forwards(self):
        out = self.run_clock(np.full((256, 2), 5))
        np.testing.assert_array_equal(out["forwards"], 2)
