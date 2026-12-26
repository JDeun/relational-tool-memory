"""Count actual second calls, and compare timed outputs with offline choices."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodayselect_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


@unittest.skipIf(torch is None, "Requires PyTorch")
class SelectClockTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(8586)
        self.tail = Tail(g)
        self.a = self.tail.features(g, 0.5)
        self.b = self.tail.features(g, 1.4)
        self.encoded = []

        def collect(tokens):
            ids = tokens[:, 0]
            self.encoded.extend(ids.tolist())
            return {
                k: torch.cat((self.a[k], self.b[k]))[(ids % 128) + 128 * (ids // 256)]
                for k in self.a
            }

        self.tail.collect = collect
        self.public = {
            "prompts": [
                f"{i} Alto keeps the promise. Bello resets. Days to Alto?"
                for i in range(256)
            ],
            "places": [("Alto", "Bello")] * 256,
        }
        orders = generate(7777, 32)
        self.episodes = {"test_" + k: v for k, v in orders.items()}
        self.pairs = candidates(orders, orders["observed"])

        def w(n=1):
            return torch.randn(n, self.tail.width, generator=g).squeeze(0)

        self.first = {"internal": w(2), "linearF": w()}
        self.both = {"rank": w(2), "linearF": w(), "internal": w(8)}
        self.center = {"h": w(), "final": w()}
        self.means = {"final": w()}

    def run_clock(self):
        def tok(text, add_special_tokens):
            i, prompt = text.split(" ", 1)
            index = int(i) + 256 * prompt.startswith("Other Region")
            return SimpleNamespace(input_ids=[index] * (int(i) % 3 + 1))

        return clock.benchmark(
            self.tail,
            tok,
            self.public,
            self.episodes,
            self.first,
            self.center,
            self.both,
            self.means,
            "cpu",
        )

    def test_live_calls_and_selected_outcomes(self):
        out = self.run_clock()
        self.assertEqual(out["time"].shape, (32, 4, 4))
        self.assertEqual(int(out["calls"]), 2304)
        np.testing.assert_array_equal(out["secondCount"], [72, 72, 288, 0])
        rng = np.random.default_rng(858404)
        ids = rng.permutation(np.arange(256) % 32)
        np.testing.assert_array_equal(out["timedOrder"].ravel(), ids)
        np.testing.assert_array_equal(
            np.sort(out["plan"].reshape(8, 4, 4), axis=1),
            np.tile(np.arange(4)[:, None], (8, 1, 4)),
        )
        read = out["timedMask"]
        amounts = read.sum(1).ravel()
        repeats = np.ones(256, dtype=int)
        repeats[:32] += 1
        np.testing.assert_array_equal(
            np.bincount(self.encoded, minlength=512),
            np.r_[4 * repeats, amounts * repeats],
        )
        direct = (self.a["final"] - self.b["final"] - self.means["final"]) @ self.both[
            "linearF"
        ]
        internal = clock.rank.steer(self.tail, self.a, self.b, self.both["rank"])[0]
        pairs = torch.tensor(self.pairs[ids])
        for arm in range(4):
            mode = "internal" if arm == 0 else "linearF"
            score = clock.single.score(
                self.tail, self.a, self.center, self.first[mode], mode
            )
            priority = (
                np.abs(score.numpy()).reshape(-1, 8).argsort(kind="stable").argsort()
            )
            selected = np.tile(priority < (2, 2, 8, 0)[arm], (2, 1))
            np.testing.assert_array_equal(read[:, arm], selected)
            dual = internal if arm == 0 else direct
            margin = torch.where(
                torch.tensor(selected.flatten()), dual.repeat(2), score.repeat(2)
            )
            choice = torch.where(margin >= 0, pairs[:, 0], pairs[:, 1])
            if arm == 0:
                rec = {k: x.repeat(2, 1) for k, x in self.a.items()}
                choice = clock.scope.write(
                    self.tail, rec, self.both["internal"], choice, "internal"
                )[0].argmax(1)
            np.testing.assert_array_equal(
                out["timedPred"][:, arm].ravel(), choice.numpy()
            )

    def test_ties_use_arrival_order_after_warmups(self):
        calls = 0

        def tie(*args):
            nonlocal calls
            calls += 1
            # Deliberately change priorities between warmups and measured calls.
            return (
                torch.arange(8, 0, -1, dtype=torch.float32)
                if calls <= 12
                else torch.zeros(8)
            )

        with patch.object(clock.single, "score", side_effect=tie):
            out = self.run_clock()
        self.assertEqual(calls, 36 * 3)
        np.testing.assert_array_equal(
            out["timedMask"][:, :2], np.tile(np.arange(8) < 2, (32, 2, 1))
        )
