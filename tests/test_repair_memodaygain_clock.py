"""Check gain-only scheduling, grouped controls and measured input budgets."""

import unittest
from types import SimpleNamespace

import numpy as np
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodaygain_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


def _priority(rec, margin, gain, reader):
    def unit(k, i):
        x = rec[k].numpy().astype(np.float64) - gain["center"][i].numpy()
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norm > 0, norm, 1.0)

    x = np.column_stack((unit("h", 0), unit("final", 1))) / np.sqrt(2)
    sign = np.where(margin.numpy() >= 0, 1, -1)
    t = np.tanh(margin.numpy().astype(np.float64))
    phi = np.column_stack((x, x * sign[:, None], sign, abs(t), t))
    return phi @ gain["weight"][reader, :, 0].numpy() + gain["bias"][reader, 0].item()


@unittest.skipIf(torch is None, "Requires PyTorch")
class GainClockTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(8602)
        self.tail = Tail(g)
        self.a = self.tail.features(g, 0.5)
        self.b = self.tail.features(g, 1.3)
        d = self.tail.width

        def w(*shape):
            return torch.randn(*shape, generator=g)

        self.first = {"internal": w(2, d), "linearF": w(d)}
        self.center = {"h": w(d), "final": w(d)}
        self.both = {"rank": w(2, d), "linearF": w(d), "internal": w(8, d)}
        self.means = {"final": w(d)}
        self.gain = {
            "center": w(2, d).double(),
            "weight": w(11, 4 * d + 3, 2).double(),
            "bias": w(11, 2).double(),
            "ridgeMean": w(d).double(),
            "ridge": w(d).double(),
        }

    def test_feature_order_and_zero_margin(self):
        margin = torch.linspace(-2, 2, 128)
        margin[0] = 0
        self.gain["center"][0].zero_()
        self.a["h"][0].zero_()
        self.a["h"][1] *= 1e-16
        for reader in (0, 2):
            found = clock.priority(self.a, margin, self.gain, reader)
            self.assertEqual(found.dtype, torch.float64)
            np.testing.assert_allclose(
                found.numpy(),
                _priority(self.a, margin, self.gain, reader),
                atol=1e-13,
                rtol=1e-13,
            )

    def run_clock(self):
        public = {
            "prompts": [
                f"{i} Alto keeps terms. Bello resets. Days to Alto?" for i in range(256)
            ],
            "places": [("Alto", "Bello")] * 256,
        }
        ledger = generate(8602, 32)
        episodes = {"test_" + k: v for k, v in ledger.items()}
        self.pairs = candidates(ledger, ledger["observed"])
        encoded, tokenized = [], []

        def collect(tokens):
            ids = tokens[:, 0]
            encoded.append(ids.tolist())
            return {
                k: torch.cat((self.a[k], self.b[k]))[(ids % 128) + 128 * (ids // 256)]
                for k in self.a
            }

        self.tail.collect = collect

        def tok(text, add_special_tokens):
            i, prompt = text.split(" ", 1)
            index = int(i) + 256 * prompt.startswith("Other Region")
            tokenized.append(index)
            return SimpleNamespace(input_ids=[index] * (index % 5 + 1))

        out = clock.benchmark(
            self.tail,
            tok,
            public,
            episodes,
            self.first,
            self.center,
            self.both,
            self.means,
            "cpu",
            self.gain,
        )
        np.testing.assert_array_equal(out["secondCount"], [72, 72, 288, 288])
        self.assertEqual(int(out["calls"]), 2304)
        self.assertEqual(out["time"].shape, (32, 4, 4))
        for k in ("forwards", "tokenCount"):
            self.assertEqual(out[k].shape, (32, 4))
            self.assertEqual(out[k].dtype, np.int64)
        self.assertEqual(
            len(encoded), out["forwards"].sum() + out["forwards"][:4].sum()
        )
        repeats = np.ones(256, dtype=int)
        repeats[:32] += 1
        wanted = np.r_[4 * repeats, repeats * out["timedMask"].sum(axis=1).ravel()]
        for ids in (tokenized, np.concatenate(encoded)):
            np.testing.assert_array_equal(np.bincount(ids, minlength=512), wanted)
        for i, masks in enumerate(out["timedMask"]):
            a = np.arange(8) + 8 * i
            for arm, mask in enumerate(masks):
                b = (a + 256)[mask]
                expected_tokens = ((np.r_[a, b] % 5) + 1).sum()
                self.assertEqual(out["tokenCount"][i, arm], expected_tokens)
                groups = [a, b] if arm < 2 else [np.r_[a, b]]
                calls = sum(
                    ((np.bincount(group % 5) + 7) // 8).sum() for group in groups
                )
                self.assertEqual(out["forwards"][i, arm], calls)
        return out

    def test_select_most_valuable_and_preserve_frozen_answers(self):
        out = self.run_clock()
        orders, plan = clock.design()
        np.testing.assert_array_equal(out["plan"], plan)
        np.testing.assert_array_equal(out["timedOrder"], orders)
        pairs = torch.tensor(self.pairs[orders.ravel()])
        direct = (self.a["final"] - self.b["final"] - self.means["final"]) @ self.both[
            "linearF"
        ]
        internal = clock.rank.steer(self.tail, self.a, self.b, self.both["rank"])[0]
        ridge = (
            (self.a["h"] - self.b["h"]).double() - self.gain["ridgeMean"]
        ) @ self.gain["ridge"]
        for arm, score in enumerate((internal, direct, direct, ridge)):
            mask = np.ones((32, 8), dtype=bool)
            if arm < 2:
                mode = ("internal", "linearF")[arm]
                first = clock.single.score(
                    self.tail, self.a, self.center, self.first[mode], mode
                )
                rank = -_priority(self.a, first, self.gain, 2 * arm).reshape(-1, 8)
                mask = np.tile(rank.argsort(kind="stable").argsort() < 2, (2, 1))
                score = torch.where(torch.tensor(mask[:16].ravel()), score, first)
            np.testing.assert_array_equal(out["timedMask"][:, arm], mask)
            day = torch.where(score.repeat(2) >= 0, pairs[:, 0], pairs[:, 1])
            if arm == 0:
                rec = {k: v.repeat(2, 1) for k, v in self.a.items()}
                day = clock.scope.write(
                    self.tail, rec, self.both["internal"], day, "internal"
                )[0].argmax(1)
            np.testing.assert_array_equal(out["timedPred"][:, arm].ravel(), day.numpy())

    def test_equal_gains_choose_first_two_and_ignore_second_output(self):
        self.gain["weight"][:, :, 0] = 0
        out = self.run_clock()
        np.testing.assert_array_equal(
            out["timedMask"][:, :2], np.tile(np.arange(8) < 2, (32, 2, 1))
        )
