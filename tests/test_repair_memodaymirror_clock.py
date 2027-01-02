"""Cache identity, destination binding, ties and fresh evidence on hits."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaymirror_clock as c
import rtm_repair_memodaymirror_data as data
import torch
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodaymirror_text import bank, places


class Tail:
    def collect(self, tok):
        x = tok.float()
        return {"h": x, "skip": x * 0.5, "aux": x[:, :1], "final": x}

    def replay(self, h, skip, aux):
        return h + skip + aux

    def project(self, z):
        return z


def tokenizer(text, **kwargs):
    return SimpleNamespace(input_ids=[ord(text[0]) - 96, 1])


def make(arm):
    return c.Reader(
        Tail(),
        tokenizer,
        {
            "rank": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            "mean": torch.zeros(2),
            "linearF": torch.tensor([1.0, 0.0]),
            "internal": torch.eye(2) * 10,
        },
        arm,
        "cpu",
    )


class MirrorTest(unittest.TestCase):
    def test_duplicate_and_reversed(self):
        a, b = ["a", "b", "a"], ["b", "a", "b"]
        for arm, n in enumerate((1, 2, 1, 3)):
            r = make(arm)
            m, x, miss, _, tokens = r.decide(a, b)
            self.assertEqual(tokens, n * 4)
            self.assertEqual(sum(miss), n)
            self.assertTrue(m[0] == -m[1] and m[2] == m[0])
            if arm != 2:
                self.assertEqual(x["h"].tolist(), [[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]])
            self.assertEqual(r.payload, [44, 48, 4, 0][arm])
            if arm != 3:
                z, _, _, calls, tokens = r.decide(b, a)
                self.assertEqual((calls, tokens), (0, 0))
                torch.testing.assert_close(z, -m)
            r.clear()
            self.assertFalse(r.cache)
            self.assertEqual(r.payload, 0)

    def test_no_reuse_if_one_side_changed(self):
        r = make(0)
        r.decide(["a"], ["b"])
        self.assertEqual(r.decide(["a", "c"], ["c", "a"])[2].tolist(), [True, False])
        with self.assertRaises(ValueError):
            r.decide(["a"], ["a"])

    def test_changed_receipt_and_repair(self):
        front = SimpleNamespace(fetch=lambda p, o: (["a"], ["b"], np.array([[0, o]])))
        r = make(0)
        runs = [r.read(front, None, order) for order in (1, 0, 1)]
        self.assertEqual([run[0].item() for run in runs], [1, 0, 1])
        self.assertEqual([run[4] for run in runs], [1, 0, 0])

    def test_zero(self):
        r = make(2)
        r.w["linearF"].zero_()
        m = r.decide(["a", "b"], ["b", "a"])[0]
        self.assertEqual(
            c.scope.lookup(m, torch.tensor([[2, 1], [5, 7]])).tolist(), [2, 5]
        )
        with self.assertRaises(ValueError):
            c.Reader(None, None, {"mean": torch.ones(2)}, 2, "cpu")

    def test_schedule(self):
        ids = data.permutation()
        np.testing.assert_array_equal(np.sort(ids), np.arange(256))
        t, n = bank(), places()
        for block in ids.reshape(4, 64):
            pairs = [normalize(t[i], n[i]) for i in block]
            self.assertEqual(len(set(pairs)), 32)
            self.assertEqual(len({tuple(sorted(p)) for p in pairs}), 16)
