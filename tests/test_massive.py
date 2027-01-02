"""Unit tests on deliberately independent, invented schemas and tensors."""

import unittest

import torch
from massive_folds import Query, Record, group, matches
from massive_model import Analogy, branching, unit
from massive_trial import extract, lexical, slot_table
from torch.nn.functional import scaled_dot_product_attention


class Cases(unittest.TestCase):
    def test_components(self):
        def r(i, s, f="music", lang="xx"):
            return Record(i, Query(s, lang), f + ".dummy", {})

        rows = [
            r(1, "gold"),
            r(1, "foo", lang="zz"),
            r(4, "Foo."),
            r(5, "tower"),
            r(8, "TOWER", "iot"),
            r(3, "lucid"),
            r(2, "lucid!"),
            r(10, "abcdefghijklmnopqrstuvwx"),
            r(11, "abcdefghijklmnopqrstuvw"),
        ]
        selected, count = group(rows, {1})
        self.assertEqual(count, {"exposed": 3, "cross": 2, "within": 2})
        self.assertEqual({r.source for r in selected}, {2, 10})

    def test_slots(self):
        q = Query("bigger bird", "xx")
        rec = Record(0, q, "bird", {"size": ["big", "bigger"], "colour": ["", "blue"]})
        self.assertTrue(matches("bird", {"size": "big"}, rec))
        for args in (
            None,
            {},
            {"size": 3},
            {"size": "Big"},
            {"size": "big", "extra": "x"},
        ):
            self.assertFalse(matches("bird", args, rec))
        schema = {"parameters": {"properties": {"size": {}, "colour": {}}}}
        self.assertEqual(extract(q, schema, slot_table([rec])), {"size": "bigger"})
        self.assertFalse(matches("other", {"size": "big"}, rec))

    def test_distance(self):
        score = lexical(["book train", "book boat"], ["train", "boat"])
        self.assertGreater(score[0][0], score[0][1])
        self.assertLess(score[1][0], score[1][1])

    def test_fork(self):
        torch.manual_seed(472301001)
        ends = torch.tensor([3, 6])
        pos, bias = branching(ends, 7, 5)
        x = torch.randn(2, 1, 12, 16)
        for i, length in enumerate(ends):
            x[i, 0, 7] = x[i, 0, length]
            self.assertEqual(pos[i, 7:].tolist(), [int(length)] * 5)
        combined = scaled_dot_product_attention(x, x, x, bias)
        for i, length in enumerate(ends):
            for j in range(7, 12):
                z = torch.cat([x[i, :, :length], x[i, :, j : j + 1]], 1)
                expected = scaled_dot_product_attention(z, z, z, is_causal=True)
                torch.testing.assert_close(expected[:, -1], combined[i, :, j])
            torch.testing.assert_close(combined[i, :, 7], combined[i, :, length])

    def test_no_leak(self):
        torch.manual_seed(472301001)
        x = torch.randn(9, 8)
        spec = torch.randn(5, 8)
        idx = torch.tensor([0, 0, 0, 1, 1, 0, 1, 1, 0])
        m = Analogy(spec, x, idx)
        query = torch.stack([x[1], torch.zeros(8), x[5]])
        states, scores, info = m.apply(query)
        self.assertTrue(torch.equal(states[:, 0], query))
        torch.testing.assert_close(
            scores["scope"],
            unit(states[:, 1].double() - m.center) @ m.desc.T,
            atol=1e-5,
            rtol=1e-5,
        )
        edited = states.clone()
        original = m.apply(query.clone())[0]
        self.assertTrue(torch.equal(edited, original))
        self.assertEqual(info["strength"][0], 1)
        changed = Analogy(spec, x, (idx + 2) % 5).apply(query)[0]
        self.assertFalse(torch.equal(states[:, 1], changed[:, 1]))
        self.assertTrue(torch.equal(states[:, 0], changed[:, 0]))


if __name__ == "__main__":
    unittest.main()
