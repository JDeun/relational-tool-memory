import unittest

import rtm_repair_memodaydory_bass as d
import torch


class Packed(unittest.TestCase):
    def test_sole(self):
        for dtype in d.TYPES.values():
            f = d.fmt(dtype)
            raw = [0, 32768, 1, 32769, f.one, f.one + 32768]
            x = torch.tensor(raw).to(torch.int16)
            live = torch.ones_like(x, dtype=torch.bool)
            for m in (0, 1):
                bit = torch.full_like(live, m)
                code, ok = d.pack(x, bit, live, f, f.one)
                self.assertTrue(ok.all())
                self.assertEqual(
                    (code.int() & 65535).tolist(), [f.pack(i, m) for i in raw]
                )
                original, sign = d.unpack(code, ok, f, f.one)
                self.assertTrue(torch.equal(original, x))
                self.assertTrue(torch.equal(sign, bit))
                flipped = d.toggle(code, ok)
                back, opposite = d.unpack(flipped, ok, f, f.one)
                self.assertTrue(torch.equal(back, x))
                self.assertTrue(torch.equal(opposite, ~bit))
                self.assertTrue(torch.equal(d.toggle(flipped, ok), code))

    def test_not_finite(self):
        for dtype in d.TYPES.values():
            f = d.fmt(dtype)
            for v in (float("nan"), float("inf"), float("-inf")):
                x = d.words(torch.tensor([v]), dtype)
                with self.assertRaises(ValueError):
                    d.check(x, f)
                with self.assertRaises(ValueError):
                    d.unpack(x, torch.tensor([True]), f, f.one)

    def test_range(self):
        f = d.fmt(torch.float16)
        x = torch.tensor([f.one + 1, f.one, 0], dtype=torch.int16)
        active = torch.tensor([True, True, False])
        code, ok = d.pack(x, active, active, f, f.one)
        self.assertEqual(ok.tolist(), [False, True, False])
        self.assertTrue(torch.equal(code[~ok], x[~ok]))
        with self.assertRaises(ValueError):
            d.unpack(code, ok, f, f.one - 1)

    def test_native_question(self):
        stack = d.t.make(369801)
        data = d.b.Reports(
            torch.tensor([16, 19]),
            torch.tensor([[4, 7, 6, 12, 12, 12, 12], [5, 8, 6, 13, 13, 13, 13]]),
            torch.tensor([-1.0, 1.0], dtype=d.DT),
        )
        fit = d.b.Fit(torch.arange(8, dtype=d.DT) / 7, torch.ones(2, 9, dtype=d.DT))
        reg = torch.ones(9, dtype=d.DT)
        for dtype in d.TYPES.values():

            def read(mode, hist="edit", dtype=dtype):
                return d.execute(stack, data, reg, fit, dtype, mode, 1.0, hist)

            marked = read("marked")
            direct = read("direct")
            clean = read("clean")
            a = read("marked", "right")
            b = read("marked", "wrong")
            self.assertEqual(marked.stats["flips"], 6)
            self.assertEqual(marked.stats["packed"], 12)
            self.assertEqual(marked.stats["unpacked"], 12)
            expected = torch.ones(2, dtype=d.DT)
            summary = d.compare(marked, clean, direct, b, a, expected, expected)
            self.assertEqual(summary["bit_errors"], 0)
            self.assertEqual(summary["word_errors"], 0)
            self.assertEqual(summary["word_count"], 288)
            self.assertEqual(max(summary["normal_clean"].values()), 0)
            for row in summary["questions"].values():
                self.assertLess(row["max_direct"], 1e-10)
                self.assertEqual(row["max_replay"], 0)
                self.assertEqual(row["mask_diff"], 0)
            feature = d.training(stack, data, reg, dtype)
            torch.testing.assert_close(
                d.c.training_score(stack.nets[1], feature, fit),
                a.logits[:, 0],
                atol=1e-10,
                rtol=0,
            )

    def test_summary_max(self):
        rows = [
            {
                f: {
                    "unit": {
                        "normal_clean": {"h4": 0.1},
                        "questions": {"correct": {"max_direct": 0.5, "hits": 2}},
                    }
                }
                for f in d.TYPES
            }
        ] * 2
        result = d.summarize(rows)["bf16"]["unit"]
        self.assertEqual(result["normal_clean"]["h4"], 0.1)
        self.assertEqual(result["questions"]["correct"]["max_direct"], 0.5)
        self.assertEqual(result["questions"]["correct"]["hits"], 4)
