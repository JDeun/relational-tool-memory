import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_flounder as f
import torch

s, o = f.s, f.o


class Conch(unittest.TestCase):
    def setUp(self):
        self.q = torch.tensor(
            [
                [[3.0, 1.0, -1.0], [-2.0, 1.0, 4.0]],
                [[1.0, -4.0, 0.0], [5.0, -2.0, -3.0]],
            ],
            dtype=o.DT,
        ).repeat_interleave(2, 1)
        self.h = f.header(self.q, 2)
        self.p = torch.arange(-9, 9, dtype=o.DT).reshape(2, 3, 3) / 16
        self.signs = torch.tensor([[-1, 1, 1], [1, -1, 1]])

    def test_seed_audit(self):
        rows = f.audit(f.MASTERS)
        self.assertEqual(len({v for r in rows for v in r.values()}), 32)
        with self.assertRaises(ValueError):
            f.audit((2201001, 2201004))
        with self.assertRaises(ValueError):
            f.audit((2201997,))

    def test_repeated_headers(self):
        self.assertEqual(self.h.code.dtype, torch.uint8)
        self.assertEqual(self.h.ratio.shape, (2, 2))
        ii, jj, _ = f.indices(self.h)
        self.assertEqual(ii[2].tolist(), [[1, 1, 0], [2, 2, 1]])
        self.assertEqual(jj[2].tolist(), [[0, 0, 2], [1, 1, 0]])
        self.q[:, 1] *= -1
        with self.assertRaises(ValueError):
            f.header(self.q, 2)

    def test_inverse(self):
        out = f.encode(self.p, self.signs, self.h, o.DT)
        self.assertTrue(
            torch.equal(o.b.classify(out[f.indices(self.h)[0]]), self.signs)
        )
        self.assertLess(
            float(((out - self.p) * self.q[:, :3]).sum(-1).abs().max()), 1e-12
        )
        original, valid = f.invert(out, self.h)
        self.assertTrue(valid.all())
        torch.testing.assert_close(original, self.p, atol=1e-12, rtol=0)

    def test_saturation_not_discarded(self):
        p = torch.full_like(self.p, 1e4)
        for dtype in (torch.bfloat16, torch.float16):
            out = f.encode(p, self.signs, self.h, dtype)
            original, valid = f.invert(out, self.h)
            self.assertFalse(valid.any())
            self.assertTrue(torch.isfinite(original).all())
            m = f.comparison([(original, original)], valid.all(1))
            self.assertEqual((m["bits"], m["within"]), (0, 0))

    def test_signed_zero(self):
        for dtype in f.DTYPES.values():
            v = torch.zeros(2, 3, dtype=dtype)
            u = v.clone()
            u[0, 0] = -0.0
            m = f.comparison([(v, u)], torch.ones(2, dtype=torch.bool))
            self.assertEqual((m["bits"], m["within"]), (1, 2))

    def test_tiny_restoration(self):
        stack = o.t.make(3909101)
        rule = s.Rule(-1, torch.tensor([0, 1, 1, 0]), torch.tensor([-1, 1, -1, 1]))
        r, env = f.y.draw(3909102, 4, (1, -1, -1, 1), f.COEFF)
        with patch.object(f, "encode", wraps=f.encode) as writer:
            result, costs = f.evaluate(stack, rule, r, env, 3909103)
        self.assertEqual(writer.call_count, 3)
        p = writer.call_args_list[0].args[0]
        for call in writer.call_args_list:
            original, _, header, dtype = call.args
            self.assertTrue(torch.equal(original, p.to(dtype).to(o.DT)))
            self.assertEqual(header.ratio.dtype, o.DT)
        for mode, row in result["results"].items():
            self.assertEqual(row["all_signs"], 4)
            self.assertEqual(row["metrics"]["both"], 4)
            self.assertEqual(row["replay"]["bits"], 4)
            self.assertEqual(costs[mode]["header_bytes"], 1 + 8 * costs[mode]["groups"])
            self.assertEqual(
                costs[mode]["replay_columns_bytes"], 72 if mode == "fp64" else 18
            )
        self.assertEqual(result["results"]["fp64"]["joint"]["within"], 4)

    def test_failed_rows_stay_in_denominator(self):
        stack = o.t.make(3909104)
        rule = s.Rule(1, torch.tensor([1, 0, 1, 0]), torch.tensor([-1, 1, -1, 1]))
        r, env = f.y.draw(3909105, 3, (-1, 1, 1, 0), f.COEFF)

        def unavailable(p, h):
            return p, torch.zeros((len(p), 3), dtype=torch.bool)

        with patch.object(f, "invert", side_effect=unavailable):
            result, _ = f.evaluate(stack, rule, r, env, 3909106)
        self.assertEqual(result["events"], 3)
        for row in result["results"].values():
            self.assertEqual(row["invalid_rows"], 3)
            self.assertEqual(row["joint"]["within"], 0)
            self.assertEqual(row["stored"]["bits"], 0)
            self.assertEqual(row["metrics"]["both"], 3)
