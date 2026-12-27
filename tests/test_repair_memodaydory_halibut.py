import unittest

import rtm_repair_memodaydory_halibut as h
import torch

o, k = h.o, h.k


class Codec(unittest.TestCase):
    def test_seed_audit(self):
        plan = h.audit(h.MASTERS)
        self.assertEqual(len({v for row in plan for v in row.values()}), 32)
        with self.assertRaises(ValueError):
            h.audit((2203001, 2203004))
        with self.assertRaises(ValueError):
            h.audit((2203997,))

    def test_original_words_and_real_storage(self):
        for name, dtype in h.FORMATS.items():
            fmt = k.FORMATS[name]
            raw = [
                0,
                k.SIGN,
                1,
                k.SIGN + 1,
                fmt.unit,
                k.SIGN + fmt.unit,
                (1 << fmt.fraction) - 1,
                1 << fmt.fraction,
                fmt.unit - 1,
            ]
            u = torch.tensor(raw, dtype=torch.int32).reshape(3, 3)
            cells = h.words(u, dtype)
            self.assertTrue(torch.equal(h.integers(cells), u))
            self.assertEqual(cells.dtype, dtype)
            self.assertTrue(torch.signbit(cells[0, 1]))
            self.assertFalse(torch.signbit(cells[0, 0]))
            for sign in (-1, 1):
                carry = h.encode(cells, torch.full((3, 3), sign), fmt)
                self.assertTrue(torch.isfinite(carry.cells).all())
                self.assertEqual(carry.cells.dtype, dtype)
                expected = [k.encode(fmt, w, int(sign > 0), fmt.unit) for w in raw]
                self.assertEqual(h.integers(carry.cells).flatten().tolist(), expected)
                self.assertTrue((h.read(carry) == sign).all())
                self.assertTrue((h.read(carry, torch.tensor([1, 0, 1])) == sign).all())
                back = h.decode(carry, fmt)
                self.assertTrue(torch.equal(h.integers(back), u))
                self.assertTrue(torch.equal(h.integers(back.to(o.DT).to(dtype)), u))

    def test_marker_packing(self):
        for n in (1, 7, 8, 9, 17):
            mask = torch.arange(n) % 3 != 0
            flags = h.bitmap(mask)
            self.assertEqual(flags.numel(), (n + 7) // 8)
            self.assertTrue(torch.equal(h.active(flags, n), mask))

    def test_full_row_fallback_and_c_release(self):
        for name, dtype in h.FORMATS.items():
            fmt = k.FORMATS[name]
            u = torch.tensor(
                [
                    [0, 1, k.SIGN],
                    [1, k.SIGN + fmt.unit + 1, 2],
                    [0, 2, 3],
                    [fmt.unit + 1, 0, 1],
                ]
            )
            v = h.words(u, dtype)
            signs = torch.tensor([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]])
            carry = h.encode(v, signs, fmt)
            self.assertEqual(
                h.active(carry.marker, 4).tolist(), [True, False, True, False]
            )
            self.assertEqual(carry.exceptions.tolist(), [5, 0])
            self.assertTrue(torch.equal(h.integers(carry.cells)[1::2], u[1::2]))
            self.assertTrue(torch.equal(h.read(carry), signs[:, 0]))
            self.assertEqual(carry.exceptions.tolist(), [2, 0])
            for j in (0, 1):
                self.assertTrue(
                    torch.equal(h.read(carry, torch.full((4,), j)), signs[:, j + 1])
                )
            self.assertTrue(torch.equal(h.integers(h.decode(carry, fmt)), u))

    def test_zero_sign_is_data(self):
        for name, dtype in h.FORMATS.items():
            carry = h.encode(
                torch.zeros((2, 3), dtype=dtype),
                torch.tensor([[-1, 1, -1], [1, -1, 1]]),
                k.FORMATS[name],
            )
            self.assertEqual(int(carry.cells.count_nonzero()), 0)
            self.assertEqual(h.read(carry).tolist(), [-1, 1])
            self.assertEqual(h.read(carry, torch.tensor([0, 0])).tolist(), [1, -1])

    def test_mixed_cache(self):
        stack = o.t.make(3919101)
        r, env = h.y.draw(3919102, 4, (1, -1, 1, 0), h.COEFF)
        rule = h.s.Rule(-1, torch.tensor([0, 1, 1, 0]), torch.tensor([1, -1, 1, -1]))
        lo, *upper = o.setup(stack, o.Inputs(torch.arange(24, 28), None))
        x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(4)]
        lower = o.project(stack.nets[0], lo, x)
        mat = lower.cache.state.clone()
        # A positive original with bit zero may be its own carrier. A negative
        # original changes magnitude regardless of the sign being written.
        mat[:, :3, 0, 0] = -0.25
        mat[2, 1, 0, 0] = 1.5
        forced = lower._replace(cache=lower.cache._replace(state=mat))
        for name in h.FORMATS:
            results = h.trial(stack, rule, upper, x, forced, r, env, name)
            for mode, row in results["paths"].items():
                self.assertEqual(row["counts"]["fallback"], 1)
                self.assertEqual(row["counts"]["marker_bytes"], 1)
                self.assertEqual(row["counts"]["side_bytes"], 2)
                self.assertEqual(
                    row["counts"]["word_decodes"], 9 if mode == "restore" else 0
                )
                self.assertEqual(row["metrics"]["both"], 4)
                self.assertEqual(row["first"]["bits"], 4)
                self.assertEqual(row["joint"]["bits"], 4 if mode == "restore" else 1)

    def test_all_overflow_retained(self):
        stack = o.t.make(3919103)
        r, env = h.y.draw(3919104, 3, (-1, 1, 1, 0), h.COEFF)
        rule = h.s.Rule(1, torch.tensor([0, 1, 0, 1]), torch.tensor([-1, -1, 1, 1]))
        lo, *upper = o.setup(stack, o.Inputs(torch.arange(24, 27), None))
        x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(3)]
        lower = o.project(stack.nets[0], lo, x)
        lower.cache.state[:, 0, 0, 0] = -2.0
        for name in h.FORMATS:
            paths = h.trial(stack, rule, upper, x, lower, r, env, name)["paths"]
            for row in paths.values():
                self.assertEqual(row["counts"]["packed"], 0)
                self.assertEqual(row["counts"]["fallback"], 3)
                self.assertEqual(row["end_to_end"]["bits"], 3)
