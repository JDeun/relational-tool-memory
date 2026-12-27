import unittest

import rtm_repair_memodaydory_fluke as f
import rtm_repair_memodaydory_razor as r
import torch


class Slots(unittest.TestCase):
    def test_seed(self):
        self.assertEqual(len(r.audit([2005001, 2005101])), 2)
        with self.assertRaises(ValueError):
            r.audit([2005001, 2005004])

    def test_crosscheck(self):
        for dtype, fmt in zip(
            r.FORMATS.values(), [f.FORMATS["fp16"], f.FORMATS["bf16"]], strict=True
        ):
            words = torch.tensor(
                [[0.0, -0.0], [-1.0, 1.0], [1.25, -0.25], [-0.3125, -3.5]], dtype=dtype
            )
            code = torch.arange(4)
            stored = r.pack(words, code, 2)
            self.assertEqual(stored.extra.numel(), 2)
            for i in range(4):
                for j in range(2):
                    original = int(words.view(torch.int16)[i, j]) & 65535
                    expected = (
                        original
                        if stored.escape[i, j]
                        else f.encode(fmt, original, (i >> j) & 1, fmt.unit)
                    )
                    self.assertEqual(
                        int(stored.words.view(torch.int16)[i, j]) & 65535, expected
                    )
            v, b = r.unpack(stored)
            self.assertTrue(torch.equal(words.view(torch.int16), v.view(torch.int16)))
            self.assertTrue(torch.equal(b, code))

    def test_no_active_bits(self):
        words = torch.ones(10, 2, dtype=torch.bfloat16)
        code = torch.zeros(10, dtype=torch.long)
        storage = r.pack(words, code, 0)
        self.assertEqual(storage.escape.numel(), 0)
        self.assertTrue(torch.equal(r.unpack(storage)[1], code))
        with self.assertRaises(ValueError):
            r.pack(words, code + 1, 0)

    def test_sizes(self):
        a = r.n.walsh()
        for q, expected in (
            (a[:, 16], 0),
            (a[:, 17], 1),
            (a[:, 17] + a[:, 18] + a[:, 25] - a[:, 26], 2),
        ):
            policy = r.compile_policy(q.to(r.o.DT))
            self.assertEqual(policy.bits, expected)

    def test_policy(self):
        g = r.n.rng(3790001)
        for _ in range(32):
            q = torch.randn(32, generator=g, dtype=r.o.DT)
            p = r.compile_policy(q)
            a, code = r.choose(p, r.PAIRS)
            self.assertTrue(torch.equal(a, r.n.first(q, r.PAIRS)))
            for s in r.SIGNS:
                z = torch.full_like(a, s)
                b, bad = r.decide(p, a, code, z)
                self.assertFalse(bad)
                self.assertTrue(torch.equal(b, r.n.second(q, r.PAIRS, a, z)))

    def test_chain(self):
        stack = r.o.t.make(3790002)
        data, env = r.world(r.n.rng(3790003), 7, (-1, 1, 1))
        prefix = r.o.setup(stack, r.n.inputs(3790004, 16, data))
        first, _ = r.k.update(stack, prefix, r.o.decision_token(len(data)))
        p = r.compile_policy(r.n.walsh()[:, 17].to(r.o.DT))
        result, checks = r.audit_state(
            stack, first, p, data, lambda a: r.query(env, a), env.finish, torch.float16
        )
        self.assertTrue(torch.equal(result.b, data[:, 0]))
        self.assertEqual(checks["cache_hidden_errors"], 0)


if __name__ == "__main__":
    unittest.main()
