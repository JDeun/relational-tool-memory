import unittest

import rtm_repair_memodaydory_tilefish as t

f = t.f


class Query(unittest.TestCase):
    def test_first_step(self):
        stack = f.o.t.make(4205001)
        g = f.rng(4205002)
        x = f.rand(g, 9, 8)
        cache = f.prefix(stack, len(x))
        saved, taps, feat, _ = t.live(stack, cache, x, None)
        self.assertTrue(f.equal(feat["input"], feat["0"]))
        for k in t.SITES:
            self.assertFalse(feat[k][:, 8:].any())
            mu = f.rand(g, len(x), 3)
            q = f.rand(g, len(x), 3)
            score = t.write(taps[k + "_0"], q, mu)
            self.assertTrue(f.equal(f.sign(score), f.sign(f.dot(q, mu))))
        f.check(saved, f.plain(stack, cache, x))

    def test_previous(self):
        stack = f.o.t.make(4205003)
        x = f.rand(f.rng(4205004), 7, 8)
        cache, _, _, prev = t.live(stack, f.prefix(stack, len(x)), x, None)
        _, _, feat, _ = t.live(stack, cache, -x, prev)
        for k in t.BANK:
            self.assertTrue(f.equal(feat[k][:, 8:], prev[k]))

    def test_fit(self):
        env = f.plan(4205011, 1)[0]
        row = t.trial(env, 16, 32, 12, (1, 3))
        self.assertEqual(row["arms"]["direct"]["diff"], 0)
        self.assertEqual(row["arms"]["0"]["pair"], row["arms"]["input"]["pair"])
        self.assertEqual(row["validation"]["0"], row["validation"]["input"])
