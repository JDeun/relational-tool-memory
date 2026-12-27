import unittest

import rtm_repair_memodaydory_octopus as p
import torch


class NoTeacher(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(len(p.audit([2103001])[0]), 8)
        with self.assertRaises(ValueError):
            p.audit([2103001, 2103008])

    def test_targets(self):
        log = p.y.history(3810001, 16, (1, -1, -1, 1), p.COEFF)
        a, b = p.targets(log)
        self.assertTrue(torch.equal(a * log.reward, log.a))
        self.assertTrue(torch.equal(b * log.reward, log.b))
        a2, b2 = p.targets(log._replace(reward=-log.reward))
        self.assertTrue(torch.equal(a, -a2))
        self.assertTrue(torch.equal(b, -b2))

    def test_select(self):
        self.assertEqual(p.select({i: {"best": 1} for i in p.SITES}), 0)
        self.assertEqual(p.select({i: {"best": -i} for i in p.SITES}), 3)

    def test_moments(self):
        law = p.y.true_score((-1, 1, -1, 1), p.COEFF)
        for i in range(8):
            m = (law[i::8] * p.y.VALUES[i::8, 3]).mean()
            self.assertEqual(m.item(), -p.y.VALUES[i, 2].item() / 4)

    def test_train_matches_literal(self):
        log = p.y.history(3810002, 8, (-1, -1, 1, 0), p.COEFF)
        stack = p.o.t.make(3810003)
        fit = p.h.initialize(3810004)
        batch = p.prepare(stack, log, 3810005, 16)
        prefix = p.o.setup(stack, p.h.inputs(3810005, log.r, 16))
        for site in p.SITES:
            delta = p.o.write(fit, batch.r)
            train = p.features(stack, batch, delta, slice(None), site)
            state = p.o.begin(prefix, fit, batch.r, "literal")
            control = p.o.begin(prefix, fit, batch.r, "direct")
            for j, word in enumerate((p.o.decision_token(8), p.o.token(log.a, log.z))):
                rec = p.tick(stack, fit, state, word, site, j == 1)
                alt = p.tick(stack, fit, control, word, site, j == 1)
                expect = p.h.read(fit, train[j], batch.route if j else None)
                torch.testing.assert_close(expect, rec.logit, rtol=0, atol=1e-10)
                torch.testing.assert_close(alt.logit, rec.logit, rtol=0, atol=1e-10)
                state, control = rec.next, alt.next

    def test_payments(self):
        stack = p.o.t.make(3810006)
        fit = p.h.initialize(3810007)
        r, env = p.y.draw(3810008, 5, (1, -1, 1, 1), p.COEFF)
        x = p.h.inputs(3810009, r, 24)
        cache = p.o.setup(stack, x)
        calls = []

        def ask(a):
            calls.append(a)
            return env.ask(a)

        def finish(a, b):
            calls.append(b)
            return env.finish(a, b)

        obs, _ = p.decide(stack, fit, cache, x, ask, finish, 1, "reset")
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(obs.a, calls[0]))
        self.assertTrue(torch.equal(obs.b, calls[1]))


if __name__ == "__main__":
    unittest.main()
