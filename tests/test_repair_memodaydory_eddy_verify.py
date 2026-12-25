"""Synthetic binding changes. Compare against two complete state recurrences."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_eddy_verify as v
    import rtm_repair_memodaydory_ferry_native as native
    import rtm_repair_memodaydory_ferry_policy as p


@unittest.skipIf(torch is None, "requires torch")
class Scalar(unittest.TestCase):
    def test_transport(self):
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(9321)

            def rand(*shape):
                return torch.randn(*shape, dtype=torch.float64)

            n, d, f, t = 12, 7, 5, 9
            key = rand(n, 3, d)
            beta = rand(n, 3).sigmoid()
            state = rand(n, d, f)
            val = rand(n, 3, f)
            log_g = -rand(n).abs() / 3
            j = torch.arange(n)
            cache = {
                "k": key,
                "beta": beta,
                "v": val,
                "before": state,
                "after": native._step(state, native._unit(key), val, log_g, beta),
                "q": native._unit(rand(n, d)),
                "log_g": log_g,
                "tail_k": native._unit(rand(n, t, 3, d)),
                "tail_v": rand(n, t, 3, f),
                "tail_beta": rand(n, t, 3).sigmoid(),
                "tail_log_g": -rand(n, t).abs() / 5,
                "end_q": native._unit(rand(n, d)),
                "stops": j % 3,
                "ends": t - 1 - j % 2,
            }
            query = native._tail(cache, j, cache["end_q"], reverse=True)
            m = p.Writer(cache, "internal").double()
            role = rand(n).sigmoid()
            sign = 1 - 2 * (j % 2).double()

            def run(b):
                return native.forward(cache, j, *m.offsets(role, b), folded=False)[1]

            before = run(sign)
            after = run(-sign)
            got, prob, scale = v.correct(
                m.state_dict(), role, sign, key[:, 2], query, beta[:, 2], before
            )
            torch.testing.assert_close(got, after, atol=1e-12, rtol=0)
            torch.testing.assert_close(prob, m.read(after), atol=1e-8, rtol=0)
            self.assertTrue((scale < 0).any() and (scale > 0).any())
            back = v.correct(
                m.state_dict(), role, -sign, key[:, 2], query, beta[:, 2], got
            )[0]
            torch.testing.assert_close(back, before, atol=1e-12, rtol=0)
            with self.assertRaises(ValueError):
                v.correct(
                    m.state_dict(), role, sign * 0, key[:, 2], query, beta[:, 2], got
                )

    def test_mismatch(self):
        x = torch.zeros(2, dtype=torch.float64)

        def record(dy, dp, bits):
            return v.summarize(x[:, None], x, x, x[:, None] + dy, x + dp, "01", bits)

        self.assertTrue(record(1e-12, 1e-8, "01")["passed"])
        for args in [(2e-12, 0, "01"), (0, 2e-8, "01"), (0, 0, "00")]:
            self.assertFalse(record(*args)["passed"])
        with self.assertRaises(ValueError):
            record(0, 0, "0")
