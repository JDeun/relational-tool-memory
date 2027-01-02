import unittest
from itertools import product

import rtm_repair_memodaydory_krill as k
import torch


class Restore(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(len(k.audit([2004001, 2004101])), 2)
        with self.assertRaises(ValueError):
            k.audit([2004003, 2004006])

    def test_direction(self):
        q = torch.tensor([[0, 0, 0], [1, 2, 3], [1, 0, 0], [-1, 1, 1]], dtype=k.DT)
        u = k.axis(q)
        torch.testing.assert_close((q * u).sum(1), torch.zeros(4, dtype=k.DT))
        torch.testing.assert_close((u * u).sum(1), torch.ones(4, dtype=k.DT))

    def test_decode(self):
        q = torch.arange(12, dtype=k.DT).reshape(4, 3) - 2
        m = torch.arange(24, dtype=k.DT).reshape(4, 3, 2) / 4 - 3
        u = k.axis(q)
        signs = torch.tensor(list(product(k.SIGNS, repeat=2)))
        y = k.pack(m, u, signs)
        torch.testing.assert_close(k.project(y, q), k.project(m, q))
        code, recovered, invalid = k.unpack(y, u)
        self.assertFalse(invalid.any())
        self.assertTrue(torch.equal(code, signs))
        torch.testing.assert_close(recovered, m, atol=1e-11, rtol=0)
        with self.assertRaises(ValueError):
            k.pack(m, u, signs * 0)
        self.assertTrue(k.unpack(y * 0, u)[2].all())

    def test_chart(self):
        basis = k.n.walsh()
        for s, t, d in k.n.WIRES:
            main = 27 + 4 * d
            q = (3 * t * basis[:, main] + s * t * basis[:, main ^ 5]).to(k.DT)
            chart = k.compile_actions(q)
            self.assertEqual(chart.polarity, s)
            self.assertEqual(
                chart.responses.tolist(),
                [t * z * a**d for a, z in product(k.SIGNS, repeat=2)],
            )
        self.assertIsNone(k.compile_actions(basis[:, 16].to(k.DT)))

    def test_controls(self):
        c = k.Chart(1, torch.tensor([-1, 1, 1, -1]))
        r = torch.tensor(list(product(k.SIGNS, repeat=2)))
        for single in (True, False):
            obs = k.side(c, r, lambda a: a, lambda a, b: -b, single)
            self.assertTrue(torch.equal(obs.a, r[:, 0]))
            self.assertTrue(torch.equal(obs.b, -r[:, 0] * r[:, 1]))

    def test_written_read(self):
        stack = k.o.t.make(3780001)
        data, env = k.sample(k.n.rng(3780002), 6, (1, -1, 1))
        x = k.n.inputs(3780003, 16, data)
        c = k.Chart(-1, torch.tensor([-1, 1, -1, 1]))
        seen = []

        def request(a):
            seen.append(a.clone())
            return k.ask(env, a)

        obs, errors = k.run_mode(
            stack, k.o.setup(stack, x), c, data, request, env.finish, "double", k.DT
        )
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(obs.a, -data[:, 0]))
        self.assertTrue(torch.equal(obs.b, data.prod(1) * obs.z))
        self.assertLess(errors["next_cache"], 1e-10)


if __name__ == "__main__":
    unittest.main()
