import unittest

import rtm_repair_memodaydory_nautilus as n
import torch


class DelayedFeedback(unittest.TestCase):
    def test_seed_boundaries(self):
        self.assertEqual(len(n.audit([2003001])[0]), 6)
        for bad in ([2003001, 2003006], [2003995]):
            with self.assertRaises(ValueError):
                n.audit(bad)

    def test_basis(self):
        basis = n.walsh()
        self.assertTrue(
            torch.equal(basis.T @ basis, 32 * torch.eye(32, dtype=torch.long))
        )
        self.assertEqual(basis[0, 26].item(), -1)
        self.assertEqual(basis[31, 26].item(), 1)
        bits = basis[:, [1, 2, 4, 8, 16]]
        self.assertTrue(torch.equal(n.address(*bits.T), torch.arange(32)))

    def test_hidden_free(self):
        self.assertEqual(n.Log._fields, ("reports", "a", "z", "b", "reward"))
        log = n.history(3720501, 48, (1, -1, 1))
        self.assertEqual(set(log.reward.tolist()), {-1, 1})
        self.assertTrue(
            torch.equal(
                n.estimate(log)[0], n.estimate(n.Log(*(v.flip(0) for v in log)))[0]
            )
        )

    def test_fit_and_decide(self):
        basis = n.walsh()
        for s, t, d in n.WIRES:
            x, w, a, z, b = basis[:, [1, 2, 4, 8, 16]].T
            # Synthetic balanced frame with 6 signed votes per row.
            scale = t * b * z * w * (a**d)
            reward = torch.cat(
                [
                    scale,
                    scale,
                    scale,
                    s * scale * a * x,
                    torch.ones_like(a),
                    -torch.ones_like(a),
                ]
            )
            reports = torch.stack((x, w), 1)
            log = n.Log(
                reports.repeat(6, 1), a.repeat(6), z.repeat(6), b.repeat(6), reward
            )
            q, c, found = n.estimate(log)
            self.assertTrue(n.recovered((s, t, d), found))
            torch.testing.assert_close(q, c)
            self.assertTrue(torch.equal(n.first(q, reports), x * s))
            self.assertTrue(torch.equal(n.second(q, reports, a, z), t * w * z * a**d))

    def test_thresholds(self):
        a = torch.ones(32, dtype=torch.long)
        for prob in (29, 30):
            for key, hits in ((a, prob), (-a, 16)):
                out = n.emit(a, key, a, torch.arange(32), prob)
                self.assertEqual(int((out == a).sum()), hits)
        with self.assertRaises(ValueError):
            n.emit(a * 0, a, a, a, 29)

    def test_routing(self):
        initial = n.o.initialize(3720502)
        fit = n.copy(initial, True)
        h = torch.arange(32, dtype=n.DT).reshape(4, 8) / 8
        word = torch.arange(12, 16)
        torch.testing.assert_close(n.routed(fit, h, word), n.o.classify(initial, h, 1))
        with torch.no_grad():
            fit.right[2, -1] += 2
        torch.testing.assert_close(
            n.routed(fit, h, word) - n.o.classify(initial, h, 1),
            torch.tensor([0, 2, 0, 0], dtype=n.DT),
        )

    def test_direct_uses_selected(self):
        reports = torch.tensor([[1, 1], [-1, -1]])
        called = []

        def finish(a, b):
            called.append((a, b))
            return b

        obs = n.direct(n.walsh()[:, 26].to(n.DT), reports, lambda a: -a, finish)
        self.assertEqual(len(called), 1)
        self.assertTrue(torch.equal(obs.b, -reports[:, 1]))
        self.assertTrue(torch.equal(called[0][0], obs.a))


if __name__ == "__main__":
    unittest.main()
