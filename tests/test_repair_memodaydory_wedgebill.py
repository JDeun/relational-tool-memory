import unittest

import rtm_repair_memodaydory_wedgebill as w
import torch


class TaskTests(unittest.TestCase):
    def test_known_direction(self):
        p = w.b.Params(0.5, 0.5, 0.25)
        tree = w.b.tree(p)
        tab = w.branches(p)
        i = torch.tensor([3, 7, 9, 17, 31, 37, 43, 63])
        z = torch.zeros(8, dtype=w.q.D)
        act, counts = w.plan(tab, i, (z, z + 1), True)
        self.assertTrue(torch.equal(act[:, 0], tree.first[i]))
        self.assertTrue(torch.equal(act[:, 1:], tree.second[i]))
        act, counts = w.plan(tab, i, (z + 0.5, z - 0.25), True)
        self.assertTrue((act == -1).all())
        self.assertEqual(counts["invariant"], 8)
        self.assertEqual(counts["planned"], 0)

    def test_projection(self):
        u = torch.eye(8, dtype=w.q.D)[0]
        x = (
            torch.tensor([[-1.0, 2.0], [0.0, 0.0], [0.2, -0.2]], dtype=w.q.D)[..., None]
            * u
        )
        a, d = w.components(x, u, 0.6)
        self.assertGreater(d[0], 0)
        self.assertEqual(a[-1], 0.0)
        for r in (-1.0, 0.0, 0.8):
            torch.testing.assert_close(
                (1 + a + r * d) / 2, w.q.direct(x, torch.full_like(a, r), u, 0.6)
            )

    @torch.no_grad()
    def test_repair(self):
        torch.manual_seed(23880008)
        axis = torch.eye(8, dtype=w.q.D)[0]
        p = w.b.Params(0.5, 0.5, 0.25)
        net = w.q.Reader().double()
        net.v.uniform_(-1, 1)
        obs, ask, x, y = w.trial(23880009, 6, axis, w.b.Law())
        rec, d, _, _ = w.compare(
            obs, ask, x, y, (axis, 0.6), w.branches(p), p, w.b.tree(p)
        )
        out = w.repair(net, d, rec, p)
        self.assertEqual(out["valid"], out["initial"] + out["extra"])
        self.assertLessEqual(out["extra"], out["affected"])
        self.assertEqual(out["capacity"], 24)
        self.assertEqual(out["changed"], out["fixed"] + out["lost"])
