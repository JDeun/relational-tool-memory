"""Tiny hand-specified controls only. No task panel or model is instantiated."""

import unittest

import rtm_repair_memodaydory_tandem_worker as worker

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tandem_fit as fit
    import rtm_repair_memodaydory_tandem_mix as mix


class Protocol(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(
            set(worker.PHASES["fit"][0]),
            {"capture.npz", "training.json", "history.json"},
        )
        self.assertEqual(
            set(worker.PHASES["capture"][0]),
            {"training.json", "history.json", "prompts.json"},
        )
        self.assertFalse(worker.READ_FLAGS & worker.STATE_FLAGS)
        for name in ("fit", "capture"):
            self.assertFalse(
                {"targets.json", "probes.json"} & set(worker.PHASES[name][0])
            )


@unittest.skipIf(torch is None, "torch")
class Contrast(unittest.TestCase):
    def test_orientation(self):
        p = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 1, 0]])
        y = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]])
        z = mix.labels(p, y)
        role = torch.tensor([[1, 0], [0, 1], [0, 1], [1, 0]])
        expected = (2 * y.gather(1, role) - 1).double()
        torch.testing.assert_close(fit.direct(z, role), expected)
        for hard in (False, True):
            torch.testing.assert_close(fit.compose(z, role, hard), expected)
        with self.assertRaises(ValueError):
            mix.labels(p, 1 - y)

    def test_cross_fit(self):
        ids = torch.tensor([0, 0, 1, 1])
        g = torch.tensor(
            [
                [1, 0.5, 0.3, 0.1],
                [0.5, 1, 0.2, 0.3],
                [0.3, 0.2, 1, 0.1],
                [0.1, 0.3, 0.1, 1],
                [0.1, 0.1, 0.1, 0.3],
            ],
            dtype=torch.float64,
        )
        y = torch.tensor(
            [[1, 0, -1], [0, 1, 1], [1, 0, -1], [0, -1, 1]], dtype=torch.float64
        )
        s, coef = mix.paired(g, y, ids)
        y[0, 0] = -1
        edited, _ = mix.paired(g, y, ids)
        self.assertTrue(mix.same(s[:2], edited[:2]))
        self.assertFalse(mix.same(s[2:], edited[2:]))
        torch.testing.assert_close(s[-1], g[-1] @ coef)
        w = mix.balanced(torch.tensor([False, False, True, False]))
        self.assertAlmostEqual(float(w[2]), float(w.sum() / 2), places=6)

    def test_mask(self):
        mask = torch.tensor(
            [
                [False, True, True, True, True, False],
                [False, True, True, True, True, True],
            ]
        )
        h = torch.eye(6)[None].repeat(2, 1, 1)
        z = mix.kernel(h, mask, 1)
        h[:, 0] = 7
        h[0, -1] = 9
        h[1, 1] = 2
        self.assertTrue(mix.same(z[0], mix.kernel(h, mask, 1)[0]))
        torch.testing.assert_close(mix.bins(mask, 4).sum(-1), torch.ones((2, 4)))

    def test_write_read(self):
        h = torch.eye(4)[None].repeat(2, 1, 1)
        z = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, -1.0]])
        axis = torch.tensor([1.0, 0.0, 0.0, 0.0])
        a = mix.inject(h, z, axis, torch.tensor([1, 1]))
        b = mix.inject(h, z, axis, torch.tensor([-1, -1]))
        self.assertTrue(mix.same(a[:, :3], b[:, :3]))
        self.assertTrue(mix.same(a[1], b[1]))
        self.assertEqual(float(a[0, 3] @ axis), 1.0)
        self.assertEqual(float(b[0, 3] @ axis), -1.0)
        arms = torch.stack((a, b), 1)
        y = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
        head = fit.ridge(arms, y)
        self.assertEqual(((fit.design(arms) @ head) > 0).tolist(), (y > 0).tolist())
