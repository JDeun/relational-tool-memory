"""Numerical toy checks with fabricated ledgers. No panel calls."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_duet_fit as fit
    from rtm_repair_memodaydory_duet_bits import ARMS
    from rtm_repair_memodaydory_duet_native import forward


def row():
    def pair(u):
        return [[u, 0, 1], [u, 1, 0]]

    return {
        "x": 3,
        "past": [[0, 0, 1], [0, 1, 1], [3, 0, 1]],
        "chosen": 19,
        "probes": [pair(u) for u in (19, 21, 31)],
    }


@unittest.skipIf(torch is None, "requires torch")
class Fit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.float64) * 0.1

        self.data = {
            "x": rand(6, 11),
            "down": rand(11, 64),
            "scale": rand(64).abs() + 0.01,
            "bias": rand(11),
            "z": rand(6, 64),
        }
        self.rows = [row() for _ in range(3)]
        self.inputs = torch.stack([fit.features(self.rows, m) for m in fit.BRANCHES])
        self.y = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)

    def test_record_isolation(self):
        r = row()
        for mode, n in (
            ("chosen", 5),
            ("withdrawn", 4),
            ("restored", 5),
            ("edited", 5),
        ):
            self.assertEqual(len(fit.records(r, mode)), n)
        chosen = fit.features([r], "chosen")
        edit = fit.features([r], "edited")
        self.assertTrue(torch.equal(chosen[..., 5], -edit[..., 5]))
        self.assertTrue(torch.equal(chosen, fit.features([r], "restored")))
        self.assertEqual(row(), r)
        r["probes"][1:] = [None, None]
        self.assertTrue(torch.equal(chosen, fit.features([r], "chosen")))
        with self.assertRaises(ValueError):
            fit.encode(3, r["past"] + [[3, 1, 0]])

    def test_order(self):
        a = torch.arange(8).reshape(4, 2)
        self.assertTrue(
            torch.equal(fit.expand(a), torch.cat([b.repeat(16, 1) for b in a.chunk(2)]))
        )

    def test_logit_and_gradients(self):
        d, w = (
            torch.randn(*s, dtype=torch.float64, requires_grad=True)
            for s in ((4, 3, 64), (11,))
        )
        score = fit.contrasts(self.data, d, w)
        full = []
        for v in d:
            pred = forward(self.data, v.repeat_interleave(2, dim=0), w)
            full.append((pred["score"] - pred["plain"]).reshape(3, 2))
        ref = torch.stack(full)
        torch.testing.assert_close(score, ref)

        def gradient(arm):
            return torch.autograd.grad(fit.objective(arm, self.y, True), (d, w))

        torch.testing.assert_close(gradient(score), gradient(ref))
        self.assertGreater(
            fit.objective(score, self.y, True).item(),
            fit.objective(score, self.y, False).item(),
        )

    def test_end_to_end(self):
        models = {
            arm: fit.train(self.data, self.inputs, self.y, 991001, arm, steps=3)
            for arm in ("chosen", "single", "memory")
        }
        outputs = fit.infer(self.data, self.rows, models)
        for arm in ARMS:
            self.assertEqual(outputs[arm].shape, (6,))
        for arm in ("withdrawn", "zero"):
            self.assertFalse(outputs[arm].any())
        for a, b in (("hashA", "hashB"), ("chosen", "restored")):
            self.assertEqual(outputs[a].tobytes(), outputs[b].tobytes())
