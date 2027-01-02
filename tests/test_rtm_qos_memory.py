import unittest

import numpy as np
import torch
from rtm_qos_memory import Memory, features, recent_individual, tensor, train


class MemoryTests(unittest.TestCase):
    def test_constant(self):
        h = np.full((7, 12, 12), 1.5)
        h[:, 1:4, :3] = np.nan
        st = tensor(features(h))
        m = Memory()
        picked = m.choose(st)
        self.assertEqual(picked.tolist(), [[0, 1]] * 7)
        obs = torch.full((7, 2), float("nan"), dtype=torch.double)
        self.assertTrue(torch.isfinite(m(st, picked, obs)).all())
        with self.assertRaises(ValueError):
            features(h[:, 1:])

    def test_correlations(self):
        h = np.random.default_rng(53).normal(size=(6, 12, 12))
        h[:, :, 4] = h[:, :, 0]
        h[:, :, 5] = -h[:, :, 1]
        st = tensor(features(h))
        self.assertTrue(np.allclose(st["edge"][:, 0, 0, 0].numpy(), 1))
        self.assertTrue(np.allclose(st["edge"][:, 1, 1, 0].numpy(), -1))
        m = Memory()
        a, t = m.relation(st)
        b, _ = m.relation(st, "reverse")
        self.assertTrue(torch.equal(a, -b))
        self.assertTrue(torch.all((t >= 0) & (t <= 1)))
        idx = torch.tensor([[0, 1]] * 6)
        obs = torch.rand(6, 2, dtype=torch.double)
        original = m(st, idx, obs)
        torch.testing.assert_close(m(st, idx.flip(1), obs.flip(1)), original)
        sub = tensor(features(h[-1:]))
        torch.testing.assert_close(m(sub, idx[-1:], obs[-1:]), original[-1:])
        with self.assertRaises(ValueError):
            m.relation(st, "bad")

    def test_repeat(self):
        rng = np.random.default_rng(123)
        h = rng.normal(size=(12, 12, 12))
        args = (
            tensor(features(h)),
            torch.tensor(h[:, 0, :4]),
            torch.tensor(h[:, 2, 4:]),
            np.tile([0, 1], (12, 1)),
            14,
        )
        for mode in ("inside", "removed", "late"):
            a, x = train(*args, mode, steps=2)
            b, y = train(*args, mode, steps=2)
            np.testing.assert_equal(x, y)
            self.assertTrue(
                all(
                    torch.equal(w, z)
                    for w, z in zip(a.parameters(), b.parameters(), strict=True)
                )
            )

    def test_remove_older_individual_only(self):
        h = np.random.default_rng(1).normal(size=(3, 12, 12))
        h[:, 6:9, :4] = np.nan
        a = recent_individual(h, features(h))
        h[:, :6, :4] = np.random.default_rng(8).normal(size=(3, 6, 4)) + 9
        b = recent_individual(h, features(h))
        for k in ("base", "scale", "own"):
            np.testing.assert_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["edge"], b["edge"]))
        np.testing.assert_equal(b["edge"], features(h)["edge"])
        np.testing.assert_equal(b["own"][:, :, 6], np.full((3, 4), 0.5))

    def test_unsplit(self):
        h = np.random.default_rng(25).normal(size=(4, 12, 12))
        state = tensor(features(h))
        model = Memory("unsplit")
        before = model.relation(state)
        state["edge"][..., 1:5] += 19
        after = model.relation(state)
        for u, v in zip(before, after, strict=True):
            self.assertTrue(torch.equal(u, v))
