"""Check selective interventions and all predictions before using the real panel."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_orbit_pass as worker
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_orbit_train import fit


@unittest.skipIf(torch is None, "requires torch")
class OrbitPass(unittest.TestCase):
    def test_intervention(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        c, w, ids, loc, old = fixture(torch.float32, 988109)
        d = w["model.embed_tokens.weight"].shape[-1]
        rng = np.random.default_rng(988110)
        weights = fit(
            rng.standard_normal((7, 8, 16, d)).astype(np.float32),
            rng.integers(2, size=(8, 16)).astype(bool),
        )
        e = np.array([1, -1] * 4, np.int8)
        net = worker.Orbit(c, w, chunk=2)
        data = worker.run(net, (ids, loc), (ids, loc), e, weights, old)
        self.assertEqual(data["bits"].shape, (len(worker.ARMS), 8))
        self.assertEqual(len(worker.ARMS), len(set(worker.ARMS)))
        for a, b in (
            ("p", "h16"),
            ("positive", "reapply"),
            ("margin", "zeroMargin"),
            ("erase", "erase"),
        ):
            self.assertEqual(data[a].tobytes(), data[b].tobytes())
        self.assertTrue(data["delta"].any())
        bits = dict(zip(worker.ARMS, data["bits"], strict=True))
        for a, b in (("late", "erase"), ("positive", "reapply"), ("read16", "u")):
            np.testing.assert_array_equal(bits[a], bits[b])
        self.assertTrue(bits["yes"].all())
        self.assertFalse(bits["no"].any())
        np.testing.assert_array_equal(bits["recent"], e > 0)
        np.testing.assert_array_equal(bits["full"], data["margin"] > 0)
        self.assertFalse(net._active)
        self.assertIsNone(net._marks)

        np.testing.assert_allclose(
            data["orthogonal"].astype(float) @ weights["read"][0], 0.0, atol=1.0e-6
        )
        np.testing.assert_allclose(data["erase"], data["h17"], atol=1.0e-4, rtol=1.0e-4)

    def test_direction_subsetting(self):
        h = np.random.default_rng(997).standard_normal((7, 8, 16, 7)).astype(np.float32)
        y = np.zeros((8, 16), bool)
        self.assertFalse(fit(h, y)["d"].any())
        y[:3, 11] = True
        r = fit(h, y)
        self.assertTrue(r["d"].any())
        self.assertEqual(r["ma"].shape, (36, 2))

    def test_single_uses_no_partner(self):
        rng = np.random.default_rng(988115)
        w = fit(
            rng.standard_normal((7, 8, 16, 9)).astype(np.float32),
            rng.integers(2, size=(8, 16)).astype(bool),
        )
        p, h = rng.standard_normal((2, 8, 9)).astype(np.float32)
        e = rng.choice([-1, 1], 8)
        a = worker.signals(p, h, e, w)
        e[::2] *= -1
        p[::2] *= -1
        h[::2] *= -1
        b = worker.signals(p, h, e, w)
        for k in ("single_selected", "single_delta"):
            np.testing.assert_array_equal(a[k][1::2], b[k][1::2])
