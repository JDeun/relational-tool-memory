import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_switch_pass as job
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_switch_fit import fit, stack


@unittest.skipIf(torch is None, "requires torch")
class Path(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cfg, weights, *_ = fixture(torch.float32, 990811)
        rng = np.random.default_rng(990812)
        cls.net = job.core.Dory(cfg, weights)
        h = rng.normal(size=(5, 8, 6, 2, 2, 8)).astype(np.float32)
        y = rng.integers(0, 2, size=(8, 6, 2), dtype=np.uint8).astype(bool)
        cls.data = stack([fit(h, y, 0, [0, 1, 2, 4, 6, 7])] * 8)
        cls.h = torch.from_numpy(h[0])
        cls.trial = job.fold(cls.net, cls.h, cls.data, 0, k=4)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_paths(self):
        a = self.trial
        self.assertEqual(a["bits"].shape, (20, 24))
        np.testing.assert_array_equal(a["scores"] > 0, a["bits"])
        np.testing.assert_allclose(
            a["scores"][0],
            a["scores"][job.route.ARMS.index("folded")],
            rtol=1e-5,
            atol=1e-6,
        )
        for k in (
            "pre",
            "choice",
            "signal",
            "h6",
            "middle",
            "query",
            "key",
            "weights",
            "h12",
            "h13",
            "slots",
        ):
            np.testing.assert_array_equal(a["positive_" + k], a["restored_" + k])
        self.assertEqual(a["positive_pre"].shape, (24, 3, 4))
        self.assertTrue((a["zero_delta"] == 0).all())
        self.assertTrue(
            (a["positive_slots"][:, -1] == self.h[0].reshape(24, -1).numpy()).all()
        )

    def test_no_target_role_in_memories(self):
        a = self.h[0].reshape(24, -1)
        b = a.clone()
        b[12:16] *= -20
        _, _, m = job.params(self.data, 0)
        x = job.route.assemble(a, m["active"])
        y = job.route.assemble(b, m["active"])
        for key in ("states", "blank"):
            self.assertTrue(torch.equal(x[key][12:16, :2], y[key][12:16, :2]))
        bad = {k: v.clone() for k, v in m["active"].items()}
        bad["coeff"][3, 0, 3] = 1
        with self.assertRaises(ValueError):
            job.route.assemble(a, bad)

    def test_trust(self):
        _, _, m = job.params(self.data, 0)
        p = m["active"]
        x = self.h[0].reshape(24, -1)
        z = job.route.assemble(x, {**p, "trust": torch.zeros(6)})
        self.assertTrue((z["choice"] == 2).all())
        self.assertEqual(z["signal"].count_nonzero().item(), 0)
        v = job.route.assemble(x, {**p, "trust": torch.ones(6)})
        torch.testing.assert_close(v["signal"][:, 2].sum(-1), v["vote"])

    def test_no_other_arm_dependency(self):
        adjusted = {k: v.copy() for k, v in self.data.items()}
        adjusted["edited_vote"] *= -1
        modified = job.fold(self.net, self.h, adjusted, 0, k=4)
        for k in ("choice", "signal", "h6", "middle", "query", "key", "h13"):
            np.testing.assert_array_equal(
                self.trial["positive_" + k], modified["positive_" + k]
            )
        with self.assertRaises(ValueError):
            job.fold(self.net, self.h, adjusted, -1, k=4)
