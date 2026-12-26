"""Cross-fit isolation and independent verification of memory addressing."""

import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import rtm_repair_memodaydory_ladder_pass as worker
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_ladder_fit import fold
    from rtm_repair_memodaydory_ladder_model import Ladder
    from rtm_repair_memodaydory_ladder_train import memory, stack


@unittest.skipIf(torch is None, "uses torch")
class Audit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(990551)
        cfg, w, *_ = fixture(torch.float32, 990552)
        self.net = Ladder(cfg, w, chunk=2)
        self.h = rng.normal(size=(5, 8, 6, 2, 2, 8)).astype(np.float32)
        self.y = rng.integers(2, size=(8, 6, 2)).astype(bool)
        self.s = torch.from_numpy(self.h[:, 0]).reshape(5, 24, 8)

    def checks(self):
        weights = fold(self.h, self.y, 0)
        params = stack(
            [
                {
                    **{"w_" + k: v for k, v in weights.items()},
                    **stack(
                        [memory([0, 2, 3, 4, 5, 7], self.y[0], i) for i in range(6)]
                    ),
                }
            ]
        )
        return worker.run(self.net, self.s, self.s[0].clone(), worker.split(params, 0))

    def test_held_input_and_translation(self):
        first = self.checks()
        self.y[0, 2] = ~self.y[0, 2]
        changed = self.checks()
        for name in ("positive_after13", "positive_p1", "positive_p2"):
            np.testing.assert_array_equal(first[name][8:12], changed[name][8:12])
        np.testing.assert_array_equal(
            first["scores"][:, 8:12], changed["scores"][:, 8:12]
        )
        self.s[0, 2::4] *= -1
        self.s[3, 3::4] *= -1
        after = self.checks()
        en = np.arange(24) % 4 < 2
        np.testing.assert_array_equal(changed["scores"][:, en], after["scores"][:, en])

    def test_queries_and_identity(self):
        result = self.checks()
        for k in ("p1", "p2", "after6", "write5", "write12", "after13"):
            for branch in ("deploy", "restored"):
                np.testing.assert_array_equal(
                    result["positive_" + k], result[branch + "_" + k]
                )
        self.assertGreater(
            np.max(abs(result["positive_p2"] - result["fixed_p2"])), 1e-5
        )
        np.testing.assert_array_equal(result["fixed_p2"], result["erase_p2"])
        np.testing.assert_allclose(
            result["rawScore"], result["scores"][worker.ARMS.index("folded")], atol=2e-6
        )
        self.assertEqual(result["bits"].shape, (len(worker.ARMS), 24))
