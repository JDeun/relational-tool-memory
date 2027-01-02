import unittest

import rtm_repair_memodaydory_willowpondswift as m
import torch


class TestPredictive(unittest.TestCase):
    def test_filter(self):
        z = m.study(range(440166001, 440166002))
        self.assertEqual(z["switch"]["method"], "predictive")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, (at, *_) in enumerate(z["checks"]):
            for key, end in [
                ("fixed472", at + 3),
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
                ("cells_c471", at + 2),
            ]:
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_delayed(self):
        init = torch.tensor([0.75, 0.25], dtype=torch.float64)
        prior = init.new_full((1, 2, 1, 1, 1), 0.5)
        state = init[None, :, None, None, None] * init.new_tensor([1.0, 0.0])
        g = init.new_full((1, 1), 0.5)
        for event in (0, 1, None):
            f, r = m.forecast472(
                state,
                init.new_tensor([0.75, 0.09]).view(1, 2, 1),
                init.new_tensor([0.42]),
                prior,
                "update",
            )
            obs = init.new_tensor(
                [1.0, 1.0] if event is None else [0.8, 0.2][:: 1 if event == 0 else -1]
            )[None, None, None, :]
            args = m.posterior472(f, r, g, obs, False)
            for a, b in zip(args, m.posterior472(f, r, g, obs, True), strict=True):
                m.close(a, b)
            state, h, l, z = args
            g = m.adapt472(g, h, l, z, "update")
        self.assertAlmostEqual(
            float(state[..., 1].sum()), 0.5065420175452628, places=12
        )
