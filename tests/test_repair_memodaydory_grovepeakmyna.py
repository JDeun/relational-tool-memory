import unittest

import rtm_repair_memodaydory_grovepeakmyna as r
import torch


class Evidence(unittest.TestCase):
    def test_contrast(self):
        self.assertEqual(len(r.SEEDS), 8)
        p = torch.tensor([[0.25, 0.25, 0.0, 0.25]], dtype=torch.float64)
        b = p.new_full(p.shape, 0.5)
        c = p.new_tensor([[1 / 16, 1 / 16, 0.0, 0.0]])
        raw = p.new_tensor(
            [
                [
                    [3 / 8, 3 / 8, 1 / 4, 7 / 32],
                    [3 / 4, 3 / 4, 1 / 8, 1 / 8],
                    [1.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ]
        )
        _z, w, s = r.prev.moments478(raw, p, b, c)
        v = r.difference478(raw, p, b, c, w, s)
        r.prev.close(v, w * p.new_tensor([[-1 / 39, 0.0, 0.0, 0.0]]))
        r.prev.close(s[:, 0] / w[:, 0], p.new_tensor([17 / 1232]))
        self.assertGreater(abs(s[0, 1]), 1.0e-4)
        r.prev.close(v, r.difference478(raw * 7, p, b, c, w, s))
        r.prev.close(r.amplify478((p * 0, w, p * 0, w), p, r.prev.init(60)), p * 0)

    def test_repair(self):
        z = r.study(range(452366001, 452366002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["contrast_restored"]), 20)
        self.assertEqual(len(z["switch"]["contrast_training"]), 6)
