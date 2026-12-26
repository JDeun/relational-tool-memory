import unittest

import torch
from rtm_repair_memofollow_layer import Follow


class Writes(unittest.TestCase):
    def test_ablate(self):
        z = torch.tensor([[1.0, -1.0, -1.0, -1.0, 1.0, 0.2, 0.3, 0.1, 0.4]])
        m = Follow(16)
        torch.testing.assert_close(
            m.inputs(z)[-1][0, 4:8], torch.tensor([1.0, 1.0, -1.0, -1.0])
        )
        torch.testing.assert_close(m(z), m(z, "joint") + m(z, "individual"))
        w = m(z)
        z[:, 1] *= -1
        t = m(z)
        torch.testing.assert_close(w[:, 1:3], t[:, 1:3])
        self.assertFalse(torch.equal(w[:, 3], t[:, 3]))

    def test_size_and_amount(self):
        m = Follow(8, True)
        self.assertEqual(
            sum(w.numel() for w in m.parameters()),
            sum(w.numel() for w in Follow(8).parameters()),
        )
        z = torch.randn(7, 9)
        w = m(z)
        z[:, :4].neg_()
        torch.testing.assert_close(w, m(z))
