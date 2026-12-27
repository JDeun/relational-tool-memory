import unittest

import rtm_repair_memodaydory_kiskadee as k
import torch


class Latent(unittest.TestCase):
    def test_sign(self):
        m = torch.eye(8, dtype=k.D)
        ref = (m[7], m[0], 2 * m[1])
        x = torch.stack([m[1], m[1] + 0.25 * m[0], -m[1]])
        lam = torch.tensor([0.5, -0.5, 0.3], dtype=k.D)
        self.assertEqual((k.decode(x, ref, lam) > 0).tolist(), [True, False, False])
        self.assertTrue(
            torch.equal(k.decode(x, ref, lam) > 0, k.explicit(x, ref, lam) > 0)
        )
        z = k.write(x[:, None], ref, lam, 1.0, False)
        self.assertTrue(
            torch.allclose(k.projections(z[:, 0], ref)[0], k.decode(x, ref, lam))
        )

    def test_unit(self):
        m = torch.eye(8, dtype=k.D)
        y = torch.tensor([1, -1, 1, -1], dtype=k.D)
        s = torch.tensor([1, 1, -1, -1], dtype=k.D)
        x = m[5] + y[:, None] * (m[1] + s[:, None] * m[2])
        a, u, v = k.basis(x, y, s)
        self.assertTrue(torch.equal(a, m[5]))
        self.assertTrue(torch.equal(u, m[1]))
        self.assertTrue(torch.equal(v, 2 * m[2]))
