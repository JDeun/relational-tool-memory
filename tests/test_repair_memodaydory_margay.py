import unittest

import rtm_repair_memodaydory_margay as m
import torch


class Selection(unittest.TestCase):
    def test_controls(self):
        p = torch.tensor([[0.125, 0.375, 0.375, 0.125]], dtype=m.DT)
        self.assertEqual(m.controls(p, "hard").tolist(), [[0, 1, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(m.controls(p, "independent").tolist(), [[0.25] * 4 + [0] * 4])
        self.assertTrue(torch.equal(m.controls(p, "reverse"), m.controls(p, "soft")))
        with self.assertRaises(ValueError):
            m.controls(p, "bogus")

    def test_features(self):
        h = torch.ones((2, 8), dtype=m.DT)
        p = h[:, :4] / 4
        self.assertEqual(m.output_features(h, p).shape, (2, 44))
        coef = m.fit(h, torch.tensor([-1.0, 1.0], dtype=m.DT))
        self.assertEqual(m.encode(m.predict(h, coef)), "00")

    def test_split(self):
        data = {"counts": [[i, 0, 0, 1] for i in range(16)]}
        tr, _, y = m.batch(data, True)
        te, p, z = m.batch(data)
        self.assertTrue(bool((y.prod(1) == -1).all() and (z.prod(1) == 1).all()))
        self.assertFalse(
            set(map(tuple, tr.tolist())).intersection(map(tuple, te.tolist()))
        )
        ids, edited, _ = m.batch(data, edit=True)
        self.assertTrue(torch.equal(ids, te))
        self.assertTrue(torch.equal(edited, p.roll(256, 0)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.batch({"counts": [[0, 1, 2, 3]]})
