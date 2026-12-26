import unittest

import rtm_repair_memodaydory_pigeon as p
import torch


class Tracking(unittest.TestCase):
    def test_no_update(self):
        a = torch.arange(48, dtype=torch.double).reshape(2, 4, 3, 2)
        z, v, s = p.start(a)
        self.assertTrue(torch.equal((z - a[:, None])[0].flatten(1), torch.eye(24)))
        q = torch.ones((2, 4, 3), dtype=a.dtype)
        paths = p.recover(z, v, s, q)
        r = p.score(paths, a, q)
        self.assertEqual(r["spread"], [0, 48, 0, 0])
        self.assertEqual(r["off_original"], 0)
        self.assertEqual(r["unadjusted"]["state_failures"], 48)
        self.assertEqual(r["fixed"]["state_failures"], 0)
        self.assertEqual(r["vector"]["read_failures"], 0)

    def test_two_coupled_axes(self):
        a = torch.ones((2, 4, 3, 2), dtype=torch.double)
        z, v, s = p.start(a)
        d = torch.zeros(2, 4, dtype=a.dtype)
        b = torch.ones(2, 4, dtype=a.dtype)
        k = torch.tensor([0.5, 0.5, 0.0], dtype=a.dtype).expand(2, 1, 4, 3)
        y = torch.ones(2, 1, 4, 2, dtype=a.dtype)
        z = p.advance_runs(z, d, b, k, y)
        v, s = p.transport(v, s, d, b, k)
        self.assertEqual(v[0, 0].tolist(), [0.75, -0.25, 0.0])
        self.assertEqual(float(s[0, 0]), 0.75)
        q = torch.ones((2, 4, 3), dtype=a.dtype)
        reference = p.slate.advance(a, d, b, k, y)
        r = p.score(p.recover(z, v, s, q), reference, q)
        self.assertEqual(r["spread"], [0, 16, 32, 0])
        self.assertEqual(r["off_original"], 32)
        self.assertEqual(r["outside_column_max"], 0)
        self.assertEqual(r["fixed"]["state_max"], 0.25)
        self.assertEqual(r["projected"]["read_failures"], 32)
        self.assertEqual(r["vector"]["read_failures"], 0)
        self.assertEqual(r["vector"]["state_failures"], 0)
        combined = p.combine([r, r])
        self.assertEqual(combined["spread"], [0, 32, 64, 0])
        self.assertEqual(
            combined["fixed"]["state_by_coordinate"][:6], [4, 4, 4, 4, 0, 0]
        )

    def test_lost_feedback(self):
        _, v, s = p.start(torch.zeros((1, 4, 3, 2), dtype=torch.double))
        d = torch.zeros(1, 4, dtype=v.dtype)
        b = torch.ones(1, 8, dtype=v.dtype)
        k = torch.tensor([0.5, 0.5, 0.0], dtype=v.dtype).expand(1, 2, 4, 3)
        v, s = p.transport(v, s, d, b, k)
        self.assertEqual(float(s[0, 0]), 0.75**2)
        self.assertEqual(float(v[0, 0, 0]), 0.75**2 + 0.25**2)

    def test_bad_geometry(self):
        with self.assertRaises(ValueError):
            p.start(torch.zeros(1, 3, 4, 2))
