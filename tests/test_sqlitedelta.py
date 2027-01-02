import json
import unittest

import rtm_sqlitedelta as m
import torch


class Delta(unittest.TestCase):
    def test_sqlite(self):
        z = m.study(range(468566001, 468566002))
        reloaded = json.loads(json.dumps(z, allow_nan=False))
        self.assertEqual(len(reloaded["database"]), 24)
        self.assertGreater(max(z["errors"]["naive"]), 1.0e-6)
        for (keys, _, target, action, result), (rule, _, _) in zip(
            z["public"], z["private"], strict=True
        ):
            self.assertNotIn(target, keys)
            self.assertEqual(result, rule == action)

    def test_overwrites(self):
        a = torch.tensor([[1.0, 0.8]], dtype=m.DT)
        b = torch.ones_like(a)
        for k, expected in (
            ([1, 0], [0, 0]),
            ([0, 1], [0.8, 0]),
            ([0.6, 0.8], [0.512, -0.384]),
        ):
            keys = torch.tensor([[[1, 0], k]], dtype=m.DT)
            self.assertTrue(
                torch.allclose(
                    m.shift(keys, a, b, 0), torch.tensor([expected], dtype=m.DT)
                )
            )
            v = torch.tensor([[[1.0, 0.0], [0.5, 1.0]]], dtype=m.DT)
            self.assertTrue(
                torch.allclose(m.write(keys, v, a, b), m.expand(keys, v, a, b))
            )
        later = b.clone()
        later[:, 1] = 0.0
        self.assertFalse(
            torch.allclose(m.write(keys, v, a, b), m.expand(keys, v, a, later))
        )
