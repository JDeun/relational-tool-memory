import unittest

import numpy as np
import rtm_hop_features as f


def embed(s):
    v = np.zeros(12)
    for ch in s:
        v[ord(ch) % 12] += 1
    return v / max(np.linalg.norm(v), 1e-10)


def record():
    def tool(x):
        return {
            "name": x,
            "description": "Returns " + x,
            "parameters": {
                "required": [x],
                "properties": {x: {"type": "string", "description": "Use " + x}},
            },
        }

    return {
        "question": "find food for pet",
        "producer": tool("pet"),
        "observed": "test",
        "options": [tool("food"), tool("pet"), tool("color")],
    }


class Features(unittest.TestCase):
    def test_equivariance(self):
        q = record()
        x, m, d, r = f.arrays([q], embed)
        self.assertEqual(x.shape, (1, 6, 24))
        self.assertEqual(m.sum(), 3)
        q["options"].reverse()
        a, _, b, z = f.arrays([q], embed)
        np.testing.assert_allclose(a[0, :3], x[0, :3][::-1])
        np.testing.assert_allclose(b["embedding"][0, :3], d["embedding"][0, :3][::-1])
        np.testing.assert_equal(z, r[::-1])

    def test_leave_family_out(self):
        _, mask, _, roles = f.arrays([record()] * 6, embed)
        ids = [1] * 6
        groups = list("aabcde")
        a = f.Bank(roles, mask, ids, groups)
        b = f.Bank(roles, mask, [0, 0, 1, 1, 1, 1], groups)
        pa = a.read(roles, mask, groups)
        pb = b.read(roles, mask, groups)
        np.testing.assert_array_equal(pa[:2], pb[:2])
        self.assertGreater(abs(pa - pb).max(), 0.0)
        wrong = a.read(roles, mask, groups, wrong=True)
        self.assertFalse(np.allclose(pa, wrong))
        np.testing.assert_array_equal(pa, a.read(roles, mask, groups))
        with self.assertRaises(ValueError):
            f.Bank(roles, mask, [4] * 6, groups)

    def test_embedding(self):
        q = record()
        q["observed"] = ""
        x, m, _, roles = f.arrays([q], embed)
        self.assertTrue(np.isfinite(x).all())
        a = f.Bank(np.tile(roles, (4, 1, 1)), np.tile(m, (4, 1)), [0] * 4, list("abcd"))
        z = a.read(roles, m)
        self.assertFalse(z[:, :, 4:].any())
