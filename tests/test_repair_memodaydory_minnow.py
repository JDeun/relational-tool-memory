import unittest

import rtm_repair_memodaydory_minnow as m
import torch


class Rewind(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(len(m.audit([2109001])[0]), 4)
        with self.assertRaises(ValueError):
            m.audit([2109001, 2109003])

    def test_address(self):
        r = m.y.VALUES[:8, :3]
        _, _, k = m.coordinates(r)
        self.assertEqual(k.shape, (8, 3))
        self.assertFalse(k[:, 0].any())
        self.assertTrue(torch.equal(k[:, 1:], (r[:, :2] > 0).long()))

    def test_backup(self):
        r = m.y.VALUES[:8, :3]
        matrix = torch.arange(192).reshape(8, 4, 3, 2)
        cache = m.o.g.cache.Cache(None, matrix)
        original = m.backup(cache, r)
        self.assertEqual(original[0].shape, (8, 3, 3))
        changed = matrix.clone()
        i, j, k = m.coordinates(r)
        changed[i, j, :, k] = -1
        restored = m.restore(cache._replace(state=changed), original)
        self.assertTrue(torch.equal(restored.state, matrix))

    def test_energy(self):
        z = torch.tensor([-1, 1])
        first = torch.tensor([1, 1])
        rule = m.s.Rule(1, torch.tensor([0, 1, 0, 1]), torch.ones(4, dtype=torch.long))
        mat = torch.zeros((2, 4, 3, 2), dtype=m.o.DT)
        mat[0, 1, 1, 0] = 3
        mat[1, 2, 0, 1] = -4
        state = m.o.State((m.o.g.cache.Cache(None, mat), None, None), None)
        early = m.o.Record(state, *([None] * 7))
        self.assertEqual(m.gap(early, rule, first, z).tolist(), [-3, 4])
        self.assertEqual(m.a.read(state, rule, first, z).tolist(), [-1, 1])


if __name__ == "__main__":
    unittest.main()
