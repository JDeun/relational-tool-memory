import unittest

import numpy as np
from rtm_overlap_memory import Bank, Memory, Ridge, design, training


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.keys, self.labels = training(
            {2: np.arange(1, 65), 16: np.arange(64, 0, -1)}
        )
        self.r = Ridge(design(self.keys), self.labels)
        self.bank = Bank(self.r)

    def test_condition(self):
        self.assertEqual(len(self.keys), 60)
        x = np.arange(1, 65).reshape(8, 8)
        for k, v in zip(self.keys[:30], self.labels[:30], strict=True):
            own, other, i, sign = k
            matrix = x if (own, other) == (0, 2) else x.T
            wanted = matrix[:, i] if sign == 1 else matrix.sum(1)
            if sign == -1:
                wanted = wanted - matrix[:, i]
            np.testing.assert_allclose(np.exp(v), wanted / wanted.sum())

    def test_locality(self):
        mem = Memory(self.bank, 2)
        before = mem.snapshot()
        mem.put(3, 1)
        np.testing.assert_equal(before[0], mem.slots[0])
        self.assertFalse(np.array_equal(before[1], mem.slots[1]))
        after = mem.snapshot()
        mem.put(3, 0)
        mem.put(3, 1)
        np.testing.assert_equal(mem.snapshot(), after)
        mem.remove(3)
        np.testing.assert_equal(before, mem.snapshot())
        self.assertAlmostEqual(mem.prior().sum(), 1.0)
        with self.assertRaises(ValueError):
            mem.put(14, 1)

    def test_two_writes(self):
        a = Memory(self.bank, 2)
        b = Memory(self.bank, 2)
        a.put(1, 0)
        a.put(2, 1)
        b.put(2, 1)
        b.put(1, 0)
        np.testing.assert_equal(a.snapshot(), b.snapshot())
        np.testing.assert_equal(a.prior(), b.prior())

    def test_removal(self):
        a = Memory(Bank(self.r, mode="erase"), 2)
        before = a.snapshot()
        a.put(5, 0)
        a.put(8, 1)
        np.testing.assert_equal(before, a.snapshot())

    def test_reverse(self):
        a = Memory(Bank(self.r, mode="reverse"), 2)
        b = Memory(self.bank, 2)
        a.put(11, 0)
        b.put(11, 1)
        np.testing.assert_equal(a.snapshot(), b.snapshot())
