"""Hand-check small integer arrangements independent of the registered designs."""

import unittest

import rtm_repair_memodaydory_puffbird as p


class TestPuffbird(unittest.TestCase):
    def test_single_probe(self):
        # E[K G L]=3/16, with prior odds 2:1:1.
        self.assertEqual(p.weight("N", (1,)), (566, 229, 256))
        self.assertEqual(p.weight("V", (-1,)), (14, 25, 16))

    def test_three_planes_on_one_line(self):
        normals = ((1, 1, 1), (1, 1, 2), (1, 1, 3))
        patterns, _ = p.enumerate_patterns(normals)
        self.assertEqual(len(patterns), 6)
        self.assertNotIn((True, False, True), patterns)
        self.assertNotIn((False, True, False), patterns)

    def test_independent_normals(self):
        normals = ((2, 1, 1), (1, 2, 1), (1, 1, 2))
        patterns, _ = p.enumerate_patterns(normals)
        self.assertEqual(len(patterns), 8)
        for bits, point in patterns.items():
            for bit, w in zip(bits, normals, strict=True):
                self.assertGreater((1 if bit else -1) * p.dot(w, point), 0)
