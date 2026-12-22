import unittest

import numpy as np
import rtm_repair_memoeditmap_feature as p


class Relations(unittest.TestCase):
    def test_number(self):
        a = p.signature("('450m',)", "'0045dm'")
        b = p.signature("(800,)", "'80 kg'")
        self.assertEqual(p.cosine(a[8], b[8]), 1)
        self.assertEqual(p.cosine(a[7], b[7]), 0)
        x = p.signature("(9,4)", "'36W'")
        y = p.signature("(8,3)", "'24 g'")
        self.assertEqual(p.cosine(x[9], y[9]), 1)
        self.assertFalse(p.signature("(0,)", "'4'")[8])

    def test_copy(self):
        a = p.signature("('a b a',)", "'a'")
        b = p.signature("('d d f',)", "'d'")
        c = p.signature("('d d f',)", "'f'")
        self.assertEqual(p.difference(a, [b, c])[1], 1.0)
        x = p.signature("('!left +right',)", "'left'")
        y = p.signature("('+blue !green',)", "'green'")
        self.assertEqual(p.cosine(x[2], y[2]), 1)
        np.testing.assert_array_equal(p.difference(a, [c, b]), -p.difference(a, [b, c]))

    def test_no_other_version(self):
        runs = np.tile(
            [["(5,)", "'5 m'", "'15 m'"], ["(4,)", "'4 m'", "'12 m'"]], (64, 2, 1, 1)
        )
        orig = p.transform(runs)
        runs[:, :, 0, 2] = "'7 m'"
        a = p.transform(runs)
        np.testing.assert_array_equal(a[:, :, 0], orig[:, :, 0])
        self.assertTrue((a[:, :, 1] != orig[:, :, 1]).any())
        runs[:, :, 1, 1:] = runs[:, :, 1, 1:][:, :, ::-1].copy()
        np.testing.assert_array_equal(p.transform(runs), -a)

    def test_fit(self):
        a = np.zeros((4, 64, 2, 2, 10))
        a[..., 1] = [1.0, -1.0]
        self.assertAlmostEqual(p.fit(a)[1], 1024 / 1025)
        with self.assertRaises(ValueError):
            p.fit(a[:2])
