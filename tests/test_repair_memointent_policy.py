import unittest

import numpy as np
import rtm_repair_memointent_policy as p


class Match(unittest.TestCase):
    def test_vectors(self):
        x = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])[None, None]
        a, b = p.cosine(x)
        np.testing.assert_allclose(a, [[[1, -1]]])
        np.testing.assert_allclose(b, [[[2, -2]]])
        np.testing.assert_array_equal(p.cosine(x * 0), 0)
        np.testing.assert_allclose(p.cosine(x[:, :, [1, 0, 2, 3]]), -np.asarray([a, b]))

    def test_chars(self):
        self.assertEqual(p.grams(" A  BAB "), p.grams("a bab"))
        self.assertEqual(p.grams("나다나다")["나다"], 2)

    def test_votes(self):
        np.testing.assert_array_equal(
            p.sign(np.array([1e-12, -1e-12, 2e-12, -1])), [0, 0, 1, -1]
        )
