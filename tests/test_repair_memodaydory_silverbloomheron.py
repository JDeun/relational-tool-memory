import unittest

import numpy as np
import rtm_repair_memodaydory_silverbloomheron as z


class Exchange(unittest.TestCase):
    def test_symmetry(self):
        seed = 270366001
        rng = z.u.a.stream(seed, 99, 1)
        x, p = rng.normal(size=(2, 31, 7))
        weights = z.narrow(z.u.start(seed))
        self.assertEqual(sum(w.numel() for w in weights), 216)
        for flag in (False, True):
            ref = z.u.predict(x, p, weights, flag, z.shared)
            other = z.u.predict(x, p[:, z.PERM], weights, flag, z.shared)
            np.testing.assert_array_equal(ref, other[:, z.BITS])
        np.testing.assert_allclose(z.external(x, p, weights), ref, atol=1e-12)

    def test_history(self):
        rows = z.batch(270366001, 0)
        self.assertEqual(len(rows), 8)
        self.assertTrue(
            all("plain" in r["scores"] and r["diag"]["revision"] == 3 for r in rows)
        )
