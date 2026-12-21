import unittest

import numpy as np
import rtm_repair_langpair_data as study


class Pairs(unittest.TestCase):
    def test_factorial(self):
        old = study.io.load(study.previous.DEST, study.PINS[7012])
        route, prompt = study.translations(old)
        self.assertEqual(route.shape, (3, 64, 2))
        for k in (1, 2, 3):
            pair, _, lang, _ = study.keys(k)
            np.testing.assert_array_equal(lang, study.keys(0)[2] ^ (k % 2))
            np.testing.assert_array_equal(pair, old["pair"])
            for i, j in np.ndindex(64, 2):
                a = old["route"][i, j].splitlines()
                b = route[k - 1, i, j].splitlines()
                self.assertEqual(len(b), 5)
                self.assertEqual(a[:2] == b[:2], k == 1)
                self.assertEqual(a[2:] == b[2:], k == 2)
                self.assertTrue(b[2].startswith(("Request: ", "요청: ")[lang[i]]))
                self.assertEqual(
                    prompt[k - 1, i, j].replace(". State: pending", ""),
                    route[k - 1, i, j],
                )
        with self.assertRaises(ValueError):
            study.keys(4)
