import unittest

import numpy as np
from test_repair_memofield_results import get


class FrozenBound(unittest.TestCase):
    def test_replay(self):
        y = get(7988)
        for key, val in get(7989).items():
            np.testing.assert_allclose(y[key], val, atol=1e-12, rtol=0)
        full, chosen, menu, truth, free, gain, loss, changed = np.moveaxis(
            y["table"], -1, 0
        )
        np.testing.assert_allclose(chosen - full, gain - loss, atol=1e-12, rtol=0)
        for a, b in (
            (chosen, menu),
            (full, menu),
            (menu, truth),
            (menu, free),
            (gain + loss, changed),
        ):
            self.assertTrue(np.all(a <= b + 1e-12))
        self.assertTrue(y["possible"].all())

    def test_no_promotion(self):
        for n in (7979, 7985):
            y = get(n)
            self.assertFalse(y["keep"].any())
            self.assertFalse(y["superior"].any())
        self.assertTrue(get(7985)["preserved"].all())
        self.assertTrue(np.all(get(7985)["vsFull"] < 0))
