import unittest

import numpy as np
import rtm_repair_transferpanel_data as data


class TransferInputs(unittest.TestCase):
    def test_signed_difference(self):
        x = np.random.default_rng(7).normal(size=(1024, 2))
        y = data.paired(x).reshape(64, 2, 2, 2, 2, 2)
        np.testing.assert_array_equal(y[:, 0], -y[:, 1, ::-1, ::-1])
        np.testing.assert_array_equal(data.paired(x + 0), data.paired(x))
        with self.assertRaises(ValueError):
            data.paired(x[:-1])
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            data.paired(x)

    def test_new_requests(self):
        meta, raw = data.report()
        self.assertEqual(meta["run"], 7000)
        self.assertEqual(raw["weights"].shape, (2, 2, 2))
        self.assertTrue((np.linalg.matrix_rank(raw["weights"]) == 2).all())
        self.assertEqual(len({s.splitlines()[2] for s in raw["route"].ravel()}), 64)
        pair, side, lang, _ = data.keys()
        np.testing.assert_array_equal(raw["pair"], pair)
        np.testing.assert_array_equal(np.bincount(side), [32, 32])
        np.testing.assert_array_equal(np.bincount(lang), [32, 32])
        np.testing.assert_array_equal(np.bincount(pair.ravel()), 16)
