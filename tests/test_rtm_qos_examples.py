import unittest
from unittest.mock import patch

import numpy as np
import rtm_qos_examples as examples


class ExampleTest(unittest.TestCase):
    def test_split(self):
        rng = np.random.default_rng(506101001)
        people, tools = rng.permutation(142), rng.permutation(4500)
        for r in range(2):
            a, b, pool = examples.split(r)
            self.assertEqual((len(a), len(b)), (47, 24))
            np.testing.assert_array_equal(np.r_[a, b], people[71 * r : 71 * (r + 1)])
            np.testing.assert_array_equal(pool, tools[2250 * r : 2250 * (r + 1)])
        with self.assertRaises(ValueError):
            examples.split(2)

    def test_causality_and_alignment(self):
        columns = np.arange(16)
        src = 1.0 + 100 * np.arange(16)[None, :, None] + columns

        def cell():
            return examples._cell(src, 0, columns, 1, 12, 0, False)

        h, y, c = cell()
        self.assertEqual(h.shape, (8, 12, 12))
        chosen = np.rint(np.exp(h[:, 0]) - 1).astype(int)
        np.testing.assert_allclose(
            np.exp(h), 1 + 100 * np.arange(12)[None, :, None] + chosen[:, None]
        )
        np.testing.assert_allclose(y, 1201 + chosen[:, :4])
        np.testing.assert_allclose(np.exp(c), 1201 + chosen[:, 4:])
        self.assertTrue(all(len(set(row)) == 12 for row in chosen))
        self.assertTrue((np.abs(chosen[4:, :4:2] - chosen[4:, 1:4:2]) == 1).all())
        src[:, 13:] = np.nan
        for before, after in zip((h, y, c), cell(), strict=True):
            np.testing.assert_array_equal(before, after)
        src[:, 12] = 2.0
        h2, y2, c2 = cell()
        np.testing.assert_array_equal(h, h2)
        self.assertTrue(np.all(y2 == 2) and np.all(c2 == np.log(2)))
        src[:, 12] = np.nan
        h3, y3, c3 = cell()
        np.testing.assert_array_equal(h, h3)
        self.assertTrue(np.isnan(y3).all() and np.isnan(c3).all())

    def test_coverage(self):
        past = np.full((12, 13), 1.0)
        past[:3, 0] = np.nan
        past[:4, 1] = np.nan
        result = examples._select(past, np.random.default_rng(34))
        self.assertTrue(all(0 in row and 1 not in row for row in result))
        past[3, 0] = np.nan
        self.assertIsNone(examples._select(past, np.random.default_rng(34)))

    def test_schedule(self):
        # Small backing storage with the public axis shape, no full tensor.
        mini = np.arange(64, dtype=np.float64)[None, :, None] + 1
        array = np.broadcast_to(mini, (142, 64, 4500))
        with patch.object(examples, "split", return_value=([1], [2, 3], np.arange(12))):
            for r, train, lo, hi, sites in [
                (0, True, 12, 32, 1),
                (0, False, 32, 48, 2),
                (1, False, 48, 64, 2),
            ]:
                data = examples.samples(array, r, train)
                times = np.tile(np.repeat(np.arange(lo, hi), 8), sites)
                np.testing.assert_equal(data["time"], times)
                np.testing.assert_equal(
                    data["site"], np.repeat(np.arange(sites), 8 * (hi - lo))
                )
                np.testing.assert_equal(
                    data["near"], np.tile([False] * 4 + [True] * 4, sites * (hi - lo))
                )
                np.testing.assert_allclose(np.exp(data["h"][:, -1, 0]), times)
                np.testing.assert_array_equal(data["targets"][:, 0], times + 1)
        with self.assertRaises(ValueError):
            examples.samples(mini, 0, True)
