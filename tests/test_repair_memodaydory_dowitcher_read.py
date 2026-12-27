import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dowitcher_read as d
import torch


class ReadControls(unittest.TestCase):
    def test_ordered_counts(self):
        with patch.object(d, "spans", return_value=[(0, 5), (6, 11), (12, 13)]):
            ids = d.lexical3(["a b a b a b a"])
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(
            ids.tolist(), [[[1, 2, 1, 3, 4, 5], [2, 1, 2, 4, 3, 6], [1, 0, 0, 0, 0, 0]]]
        )

    def test_products_and_bins(self):
        emb = torch.arange(1, 8, dtype=torch.float32).view(1, 7, 1)
        masks = torch.tensor(
            [[[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1]]],
            dtype=torch.bool,
        )
        self.assertEqual(d.triples(emb, masks).tolist(), [[[15], [0], [0]]])
        self.assertEqual(
            d.bins(emb, masks).tolist(), [[[1, 2.5, 4], [5, 0, 6], [0, 7, 0]]]
        )
        masks[0, 0, 4] = True
        with self.assertRaises(ValueError):
            d.triples(emb, masks)

    def test_gap(self):
        emb = torch.ones((1, 6, 2))
        masks = torch.tensor(
            [[[1, 1, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]],
            dtype=torch.bool,
        )
        self.assertEqual(d.triples(emb, masks).count_nonzero().item(), 0)

    def test_limit(self):
        indices = d._anchors(torch.arange(0, 90, 2))
        self.assertEqual(len(indices.unique()), 32)
        self.assertEqual((int(indices[0]), int(indices[-1])), (0, 88))
        self.assertTrue((indices % 2 == 0).all())

    def setUp(self):
        self.x = torch.tensor(
            [
                [1.0, 0, 1, 0, 1, 0],
                [0, 1, 0, 1, 0, 1],
                [0, 1, 1, 0, 1, 0],
                [0, 0, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
        )
        self.y = torch.tensor([1, 0, 0, 1, 0, 1])
        self.ids = torch.tensor([0, 1, 2, 3, 0, 2])

    def test_nested_exclusion(self):
        arrays = {}
        test, held, apply = d.landmark_estimate(
            "k", self.x, self.y, self.ids, True, arrays
        )
        self.assertEqual(held.shape, self.y.shape)
        self.assertEqual(arrays["basis_k"].shape, (6, 18))
        self.assertEqual(arrays["anchors_k"].shape, (3, 2, 6))
        torch.testing.assert_close(apply(self.x[-1:]), test)
        mask = self.ids == 0
        x = torch.cat((self.x[:-1][~mask], self.x[:-1][mask]))
        excluded, _, _ = d.landmark_estimate(
            "k", x, self.y[~mask], self.ids[~mask], True, {}
        )
        torch.testing.assert_close(excluded, held[mask])
        y = self.y.clone()
        y[mask] = 1 - y[mask]
        _, held2, _ = d.landmark_estimate("k", self.x, y, self.ids, True, {})
        torch.testing.assert_close(held2[mask], held[mask])

    def test_two_copies_and_two_outputs(self):
        y = torch.stack((self.y, 1 - self.y), -1)
        test, held, _ = d.landmark_estimate("k", self.x, y, self.ids, True, {})
        test2, held2, _ = d.landmark_estimate(
            "k",
            self.x.repeat_interleave(2, 0),
            y.repeat_interleave(2, 0),
            self.ids.repeat_interleave(2, 0),
            True,
            {},
            copies=2,
        )
        torch.testing.assert_close(held.repeat_interleave(2, 0), held2)
        torch.testing.assert_close(test.repeat_interleave(2, 0), test2)


if __name__ == "__main__":
    unittest.main()
