"""Tiny hand-built REED example."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_reed_read as read

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Reed(unittest.TestCase):
    def test_probe(self):
        a, b = [0, 1, 0], [1, 1, 0]
        labels = read._labels(
            {"roles": [0, 1, 0, 1], "calls": [[a, a], [a, a], [a, b], [b, a]]}, 4
        )
        x = np.zeros((8, 3, 2))
        for i, (role, change) in enumerate(labels.T):
            x[i, 0] = [-role, -role * change]
            x[i, 1] = -x[i, 0]
            x[i, 2] = [0, change]
        x[4:] = 2 * x[:4][::-1]
        alpha, scores = read._probe(x, labels)
        self.assertEqual(alpha.shape, (3, 4))
        np.testing.assert_array_equal(np.sign(scores[[0, 4]]), labels[:, ::-1])
        np.testing.assert_array_equal(np.sign(scores[3]), labels[1, ::-1])
        np.testing.assert_allclose(scores[1], -scores[2])

    @unittest.skipIf(torch is None, "requires torch")
    def test_spans(self):
        net = SimpleNamespace(
            w={"model.embed_tokens.weight": torch.arange(1030.0).reshape(-1, 1)},
            layer=lambda x, j: x + 1,
        )
        tok = SimpleNamespace(
            encode=lambda s, add_special_tokens: SimpleNamespace(ids=s)
        )
        x, bag, lengths = read._batch(
            net, tok, [[[7], [2, 4], [1027]], [[8], [4], [3]]]
        )
        np.testing.assert_array_equal(
            x[0, 0],
            np.array([[3, 4], [1027, 1027], [1033 / 3, 1027]], dtype=np.float32),
        )
        np.testing.assert_array_equal(x[1, 4], x[1, 0] + 6)
        np.testing.assert_array_equal(lengths, [5, 4])
        self.assertEqual(bag[0, 2, 3], 1)
        self.assertEqual(bag[0, 2].sum(), 3)
