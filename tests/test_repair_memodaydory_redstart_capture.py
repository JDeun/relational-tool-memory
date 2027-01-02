"""Handwritten prefixes and mock two-sign kernel for REDSTART."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_redstart_capture as c
import torch


class Net:
    def __init__(self, cfg, w, backend=None):
        self.c = cfg
        self.w = w
        self.gdp = backend

    def layer(self, x, j):
        if not j:
            self.groups = x
        return x.cumsum(1)


def hand():
    net = Net({"linear_num_key_heads": 2}, {"model.embed_tokens.weight": torch.eye(4)})
    ids = torch.tensor([[1, 2, 2, 1, 3, 2, 3], [1, 2, 3, 1, 2, 2, 3]] * 8)
    mask = torch.zeros((16, 3, 7), dtype=torch.bool)
    mask[:, 0, 2] = True
    mask[:, 1, 4] = True
    mask[:, 2, 6] = True
    lengths = torch.full((16,), 7)
    sep = torch.full((16,), 5)
    return net, ids, mask, lengths, sep


def mock_kernel(net, ids, mask, group):
    data = torch.tensor([1.0, -1.0]).view(1, 2, 1, 1).expand(len(ids), 2, 3, 2)
    values = dict.fromkeys(c.PATHS, data)
    values["removed"] = torch.zeros_like(data)
    values["group"] = data.repeat(1, 1, 1, 2)
    return values, dict.fromkeys(c.KERNEL_FLAGS, True)


class Capture(unittest.TestCase):
    def test_selection_and_tie(self):
        fields = torch.ones((2, 3, 2, 1))
        labels = [[1, 1, 1, 1], [0, 0, 0, 0]]
        self.assertEqual(c.select_group(fields, labels), 0)
        fields[1, :, 1] = -10
        self.assertEqual(c.select_group(fields, labels), 1)
        with self.assertRaises(ValueError):
            c.select_group(fields, labels[:1])

    def test_suffixes_and_deduplication(self):
        net, ids, mask, lengths, sep = hand()
        keys, maps = c.control_rows(ids, mask, lengths, sep, 0)
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0], ((1, 0, 0, 0, 0, 2, 3), (6,)))
        self.assertEqual(keys[1], ((1, 2, 0, 1, 0, 2, 3), (6,)))
        self.assertEqual(maps[1].tolist(), [1] * 16)
        position, masked = c.endings(net, ids, mask, lengths, sep, 0)
        for key, x in zip(keys, (position, masked), strict=True):
            h = net.w["model.embed_tokens.weight"][torch.tensor([key[0]])]
            for j in range(5):
                h = net.layer(h, j)
            torch.testing.assert_close(h[0, -1], x[0])

    def test_bar_not_just_previous_token(self):
        tokenizer = SimpleNamespace(
            encode=lambda *a, **kw: SimpleNamespace(
                offsets=[(0, 1), (1, 3), (3, 4), (4, 5)]
            )
        )
        self.assertEqual(c.separators(tokenizer, ["x | y"]).tolist(), [2])

    @patch.object(c, "Tap", Net)
    def test_mock_replay(self):
        net, ids, mask, lengths, sep = hand()
        labels = [[0, 1, 0, 1], [1, 0, 1, 0]] * 4
        info = np.zeros((16, 2, 15), dtype=np.int64)
        info[:, 1, 0] = 1
        old = torch.from_numpy(info[8:, :, 0])
        roles = torch.stack((old, 1 - old, old, 1 - old))
        kernel = Mock(side_effect=mock_kernel)
        stream = io.StringIO()
        with redirect_stdout(stream):
            cache, proof = c.panel(
                net, ids, mask, lengths, info, (roles, True), labels, sep, 0, kernel
            )
        self.assertEqual(
            stream.getvalue().splitlines(), ["completed prefix 0", "completed prefix 1"]
        )
        self.assertEqual(set(proof), c.FLAGS - {"sameTokenBags"})
        self.assertTrue(all(proof.values()))
        self.assertEqual(kernel.call_count, 6)
        self.assertEqual({call.args[3] for call in kernel.call_args_list}, {1})
        self.assertEqual(cache["fields"].shape, (4, 16, 3, 4))
        self.assertEqual(cache["nonzero"].shape, (8, 2))
        self.assertTrue(cache["nonzero"].all())
        self.assertEqual(cache["group"].shape, (16, 2, 3, 4))
        self.assertEqual(cache["small"].shape, (16, 2, 3, 2))


if __name__ == "__main__":
    unittest.main()
