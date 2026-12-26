"""Hand-written SLOOP prefixes. No checkpoint, dataset or validation labels."""

import copy
import inspect
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_sloop_read as read
import torch


class Tokens:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Only a single manually inserted BOS is expected")
        return SimpleNamespace(ids=[int(item) for item in text.split()])


class TinyNet:
    def __init__(self):
        v = torch.arange(40, dtype=torch.float32)
        self.w = {"model.embed_tokens.weight": torch.stack((v, -v), dim=1)}
        self.layers = []

    def layer(self, x, j):
        self.layers.append(j)
        if j <= 2:
            return x + (j + 1)
        if j in (3, 4):
            return x.cumsum(dim=1)
        raise AssertionError("Unexpected block")


class Visible(dict):
    def __getitem__(self, key):
        if key not in ("calibration", "slots"):
            raise AssertionError("Validation outcome accessed")
        return super().__getitem__(key)


SAME = [[0, 1, 0], [1, 0, 1]]
FLIP = [[0, 1, 0], [1, 1, 0]]
TOY = [
    ["2", "3", "4 5", "6", "7"],
    ["8 9", "10 11", "12", "13", "14 15 16"],
]


def prefixed(net, prompts):
    with redirect_stdout(StringIO()):
        return list(read.prefix_batches(net, Tokens(), prompts, 0))


class SloopRead(unittest.TestCase):
    def setUp(self):
        self.net = TinyNet()
        self.rows = prefixed(self.net, TOY)[0]
        self.history = Visible(
            calibration=[
                [
                    [copy.deepcopy(pair) for pair in triples]
                    for triples in ((FLIP, FLIP, SAME), (SAME, SAME, SAME))
                ]
            ],
            slots=[[0, 0], [0, 1]],
        )
        self.d = torch.tensor([1.0, 0.0])
        self.which, self.rho = read.select(self.history)

    def test_prefix_boundaries_and_selected_heading(self):
        self.assertEqual(self.net.layers, [0, 1, 2])
        self.assertEqual(self.rows[0][0].tolist(), list(range(1, 8)))
        self.assertEqual(self.rows[0][1], ((2, 3, 5), (5, 6, 7)))
        self.assertEqual(self.rows[1][1], ((3, 5, 6), (6, 7, 10)))
        np.testing.assert_array_equal(self.which, [0, 1])
        np.testing.assert_allclose(self.rho, [2 / 3, 2 / 3])
        result, spans, delta = read.compact(
            self.net, self.rows, self.which, self.rho, self.d
        )
        self.assertEqual(self.net.layers[-2:], [3, 4])
        self.assertEqual(spans, [(0, 1, 3), (0, 1, 4)])
        self.assertTrue((delta[:, 0, 0] > 0).all())
        self.assertTrue((delta[..., 1] == 0).all())
        self.assertTrue((delta[0, 2:] == 0).all())
        for i, (start, stop) in enumerate(((2, 5), (6, 10))):
            self.assertTrue(
                torch.equal(result[0][i, stop - start - 1], self.rows[i][2][stop - 1])
            )
            self.assertTrue((delta[i, : stop - start - 1, 0] > 0).all())

    def test_memory_sign_and_final_token(self):
        arms, _, moved, cost = read.inspect_batch(
            self.net, self.rows, self.which, self.rho, self.d
        )
        self.assertEqual(cost.tolist(), [[7, 3, 10, 4], [10, 4, 10, 4]])
        self.assertTrue(moved.all())
        self.assertTrue((arms["internal"][:, 2] > arms["zero"][:, 2]).all())
        self.assertTrue((arms["reversed"][:, 2] < arms["zero"][:, 2]).all())
        self.assertTrue(torch.equal(arms["output"][:, 2:], arms["zero"][:, 2:]))
        self.assertTrue(torch.equal(arms["matched4"][0], arms["front"][0]))
        self.assertTrue(torch.equal(arms["matched4"][1], arms["back"][1]))
        self.assertEqual(arms["lexical"].sum(1).tolist(), [2, 3])
        self.assertEqual(arms["lexical"][1].nonzero().flatten().tolist(), [14, 15, 16])
        x = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]]])
        delta = read.write(x, [3], [1.0], self.d)
        self.assertEqual(delta[0, :, 0].sign().tolist(), [1.0, -1.0, 0.0])
        self.assertTrue(torch.equal(read.write(x, [3], [1.0], -self.d), delta))
        self.assertTrue(torch.equal(read.write(x, [3], [-1.0], self.d), -delta))

    def test_correction_retraction_reapplication(self):
        before = copy.deepcopy(self.history)
        corrected = read.repair(self.history)
        choice, strength = read.select(corrected)
        np.testing.assert_array_equal(choice, self.which)
        np.testing.assert_array_equal(strength, [1, 1])
        baseline, _, _ = read.compact(self.net, self.rows, self.which, self.rho, self.d)
        features, proof = read.replay(
            self.net, self.rows, self.history, self.d, baseline
        )
        self.assertEqual(self.history, before)
        self.assertEqual(read.repair(corrected), corrected)
        self.assertTrue(all(proof.values()))
        self.assertTrue(torch.equal(features[0], features[2]))
        self.assertTrue(torch.equal(features[1], features[3]))
        self.assertTrue((features[1, :, 2] > features[0, :, 2]).all())

    def test_only_training_calls_define_direction(self):
        self.assertEqual(
            list(inspect.signature(read.capture).parameters),
            ["checkpoint", "prompts", "histories", "train"],
        )
        examples = torch.tensor([[2.0, 0.0], [-3.0, 0.0]])
        learned = read.direction(examples, {"calls": [FLIP, SAME]})
        self.assertTrue(torch.equal(learned, self.d))
        reversed_axis = read.direction(examples, {"calls": [SAME, FLIP]})
        self.assertTrue(torch.equal(reversed_axis, -self.d))
        with self.assertRaises(ValueError):
            read.direction(examples, {"calls": [SAME, SAME]})

    def test_padded_mixed_rows_equal_singletons(self):
        batches = prefixed(self.net, TOY * 4 + [TOY[0]])
        self.assertEqual(list(map(len, batches)), [8, 1])
        self.assertTrue(torch.equal(batches[-1][0][2], self.rows[0][2]))
        mixed, _, _, _ = read.inspect_batch(
            self.net, self.rows, self.which, self.rho, self.d
        )
        for i, toy in enumerate(TOY):
            single = prefixed(self.net, [toy])[0]
            self.assertTrue(torch.equal(single[0][2], self.rows[i][2]))
            sl = slice(i, i + 1)
            solo, _, _, _ = read.inspect_batch(
                self.net, single, self.which[sl], self.rho[sl], self.d
            )
            for arm, values in mixed.items():
                torch.testing.assert_close(values[sl], solo[arm], msg=arm)
