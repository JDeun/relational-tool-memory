"""Synthetic marker and memory checks for one-record interventions."""

import unittest

import numpy as np
import torch
from rtm_repair_freshtrust_layer import LearnedMemory
from rtm_repair_querybank_layer import QueryMemory
from rtm_repair_reweigh_check import read


class ReweighCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7270)
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        rng.shuffle(route)
        slot = route @ [2, 1]
        order = np.array([4 * i + rng.permutation(4) for i in slot])
        first = rng.choice([-1, 1], size=(16, 2))
        support = rng.normal(size=(16, 4, 4, 6))
        self.data = {
            "index": route,
            "order": order,
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "receipt": np.column_stack([first, -first]).ravel(),
            "beta": rng.normal(size=20),
            "gram": support @ support.swapaxes(-1, -2),
            "cross": np.einsum(
                "tcd,tcid->tci", rng.normal(size=(128, 4, 6)), support[slot]
            ),
        }
        self.hidden = rng.normal(size=(128, 2, 5, 9)).astype(np.float32)

    def test_all_stages_against_existing_layers(self):
        data = self.data
        d, parts, case, signs = read(data, self.hidden)
        self.assertEqual(d.shape, (17, 128))
        self.assertEqual(parts.shape, (17, 128, 2, 2))
        self.assertEqual(case.shape, (17, 128, 2))
        self.assertEqual(signs.shape, (17, 128, 2, 4))
        direction = torch.eye(9, dtype=torch.double)[0]
        beta = data["beta"].copy()
        beta[-4:] = 0
        reader = LearnedMemory(data["gram"], direction, beta)
        memory = QueryMemory(data["gram"], direction)
        order = data["order"]
        variants = torch.tensor(order % 2).repeat_interleave(2, dim=0)
        hidden = torch.tensor(self.hidden.reshape(256, 5, 9))
        for i in range(17):
            receipt = data["receipt"].copy()
            if i in (2, 6, 10, 12):
                receipt *= -1
            if i in (3, 7):
                receipt[::2] *= -1
            if i in (4, 8):
                receipt[1::2] *= -1
            if i in (13, 15):
                receipt[data["historyIndex"][:, 0] == 2] *= -1
            labels = np.stack([receipt[order], -receipt[order]], 1)
            np.testing.assert_array_equal(signs[i], labels)
            keep = {9: 0, 10: 0, 11: 1, 12: 1, 15: 0, 16: 0}.get(i)
            if keep is not None:
                receipt[data["historyIndex"][:, 3] != keep] = 0
            reader.replace(torch.tensor(receipt))
            _, value = reader.read(
                torch.tensor(data["cross"]), torch.tensor(data["index"])
            )
            np.testing.assert_allclose(d[i], value.numpy(), atol=1e-12, rtol=0)
            pair, agree, _ = memory.retrieve(
                hidden, torch.tensor(labels.reshape(256, 4)), variants, torch.zeros(256)
            )
            np.testing.assert_allclose(
                parts[i], pair.reshape(128, 2, 2), rtol=0, atol=1e-12
            )
            expected = pair[:, keep] if keep is not None else agree
            np.testing.assert_allclose(
                case[i], expected.reshape(128, 2) if i >= 5 else 0, rtol=0, atol=1e-12
            )

    def test_masking_and_no_target_dependence(self):
        d, parts, case, signs = read(self.data, self.hidden)
        for x in (d, parts, case, signs):
            np.testing.assert_array_equal(x[14], x[5])
            np.testing.assert_array_equal(x[16], x[9])
        data = self.data.copy()
        data["index"] = np.column_stack([data["index"], np.arange(128)])
        data["beta"] = data["beta"].copy()
        data["beta"][-4:] = 10000
        for x, y in zip((d, parts, case, signs), read(data, self.hidden), strict=True):
            np.testing.assert_array_equal(x, y)
        data["receipt"] = data["receipt"].copy()
        data["receipt"][1::2] *= -1
        new_d, new_parts, new_case, _ = read(data, self.hidden)
        for i in (9, 10, 15, 16):
            np.testing.assert_array_equal(d[i], new_d[i])
            np.testing.assert_array_equal(case[i], new_case[i])
            np.testing.assert_array_equal(parts[i, ..., 1], -new_parts[i, ..., 1])

    def test_zero_span_and_invalid_inputs(self):
        self.hidden[:] = 1
        _, parts, case, _ = read(self.data, self.hidden)
        self.assertFalse(parts.any() or case.any())
        for bad in (
            self.hidden[:, :1],
            self.hidden.astype(float),
            self.hidden * 0,
            self.hidden * np.nan,
        ):
            with self.assertRaises(ValueError):
                read(self.data, bad)
        self.data["order"][0, 0] = self.data["order"][0, 1]
        with self.assertRaises(ValueError):
            read(self.data, self.hidden)
