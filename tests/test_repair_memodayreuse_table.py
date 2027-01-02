"""Compare compiled decisions with the regular readers on synthetic inputs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodaykeys_layer as kv
    from rtm_repair_memodayprofile_run import Readers
    from rtm_repair_memodayreuse_table import build, lookup


class Tail:
    width, groups, heads, dim, scale = 8, 2, 4, 4, 0.5

    def projected(self, rec, flat):
        return (flat * rec["qgate"]).reshape(-1, 2, 2, 4).mean(2).flatten(1)

    def before(self, skip):
        return skip.tanh()

    def replay(self, h, skip, aux):
        if h.shape != skip.shape or aux.shape != (len(h), 1):
            raise ValueError("Missing per-row residual or auxiliary state")
        return h + skip + aux

    def project(self, final):
        return final


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestDayTable(unittest.TestCase):
    def test_internal_cartesian_product_in_one_replay(self):
        tail = Tail()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            memory = kv.Memory(tail)
            memory.U.fill_(0.3)
            memory.project.weight.copy_(torch.eye(8))
            memory.V.copy_(torch.eye(8).reshape(8, 2, 4))
        reader = SimpleNamespace(memory=[memory], tail=tail, center=torch.zeros(8))
        rec = {
            "h": torch.stack([torch.ones(8), torch.zeros(8)]),
            "query": torch.ones(2, 16),
            "qgate": torch.ones(2, 16),
            "attended": torch.zeros(2, 16),
            "skip": torch.zeros(2, 8),
            "aux": torch.zeros(2, 1),
            "final": torch.zeros(2, 8),
        }
        pairs = torch.cartesian_prod(torch.arange(8), torch.arange(8))
        for column in (0, 1):
            with patch.object(kv, "response", wraps=kv.response) as response:
                table = build(reader, rec, True)
                response.assert_called_once()
                self.assertEqual(response.call_args.args[3].shape, (64, 2, 2, 4))
            self.assertEqual(table.shape, (8, 8))
            self.assertEqual(table.dtype, np.uint8)
            full = {k: v.repeat_interleave(64, dim=0) for k, v in rec.items()}
            reference = Readers.decide(reader, 2, (full, pairs)).numpy()
            np.testing.assert_array_equal(reference, pairs[:, column].numpy())
            np.testing.assert_array_equal(
                lookup(table, pairs.numpy()), reference, strict=True
            )
            rec["h"] = rec["h"].flip(0)

    def test_direct_readers_use_only_one_feature(self):
        values = torch.tensor([[6, 2], [2, 5], [6, 2]])
        for name in ("h", "final"):
            reader = SimpleNamespace(
                binary=SimpleNamespace(score=lambda x: x[:, 0])
                if name == "h"
                else None,
                center=torch.ones(8),
                mu=torch.ones(8, dtype=torch.double),
                w=torch.eye(8, dtype=torch.double)[0],
            )
            for amount in (0.0, 1.0, 2.0):
                features = torch.zeros(2, 8)
                features[0, 0] = amount
                with patch.object(kv, "response", side_effect=AssertionError):
                    table = build(reader, {name: features}, False)
                np.testing.assert_array_equal(
                    table, np.array([int(amount < 1)], dtype=np.uint8), strict=True
                )
                full = {name: features.repeat_interleave(len(values), dim=0)}
                expected = Readers.decide(reader, 0, (full, values)).numpy()
                np.testing.assert_array_equal(
                    lookup(table, values.numpy()), expected, strict=True
                )

    def test_current_order_only_and_no_aliasing(self):
        for table in (
            np.array([1], dtype=np.uint8),
            np.arange(8, dtype=np.uint8)[None, :].repeat(8, 0),
        ):
            pairs = np.array([[0, 3], [1, 7]], dtype=np.int64)
            original = lookup(table, pairs)
            pairs[:, 1] = 1
            updated = lookup(table, pairs)
            np.testing.assert_array_equal(original, [3, 7])
            np.testing.assert_array_equal(updated, [1, 1])
            updated[:] = 0
            np.testing.assert_array_equal(lookup(table, pairs), [1, 1])
            self.assertEqual(lookup(table, pairs[:0]).shape, (0,))

    def test_reject_out_of_range_and_malformed_inputs(self):
        pairs = np.array([[1, 3]], dtype=np.int64)
        for bad in (pairs - 2, pairs + 6, pairs.astype(float), pairs.ravel()):
            with self.assertRaises(ValueError):
                lookup(np.zeros(1, dtype=np.uint8), bad)
        for bad in (
            np.array([2], dtype=np.uint8),
            np.zeros((8, 7), dtype=np.uint8),
            np.zeros(1, dtype=float),
            np.full((8, 8), 8, dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                lookup(bad, pairs)
        with self.assertRaises(ValueError):
            build(None, {"h": torch.zeros(4, 8)}, True)
