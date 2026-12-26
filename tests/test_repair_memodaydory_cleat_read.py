"""CLEAT selection on hand-made switch records and a four-channel toy."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cleat_read as read


def records(slots):
    unchanged = [[0, 1, 0], [0, 1, 0]]
    changed = [[0, 1, 0], [0, 0, 1]]
    calls = (unchanged, changed)
    calibration, audit = [], []
    for ctx in range(16):
        role = ctx % 2
        negative = ctx % 2
        table = []
        for values in ((0, 0), (0, 1), (1, 0), (1, 1)):
            parity = values[role] ^ negative
            table.append([[calls[bit], calls[bit ^ parity]] for bit in (0, 1)])
        calibration.append(table)
        audit.append([[calls[negative], calls[0]]])
    return {"slots": slots, "calibration": calibration, "audit": audit}


def manual_layout():
    # Opaque labels, no production device names or instruction families.
    slots, rows = [], []
    for tool in range(8):
        for mode in (0, 1):
            for marker in ("x", "y"):
                for front in (0, 1):
                    for i in range(16):
                        slots.append([2 * tool + mode, front])
                        rows.append(
                            [
                                f"{tool}.{marker}",
                                str(front),
                                str(i % 8),
                                str(1 - front),
                                str((i + 1) % 8),
                            ]
                        )
    return rows, records(slots)


class Tokenizer:
    @staticmethod
    def encode(s, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Special tokens")
        return SimpleNamespace(ids=[1, 2] if s == "long" else [1])


class Toy:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.tensor(
                [[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
            ),
            read.ROOT + "norm.weight": torch.ones(4),
            read.ROOT + "mixer.up_proj.weight": torch.eye(4),
            read.ROOT + "mixer.down_proj.weight": torch.eye(4),
        }

    def norm(self, x):
        return x

    def linear(self, name, x):
        return x @ self.w[name + ".weight"].T

    def layer(self, x, j):
        if j == 3:
            return x + torch.relu(x).square()
        if j == 4:
            return x.cumsum(1)
        return x


@unittest.skipIf(torch is None, "requires torch")
class CleatRead(unittest.TestCase):
    def test_modes_markers_and_role(self):
        rows, history = manual_layout()
        parts, info = read.layout(rows, history)
        self.assertEqual(len(parts), 256)
        self.assertEqual(len({p[0] for p in parts}), 16)
        for i, (ctx, front) in enumerate(history["slots"]):
            side = int(front != ctx % 2)
            self.assertEqual(parts[info["chosen"][i]][1], str(ctx % 2))
            self.assertEqual(info["chosen"][i], info[("front", "back")[side]][i])
            self.assertEqual(info["other"][i], info[("back", "front")[side]][i])
            self.assertEqual(info["m"][i], 1 - 2 * (ctx % 2))
        _, rerouted = read.layout(rows, read.reroute(history, 0))
        affected = np.asarray(history["slots"])[:, 0] == 0
        np.testing.assert_array_equal(
            rerouted["chosen"], np.where(affected, info["other"], info["chosen"])
        )
        np.testing.assert_array_equal(rerouted["m"], info["m"])
        _, reversed_sign = read.layout(rows, read.reverse(history, 0))
        np.testing.assert_array_equal(reversed_sign["chosen"], info["chosen"])
        np.testing.assert_array_equal(
            reversed_sign["m"], np.where(affected, -info["m"], info["m"])
        )
        wrong = records([[ctx & ~1, f] for ctx, f in history["slots"]])
        with self.assertRaises(ValueError):
            read.layout(rows, wrong)
        # Merge the two marker names of different tools.
        for row in rows:
            if row[0] == "1.y":
                row[0] = "0.y"
        with self.assertRaises(ValueError):
            read.layout(rows, history)

    def test_routing_controls_and_replay(self):
        net, tok = Toy(), Tokenizer()
        parts = [("m", "h", body) for body in ("b", "long") * 4]
        batch = read.prefix(net, tok, parts)
        # Before the last token the activation is [1,4,9,16]. Its final
        # position is excluded even when the long segment ends in larger values.
        torch.testing.assert_close(
            batch.channel, torch.tensor([[1.0, 4.0, 9.0, 16.0]] * 8)
        )
        example = {"chosen": np.arange(8), "m": np.ones(8, dtype=int)}
        training = {"calls": [[[0, 1, 0], [0, 0, 1]]] * 8}
        learned = read.learn([batch], example, training, width=2)
        self.assertEqual(learned.tolist(), [[3, 2], [1, 0]])
        example["m"] *= -1
        self.assertEqual(
            read.learn([batch], example, training, width=2).tolist(), [[0, 1], [2, 3]]
        )
        banks = torch.tensor([[0, 2], [1, 3]])
        end = torch.tensor([b - 1 for _, b in batch.spans])
        before = torch.arange(batch.x.shape[1])[None, :] < end[:, None]
        idx = torch.arange(8), end
        paths = []
        for bank in banks:
            h3, h4 = read.routed(net, batch, bank)
            mask = torch.zeros(4)
            mask[bank] = 1
            expected = batch.full.clone()
            expected[before] = batch.x[before] + batch.x[before].square() * mask
            torch.testing.assert_close(h3, expected)
            torch.testing.assert_close(h3[idx], batch.full[idx])
            torch.testing.assert_close(h4, expected.cumsum(1))
            paths.append(h4[idx])
        self.assertTrue((paths[0] != paths[1]).any(-1).all())
        with patch("builtins.print"):
            result, checks = read.collect(net, [batch], banks, 1)
        self.assertTrue(all(checks.values()))
        for key in ("internal", "output", "branch"):
            self.assertEqual(result[key].shape, (2, 8, 8))
        for key in ("direct2", "zero"):
            self.assertEqual(result[key].shape, (8, 8))
        self.assertEqual(result["lexical"].shape, (8, 1024))
        self.assertEqual(result["channel"].shape, (8, 4))
        self.assertEqual(result["cost"].shape, (8, 4))
        torch.testing.assert_close(result["output"][0, :, 4:], result["zero"][:, 4:])
        self.assertTrue(read.controls(net, tok))

        history = records([[i, i % 2] for i in range(8)])
        role, m, _ = read.select(history)
        info = {"chosen": np.arange(8), "role": role[:8], "m": m[:8]}
        restored, flags = read.replay(
            net, [batch], banks, history, info, result["internal"]
        )
        self.assertEqual(restored.shape, (4, 8, 8))
        self.assertTrue(all(flags.values()))
        self.assertTrue(torch.equal(restored[:2], restored[2:]))
        self.assertTrue((restored[0] != restored[1]).any(-1).all())
