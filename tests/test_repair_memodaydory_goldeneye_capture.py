import io
import re
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_goldeneye_capture as s
import torch


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("extra BOS")
        offsets = [m.span() for m in re.finditer(r" ?\S+", text)]
        return SimpleNamespace(ids=list(range(2, 2 + len(offsets))), offsets=offsets)


class FakeNet:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.arange(256, dtype=torch.float32).reshape(
                64, 4
            )
        }
        self.calls = []

    def layer(self, x, i):
        self.calls.append((i, len(x), x.size(1)))
        if i == 1:
            return x + 2
        return x.cumsum(1) + (i + 1)


def inputs():
    text = ["a | B first | A x y | end", "나 | A 새 | B 하 나 | 두 개"] * 4
    text.append("few | B y | A x | e")
    ids, masks, cost = s.d.tokens(Tokenizer(), text)
    info = np.zeros((9, 2, 15), dtype=np.int64)
    info[:, 1, 0] = 1
    info[6, :, 0] = [1, 0]
    edited = np.array([[True, False], [False, False], [False, False], [True, False]])
    prior = info[-len(edited) :].copy()
    new = prior.copy()
    new[:, :, 0][edited] ^= 1
    return ids, masks, cost[:, 0], info, edited, [prior, new, prior.copy(), new.copy()]


class GoldeneyeCaptureTest(unittest.TestCase):
    def test_original_audit_survives_actual_revision(self):
        history = {
            "events": [[[0], [1]], [[1], [0]]],
            "refs": [[[7], [8]], [[8], [7]]],
            "audit": [[[[0, 1]], [[0, 0]]], [[[1, 1]], [[1, 0]]]],
        }

        def hand_table(h):
            return h["events"][0][0][0], h["refs"][0][0][0], h["audit"][0][0][0]

        with patch(
            "rtm_repair_memodaydory_gudgeon_policy.memory", side_effect=hand_table
        ):
            tables = s.table_sequence(history)
        self.assertEqual(tables, [(0, 7, [0, 1]), (1, 8, [0, 1])] * 2)
        self.assertEqual(history["events"][0][0], [0])

    def test_roles_are_physical_not_surface_order(self):
        ids, masks, *_ = inputs()
        h = ids[:2, :, None].float()
        orig = h.clone()
        edges = s.boundaries(masks[:2])
        self.assertEqual(
            h[torch.arange(2)[:, None, None], edges, 0].tolist(),
            [[[8, 9], [5, 5]], [[5, 5], [8, 9]]],
        )
        # A in the first row and B in the second each have two tokens.
        source = torch.tensor([0, 1])
        for choice, first, last in ((source, 8, 9), (1 - source, 5, 5)):
            z = s.write(h, edges, choice)
            factor = 1 + 0.5 * torch.tanh(
                torch.tensor(first / (first**2 + 1e-5) ** 0.5)
            )
            target = h.clone()
            target[h == last] *= factor
            torch.testing.assert_close(z, target)
            self.assertTrue(s.d.same(z[h != last], h[h != last]))
        self.assertTrue(s.d.same(h, orig))
        with self.assertRaises(ValueError):
            s.write(h, edges, torch.tensor([2, 0]))
        masks[0, 0] = False
        with self.assertRaises(ValueError):
            s.boundaries(masks)

    def test_asymmetric_gate_and_single_token(self):
        h = torch.tensor(
            [[[0.0, 0.0, 0.0], [3.0, -4.0, 0.0], [2.0, 5.0, 7.0], [-4.0, 3.0, 0.0]]]
        )
        edges = torch.tensor([[[1, 2], [3, 3]]])
        rms = (25 / 3 + 1e-5) ** 0.5
        left = s.write(h, edges, torch.tensor([0]))
        right = s.write(h, edges, torch.tensor([1]))
        for z, i, j in ((left, 1, 2), (right, 3, 3)):
            expected = h.clone()
            expected[0, j] = h[0, j] * (1 + 0.5 * torch.tanh(h[0, i] / rms))
            torch.testing.assert_close(z, expected)
        self.assertGreater(float(left[0, 2, 0]), 2)
        self.assertLess(float(left[0, 2, 1]), 5)
        self.assertEqual(float(left[0, 2, 2]), 7)
        h[0, 1] = 0
        self.assertTrue(s.d.same(s.write(h, edges, torch.tensor([0])), h))

    def test_panel_replay_and_padded_accounting(self):
        args = inputs()
        ids, masks, lengths, info, edited, _ = args
        net = FakeNet()
        log = io.StringIO()
        with redirect_stdout(log):
            cache, proof = s.panel(net, *args)
        self.assertEqual(
            log.getvalue().splitlines(), ["completed prefix 0", "completed prefix 1"]
        )
        self.assertEqual(set(proof), s.FLAGS)
        self.assertEqual(len(proof), 11)
        self.assertTrue(all(type(v) is bool and v for v in proof.values()))
        self.assertEqual(cache["fields"].shape, (4, 9, 3, 4))
        self.assertEqual(cache["last2"].shape, (9, 2, 4))
        for name in ("editNew", "editUndo", "editAgain"):
            self.assertEqual(cache[name].shape, (4, 2, 2, 4))
        for name in ("native", "mlp", "written", "edges"):
            self.assertEqual(cache[name].dtype, np.float32)
            self.assertEqual(cache[name].shape, (9, 2, 2, 4))
        self.assertEqual(cache["cost"][0].tolist(), [11, 12] * 3)
        self.assertEqual(cache["cost"][1].tolist(), [12, 12] * 3)
        self.assertEqual(cache["cost"][-1].tolist(), [10, 10] * 3)
        # One baseline plus both forced roles and four revision replays.
        self.assertEqual(sum(i == 2 for i, _, _ in net.calls), 14)
        self.assertEqual({(n, w) for _, n, w in net.calls}, {(8, 12), (1, 10)})
        native = cache["native"][-4:]
        before = native[np.arange(4)[:, None], info[-4:, :, 0]]
        np.testing.assert_array_equal(cache["editNew"][~edited], before[~edited])
        np.testing.assert_array_equal(cache["editNew"][edited], native[[0, 3], 1])
        np.testing.assert_array_equal(cache["editUndo"], before)
        np.testing.assert_array_equal(cache["editAgain"], cache["editNew"])
        # Recompute each unpadded answer without relying on field packing.
        check = FakeNet()
        for i in range(len(ids)):
            n = int(lengths[i])
            emb = check.w["model.embed_tokens.weight"][ids[i, :n]]
            h0 = check.layer(emb[None], 0)[0]
            plain2 = check.layer(check.layer(h0[None], 1), 2)[0]
            end = masks[i, 2, :n]
            for role in (0, 1):
                positions = masks[i, role, :n].nonzero(as_tuple=True)[0]
                first, last = positions[0], positions[-1]
                np.testing.assert_array_equal(
                    cache["edges"][i, role], h0[positions[[0, -1]]].numpy()
                )
                np.testing.assert_array_equal(
                    cache["last2"][i, role], plain2[last].numpy()
                )
                z = h0.clone()
                scale = (h0[first].square().mean() + 1e-5).sqrt()
                z[last] *= 1 + 0.5 * torch.tanh(h0[first] / scale)
                for j, key in enumerate(("written", "mlp", "native")):
                    if j:
                        z = check.layer(z[None], j)[0]
                    expected = torch.stack([z[last], z[end].mean(0)]).numpy()
                    np.testing.assert_allclose(cache[key][i, role], expected, rtol=1e-6)
        # At layer 0 only the command has changed. The ending can be
        # affected later through causal context, not by a direct write.
        np.testing.assert_array_equal(
            cache["written"][:, 0, 1], cache["written"][:, 1, 1]
        )
        np.testing.assert_array_equal(cache["mlp"][:, 0, 1], cache["mlp"][:, 1, 1])
        self.assertFalse(
            np.array_equal(cache["native"][:, 0, 1], cache["native"][:, 1, 1])
        )

    def test_switching_readout_cannot_fake_propagation(self):
        class Pointwise(FakeNet):
            def layer(self, x, i):
                if i == 2:
                    return x + 1
                return super().layer(x, i)

        with redirect_stdout(io.StringIO()):
            _, proof = s.panel(Pointwise(), *inputs())
        self.assertTrue(proof["liveWriteChanged"])
        self.assertTrue(proof["changedStates"])
        self.assertFalse(proof["liveStateChanged"])

    def test_mixed_batch_replays_match_homogeneous_branches(self):
        args = inputs()
        _, _, _, info, edited, tables = args
        edited[1, 0] = True
        for v in tables[1::2]:
            v[1, 0, 0] ^= 1
        with redirect_stdout(io.StringIO()):
            cache, proof = s.panel(FakeNet(), *args)
        self.assertTrue(all(proof.values()))
        self.assertEqual(info[-4:, 0, 0].tolist(), [0, 1, 0, 0])
        np.testing.assert_array_equal(
            cache["editNew"][edited], cache["native"][[5, 6, 8], [1, 0, 1]]
        )

    def test_edit_scope_and_padding_guard(self):
        ids, masks, lengths, info, edited, tables = inputs()
        tables[1][0, 1, 3] = 1
        with self.assertRaises(ValueError):
            s.edit_roles(info[-4:], edited, tables)
        tables[1][0, 1, 3] = 0
        masks[-1, 0, -1] = True
        with self.assertRaises(ValueError):
            s.panel(FakeNet(), ids, masks, lengths, info, edited, tables)
        masks[-1, 0, -1] = False
        masks[0, 0, 0] = True
        with self.assertRaises(ValueError):
            s.panel(FakeNet(), ids, masks, lengths, info, edited, tables)


if __name__ == "__main__":
    unittest.main()
